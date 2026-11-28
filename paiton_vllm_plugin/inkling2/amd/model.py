# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inkling2 model (AMD).

Looped checkpoints (`loop_config`) are `Inkling2LoopModel` (`loop.py`).

Decoder layers are tied together by block attention residuals: instead of a
single residual stream, each sublayer input is a learned softmax mix over the
outputs of previous blocks of `n_layers_per_attn_res_block` layers plus the
running partial block. Residual blocks are stored in bf16; mixes are fp32.
"""

import itertools
import os
from collections import Counter
from collections.abc import Callable, Hashable, Iterable, Sequence
from typing import Any

import regex as re
import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.interfaces import (
    MultiModalEmbeddings,
    SupportsEagle3,
    SupportsEncoderCudaGraph,
    SupportsMultiModal,
)
from vllm.model_executor.models.utils import _merge_multimodal_embeddings
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.sequence import IntermediateTensors
from vllm.v1.worker.encoder_cudagraph_defs import (
    EncoderCudaGraphCaptureInputs,
    EncoderCudaGraphConfig,
    EncoderCudaGraphReplayBuffers,
    EncoderItemSpec,
)

from ..configs import Inkling2MMConfig, Inkling2ModelConfig
from ..processing import (
    IMAGE_PLACEHOLDER,
    Inkling2DummyInputsBuilder,
    Inkling2MultiModalProcessor,
    Inkling2ProcessingInfo,
)
from .. import w3x
from ..quant_config import Inkling2QuantConfig
from . import expert_pool, host_embed, ops_dump
from .attention import Inkling2Attention
from .experts_native import Inkling2NativeExperts, Inkling2NativeMoE
from .sconv import ATTN_STREAM, MLP_STREAM, Inkling2ConvState, Inkling2ShortConv

# PAITON_INK2_OPS=native (required): every small operator runs on Paiton's native
# operator library (`native_ops.py`), and no Triton module is imported from
# here. The experts must be native too; images need the native vision
# library (`native_vision.py`, PAITON_INK2_VISION_SO).
NATIVE_OPS = os.environ.get("PAITON_INK2_OPS", "") == "native"
if os.environ.get("PAITON_INK2_OPS", "") not in ("", "native"):
    raise ValueError("PAITON_INK2_OPS must be unset or native")
# PAITON_INK2_LMHEAD=fp8 or int8 (native operators only, library ABI 3): the LM
# head reads 8-bit rows with one scale per row (e4m3 or int8 codes), converted
# from the bf16 rows on first use. Default: the bf16 rows.
LMHEAD = os.environ.get("PAITON_INK2_LMHEAD", "bf16")
if LMHEAD not in ("bf16", "fp8", "int8") or (LMHEAD != "bf16" and not NATIVE_OPS):
    raise ValueError("PAITON_INK2_LMHEAD must be bf16, fp8 or int8; 8-bit rows need PAITON_INK2_OPS=native")
# PAITON_INK2_STEP=native (native operators only): a text forward is one call of the
# native forward sequencer (`native_step.py`) instead of the Python loop over the
# layer visits. Same libraries in the same order, so the same bits.
STEP = os.environ.get("PAITON_INK2_STEP", "")
if STEP not in ("", "native") or (STEP and not NATIVE_OPS):
    raise ValueError("PAITON_INK2_STEP must be unset or native, and needs PAITON_INK2_OPS=native")
if NATIVE_OPS:
    from . import native_ops
    from .native_ops import attn_res, rms_norm
else:
    # shortcut: the Triton path is deleted, so the non-native branches below are dead code; remove them with the next
    # change to this file.
    raise ImportError("Inkling 2 runs on the native libraries only: set PAITON_INK2_OPS=native")


TAP_DIR = os.environ.get("PAITON_INK2_TAP_DIR")
_TAP_COUNT = itertools.count()


class Inkling2RMSNorm(nn.Module):
    """RMSNorm; `num_inputs > 1` stacks the weights of per-input norms (the
    block AttnRes mixes apply them in the same kernel)."""

    def __init__(
        self,
        hidden_size: int,
        eps: float,
        out_dtype: torch.dtype | None = torch.bfloat16,
        num_inputs: int = 1,
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(
            torch.ones(num_inputs, hidden_size), requires_grad=False
        )
        self.weight.weight_loader = self._load
        self.eps = eps
        self.out_dtype = out_dtype

    @staticmethod
    def _load(param: nn.Parameter, loaded: torch.Tensor, shard_id: int = 0) -> None:
        param.data[shard_id].copy_(loaded)

    def forward(self, x: torch.Tensor, index: int = 0) -> torch.Tensor:
        return rms_norm(x, self.weight[index], self.eps, self.out_dtype)


class Inkling2AttnRes(nn.Module):
    """Pseudo-queries of the block attention residuals (fp32), pre-scaled by
    `hidden_size**-0.5` at load time."""

    def __init__(self, config: Inkling2ModelConfig) -> None:
        super().__init__()
        hidden = config.hidden_size
        local_ids = set(config.local_layer_ids)
        self.attn_queries = nn.ParameterList(
            nn.Parameter(
                torch.zeros(
                    (1, hidden) if i in local_ids else (3, hidden),
                    dtype=torch.float32,
                ),
                requires_grad=False,
            )
            for i in range(1, config.num_hidden_layers)
        )
        self.mlp_queries = nn.ParameterList(
            nn.Parameter(torch.zeros(1, hidden, dtype=torch.float32), False)
            for _ in range(config.num_hidden_layers)
        )
        self.output_query = nn.Parameter(
            torch.zeros(1, hidden, dtype=torch.float32), requires_grad=False
        )
        for param in self.parameters():
            param.weight_loader = self._load_query
        self.scale = hidden**-0.5

    def _load_query(self, param: nn.Parameter, weight: torch.Tensor) -> None:
        param.data.copy_(weight.view(param.shape)).mul_(self.scale)


class Inkling2DecoderLayer(nn.Module):
    def __init__(
        self,
        config: Inkling2ModelConfig,
        layer_id: int,
        quant_config: Inkling2QuantConfig | None,
        prefix: str,
        num_passes: int = 1,
    ) -> None:
        """`num_passes > 1` (a loop core layer) gives each pass its own KV and
        conv-state caches."""
        super().__init__()
        self.is_local = layer_id in config.local_layer_ids
        num_kv_heads = (
            config.swa_num_key_value_heads
            if self.is_local
            else config.num_key_value_heads
        )
        self.conv_states = tuple(
            Inkling2ConvState(
                num_kv_heads=num_kv_heads,
                head_dim=config.swa_head_dim if self.is_local else config.head_dim,
                hidden_size=config.hidden_size,
                kernel_size=config.sconv_kernel_size,
                prefix=f"{prefix}.conv_state" + (f".pass{p}" if p else ""),
            )
            for p in range(num_passes)
        )
        self.conv_state = self.conv_states[0]
        self.attn = Inkling2Attention(
            config,
            self.is_local,
            self.conv_state,
            prefix=f"{prefix}.attn",
            pass_conv_states=self.conv_states[1:],
        )
        eps = config.rms_norm_eps
        # Local layers: attn_norm; full layers: q/k/v_input_norm, stacked.
        self.num_attn_inputs = 1 if self.is_local else 3
        self.attn_norm = Inkling2RMSNorm(
            config.hidden_size, eps, num_inputs=self.num_attn_inputs
        )
        self.mlp_norm = Inkling2RMSNorm(config.hidden_size, eps)
        mxfp8 = quant_config is not None and quant_config.is_mxfp8_layer(layer_id)
        mode = os.environ.get("PAITON_INK2_EXPERTS", "")
        if mode not in ("", "ref-a", "ref-b", "native"):
            raise ValueError("PAITON_INK2_EXPERTS must be unset, ref-a, ref-b or native")
        if NATIVE_OPS and mode != "native":
            raise ValueError("PAITON_INK2_OPS=native needs PAITON_INK2_EXPERTS=native")
        if layer_id in w3x.layers() and mode != "native":
            raise ValueError("PAITON_INK2_W3X needs PAITON_INK2_EXPERTS=native")
        self.mlp: nn.Module
        if mode == "native":
            # Paiton's native expert library (gfx1201), weights as stored.
            self.mlp = Inkling2NativeMoE(config, "mxfp8" if mxfp8 else "nvfp4", layer_id)
        elif mxfp8 and not mode:
            self.mlp = Inkling2MoE(config)
        else:
            # NVFP4 experts have no ROCm kernel yet: PyTorch bring-up path on
            # dequantized weights (`experts_bringup.py`), not a serving path.
            self.mlp = Inkling2BringupMoE(
                config,
                "mxfp8" if mxfp8 else "nvfp4",
                act_quant=mode != "ref-a",
                round_bf16=bool(mode),
            )
        self.attn_sconv, self.mlp_sconv = (
            Inkling2ShortConv(
                config.hidden_size, config.sconv_kernel_size, self.conv_state, stream
            )
            for stream in (ATTN_STREAM, MLP_STREAM)
        )

    def attention(
        self,
        positions: torch.Tensor,
        inputs: Sequence[torch.Tensor],
        tau: torch.Tensor | None,
        pass_idx: int = 0,
    ) -> torch.Tensor:
        """This rank's partial attention output on the normalized `inputs`
        (one for local layers, or separate q/k/v inputs)."""
        if self.is_local and len(inputs) == 1:
            return self.attn(positions, inputs[0], pass_idx=pass_idx)
        return self.attn(
            positions,
            inputs[0],
            inputs[1],
            inputs[2],
            None if self.is_local else tau,
            pass_idx,
        )


class Inkling2Model(nn.Module):
    def __init__(
        self,
        config: Inkling2ModelConfig,
        quant_config: Inkling2QuantConfig | None,
        prefix: str,
    ) -> None:
        super().__init__()
        self.config = config
        self.block_size = config.n_layers_per_attn_res_block
        self.normalize_values = config.attn_res_normalize_values
        self.embed_tokens = VocabParallelEmbedding(
            config.padded_vocab_size, config.hidden_size
        )
        self.embed_norm = Inkling2RMSNorm(
            config.hidden_size, config.rms_norm_eps, out_dtype=None
        )
        self.layers = nn.ModuleList(
            self._make_layer(config, i, quant_config, f"{prefix}.layers.{i}")
            for i in range(config.num_hidden_layers)
        )
        self.attn_res = Inkling2AttnRes(config)
        self.norm = Inkling2RMSNorm(config.hidden_size, config.rms_norm_eps)
        # Layers whose input (the partial block) the DSpark draft reads; layer
        # id num_hidden_layers stands for the final-norm output.
        self.aux_hidden_state_layers: tuple[int, ...] = ()

    def _make_layer(
        self,
        config: Inkling2ModelConfig,
        layer_id: int,
        quant_config: Inkling2QuantConfig | None,
        prefix: str,
    ) -> Inkling2DecoderLayer:
        return Inkling2DecoderLayer(config, layer_id, quant_config, prefix)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        # Fixture recorder: one call per forward (text only).
        ops_dump.forward += 1
        ops_dump.where = "pre"
        if NATIVE_OPS:
            # Lookup and embed norm in one launch.
            return native_ops.embed_norm(
                input_ids,
                self.embed_tokens.weight,
                self.embed_norm.weight[0],
                self.embed_norm.eps,
            )
        return ops_dump.record(
            "embed",
            {"input_ids": input_ids, "weight_key": "model.llm.embed.weight"},
            lambda: self.embed_norm(self.embed_tokens(input_ids)),
        )

    def _log_scaling_tau(self, positions: torch.Tensor) -> torch.Tensor | None:
        # The native attention computes the scaling itself from the positions.
        if self.config.log_scaling_n_floor is None or NATIVE_OPS:
            return None
        return compute_log_scaling_tau(
            positions, self.config.log_scaling_n_floor, self.config.log_scaling_alpha
        )

    def _mix(
        self,
        stack: torch.Tensor,
        last: torch.Tensor,
        query: torch.Tensor,
        norm: Inkling2RMSNorm,
        addend: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return attn_res(
            stack, last, addend, query, norm.weight, norm.eps, self.normalize_values
        )

    def forward(
        self, positions: torch.Tensor, inputs_embeds: torch.Tensor
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        num_tokens, hidden = inputs_embeds.shape
        aux_hidden_states = []
        num_layers = len(self.layers)
        # stack[:num_blocks] holds completed blocks; stack[num_blocks] is the
        # running partial block.
        max_blocks = -(-num_layers // self.block_size)
        stack = inputs_embeds.new_empty((max_blocks + 1, num_tokens, hidden))
        stack[0].copy_(inputs_embeds)
        num_blocks = 0
        tau = self._log_scaling_tau(positions)
        for i, layer in enumerate(self.layers):
            partial = stack[num_blocks]
            if i in self.aux_hidden_state_layers:
                aux_hidden_states.append(partial.clone())
            if num_blocks == 0:
                inputs = [
                    layer.attn_norm(partial, j) for j in range(layer.num_attn_inputs)
                ]
            else:
                query = self.attn_res.attn_queries[i - 1]
                inputs = self._mix(stack[:num_blocks], partial, query, layer.attn_norm)
            attn_partial = layer.attention(positions, inputs, tau)
            attn_out = layer.attn_sconv(
                tensor_model_parallel_all_reduce(attn_partial), positions
            )

            mlp_query = self.attn_res.mlp_queries[i]
            # The MLP input mixes the blocks with (partial +) attn_out.
            first = i % self.block_size == 0
            if first:
                mlp_in = self._mix(
                    stack[: num_blocks + 1], attn_out, mlp_query, layer.mlp_norm
                )
            else:
                mlp_in = self._mix(
                    stack[:num_blocks], partial, mlp_query, layer.mlp_norm, attn_out
                )
            # The MLP short conv also applies the residual update.
            residual = None if first else partial
            if residual is None:
                num_blocks += 1
            layer.mlp_sconv(
                layer.mlp(mlp_in[0]),
                positions,
                addend=attn_out,
                residual=residual,
                out=stack[num_blocks],
            )

        out = self._mix(
            stack[:num_blocks],
            stack[num_blocks],
            self.attn_res.output_query,
            self.norm,
        )[0]
        if self.aux_hidden_state_layers:
            return out, [*aux_hidden_states, out]
        return out


@MULTIMODAL_REGISTRY.register_processor(
    Inkling2MultiModalProcessor,
    info=Inkling2ProcessingInfo,
    dummy_inputs=Inkling2DummyInputsBuilder,
)
class Inkling2ForConditionalGeneration(
    nn.Module,
    SupportsMultiModal,
    SupportsEagle3,
    SupportsEncoderCudaGraph,
):
    # Weights mirror the checkpoint names after these substitutions, except for
    # the fused per-layer weights in ``_shards``.
    _renames = (
        ("model.llm.unembed.", "lm_head."),
        ("model.llm.embed.", "model.embed_tokens."),
        ("model.llm.", "model."),
        (".q_l2_clip.scale", ".q_scale"),
        (".rel_l2_clip.scale", ".r_scale"),
        (".rel_logits_proj.proj", ".rel_logits_proj"),
    )
    _shards = {
        ".attn.wq_du.": (".attn.qkvr.", 0),
        ".attn.wr_du.": (".attn.qkvr.", 1),
        ".attn.gate_attn.": (".attn.qkvr.", 2),
        ".attn.attn_sink_proj.": (".attn.qkvr.", 3),
        ".attn.wk_dv.": (".attn.qkvr.", 4),
        ".attn.wv_dv.": (".attn.qkvr.", 5),
        ".q_input_norm.": (".attn_norm.", 0),
        ".k_input_norm.": (".attn_norm.", 1),
        ".v_input_norm.": (".attn_norm.", 2),
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config: Inkling2MMConfig = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        assert quant_config is None or isinstance(quant_config, Inkling2QuantConfig)
        assert vllm_config.parallel_config.pipeline_parallel_size == 1
        from vllm.platforms.rocm import on_gfx950

        # Every layer runs on Paiton's native libraries, built and validated for
        # gfx1201 (R9700); the experts have no other path in this package.
        if not on_gfx950() and os.environ.get("PAITON_INK2_EXPERTS") != "native":
            raise ValueError(
                "Inkling2 on ROCm runs on Paiton's native libraries only: "
                "set PAITON_INK2_EXPERTS=native"
            )
        if vllm_config.model_config.enable_prompt_embeds:
            # The reference applies embed_norm to raw input embeddings, which
            # cannot be told apart from already-normalized ones here.
            raise ValueError("Inkling2 does not support prompt embeddings")
        self.config = config
        self.text_config = text_config = config.text_config
        wants_images = (
            config.vision_config is not None
            and vllm_config.model_config.multimodal_config is not None
            and vllm_config.model_config.multimodal_config.get_limit_per_prompt("image")
        )
        if wants_images and NATIVE_OPS:
            # The native vision library (PAITON_INK2_VISION_SO), same interface.
            from .native_vision import Inkling2NativeVision as Inkling2VisionEncoder
        self.visual = (
            Inkling2VisionEncoder(config.vision_config, text_config.hidden_size)
            if wants_images
            else None
        )
        model_cls: type[Inkling2Model] = Inkling2Model
        if text_config.loop_config is not None:
            from .loop import Inkling2LoopModel

            model_cls = Inkling2LoopModel
        self.model = model_cls(text_config, quant_config, f"{prefix}model")
        # the largest step the scheduler can send: the native sequencer reserves its workspace for it (native_step.py)
        self.model.max_step_rows = vllm_config.scheduler_config.max_num_batched_tokens
        self.model.max_requests = vllm_config.scheduler_config.max_num_seqs  # and how many requests share a step
        self.lm_head = ParallelLMHead(
            text_config.padded_vocab_size, text_config.hidden_size
        )
        self.logits_processor = LogitsProcessor(
            text_config.padded_vocab_size,
            org_vocab_size=text_config.vocab_size,
            soft_cap=text_config.final_logit_softcapping,
        )
        self._lm_head_rows: tuple[torch.Tensor, torch.Tensor] | None = None
        # With a drafter, the drafter frees the bf16 head after its fold (draft.attach_target); without one, we do.
        self._drafter = vllm_config.speculative_config is not None

    def release_bf16_head(self) -> None:
        """Give back the bf16 unembedding (0.86 GiB) once only its 8-bit rows are read: same tokens, more cache."""
        assert self._lm_head_rows is not None
        weight = self.lm_head.weight
        weight.data = weight.data.new_empty((0, weight.shape[1]))
        torch.cuda.empty_cache()

    def get_language_model(self) -> nn.Module:
        return self

    def process_weights_after_loading(self) -> None:
        # vLLM 0.32 runs this model-level hook and the attention layers' own
        # (main's `finalize_model_weights` runs every module's): run the rest.
        package = __name__.rsplit(".", 1)[0]
        for module in self.modules():
            if (
                module is not self
                and type(module).__module__.startswith(package)
                and not isinstance(module, AttentionLayerBase)
            ):
                hook = getattr(module, "process_weights_after_loading", None)
                if callable(hook):
                    hook()
        if LMHEAD != "bf16":
            # The 8-bit rows at load, not at the first logits call (same call, same rows), so the bf16 matrix can
            # go before vLLM measures the memory left for the cache.
            self._lm_head_rows = native_ops.head_rows(self.lm_head.weight, LMHEAD)
            if not self._drafter:
                self.release_bf16_head()
        if native_ops.PROJ != "bf16":
            # The same for the attention projections: their 8-bit rows at load, the bf16 matrices given back.
            native_ops.release_projections(
                weight for layer in self.model.layers for weight in (layer.attn.qkvr.weight, layer.attn.wo_ud.weight))
        elif native_ops.FP8_PREFILL:  # opt-in: e4m3 rows for prefill steps, the bf16 matrices stay for the rest
            # full layers: the dynamic tap rows too, so they run inside the one fp8 launch of the input projection
            native_ops.fp8_prefill_rows(
                weight for layer in self.model.layers for weight in (layer.attn.qkvr.weight, layer.attn.wo_ud.weight) + (
                    () if layer.is_local else (layer.attn.k_sconv.weight_proj, layer.attn.v_sconv.weight_proj)))
        host_embed.offload(self.model.embed_tokens)  # opt-in (PAITON_INK2_HOST_EMBED=1); the drafter shares the module
        if expert_pool.ENABLED:  # 16 GB cards: the expert slots on the card, seeded from the shipped plan
            if STEP:
                from . import native_step

                if "pool" not in dict(native_step._Model._fields_):
                    raise ValueError("PAITON_INK2_EXPERT_POOL_GIB with PAITON_INK2_STEP=native needs the sequencer "
                                     "binding of ABI 4; unset PAITON_INK2_STEP for the Python expert path")
            # the sequencer (ABI 4) reads state, ring and miss_logs from here
            self.model.expert_pool = expert_pool.build(
                [m for m in self.modules() if isinstance(m, Inkling2NativeExperts) and m.pooled])

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        self.model.aux_hidden_state_layers = tuple(layers)

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        if modality.startswith("image"):
            return IMAGE_PLACEHOLDER
        raise ValueError("Only image modality is supported")

    def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings:
        patches = kwargs.get("vision_pixels")
        grid_thw = kwargs.get("vision_grid_thw")
        if patches is None or grid_thw is None:
            return ()
        assert isinstance(patches, torch.Tensor)
        assert isinstance(grid_thw, torch.Tensor)
        assert self.visual is not None
        embeds = self.visual(patches, grid_thw)
        return embeds.split(grid_thw.prod(-1).tolist())

    # Encoder CUDA graphs (``compilation_config.cudagraph_mm_encoder``): one
    # graph per output-token budget; padded rows are dead (zero-length
    # sequences, never pooled).
    _graph_metadata_keys = ("meta", "patch_rows", "pixel_offsets", "pool_rows")

    def get_encoder_cudagraph_config(self) -> EncoderCudaGraphConfig:
        return EncoderCudaGraphConfig(
            modalities=["image"],
            buffer_keys=[
                "vision_pixels",
                *self._graph_metadata_keys,
                "cu_seqlens",
            ],
            out_hidden_size=self.text_config.hidden_size,
        )

    def get_encoder_cudagraph_budget_range(
        self, vllm_config: VllmConfig
    ) -> tuple[int, int]:
        # 64 tokens: a 320x320 image.
        return 64, min(
            vllm_config.scheduler_config.max_num_batched_tokens,
            vllm_config.model_config.max_model_len,
        )

    def get_encoder_cudagraph_item_specs(
        self, mm_kwargs: dict[str, Any]
    ) -> list[EncoderItemSpec]:
        return [
            EncoderItemSpec(input_size=h * w, output_tokens=h * w)
            for _, h, w in mm_kwargs["vision_grid_thw"].tolist()
        ]

    def select_encoder_cudagraph_items(
        self, mm_kwargs: dict[str, Any], indices: list[int]
    ) -> dict[str, Any]:
        grid_thw = mm_kwargs["vision_grid_thw"]
        pixels = mm_kwargs["vision_pixels"]
        patches = pixels.split(grid_thw.prod(-1).tolist())
        return {
            # Empty under data-parallel sharding when a rank gets no images.
            "vision_pixels": torch.cat([pixels[:0], *(patches[i] for i in indices)]),
            "vision_grid_thw": grid_thw[indices],
        }

    def _graph_values(
        self, patches: torch.Tensor, grid: list[list[int]]
    ) -> dict[str, torch.Tensor]:
        assert self.visual is not None
        metadata = self.visual.metadata(grid, patches.device)
        return {
            "vision_pixels": patches,
            **{key: getattr(metadata, key) for key in self._graph_metadata_keys},
            "cu_seqlens": metadata.cu_seqlens,
        }

    def prepare_encoder_cudagraph_capture_inputs(
        self,
        token_budget: int,
        max_batch_size: int,
        max_frames_per_batch: int,
        device: torch.device,
        dtype: torch.dtype,
        path: str = "default",
        axis_keys: tuple[Hashable, ...] | None = None,
    ) -> EncoderCudaGraphCaptureInputs:
        assert self.visual is not None
        side = self.visual.patch_size * self.visual.merge_size
        per_item = -(-token_budget // max_batch_size)
        pixels = torch.zeros(
            (max_batch_size * per_item, side, side, 3),
            dtype=torch.bfloat16,
            device=device,
        )
        grid = [[1, 1, per_item]] * max_batch_size
        return EncoderCudaGraphCaptureInputs(values=self._graph_values(pixels, grid))

    def prepare_encoder_cudagraph_replay_buffers(
        self,
        mm_kwargs: dict[str, Any],
        max_batch_size: int,
        max_frames_per_batch: int,
        path: str = "default",
    ) -> EncoderCudaGraphReplayBuffers:
        return EncoderCudaGraphReplayBuffers(
            values=self._graph_values(
                mm_kwargs["vision_pixels"],
                mm_kwargs["vision_grid_thw"].tolist(),
            )
        )

    def encoder_cudagraph_forward(
        self, values: dict[str, torch.Tensor], path: str = "default"
    ) -> torch.Tensor:
        assert self.visual is not None
        meta = values["meta"]
        metadata = VisionMetadata(
            **{key: values[key] for key in self._graph_metadata_keys},
            cu_seqlens=values["cu_seqlens"],
            # Bounds every sequence a replay can pack into the buffers.
            max_seqlen=meta.shape[0],
        )
        return self.visual.encode(values["vision_pixels"], metadata)

    def encoder_eager_forward(
        self, mm_kwargs: dict[str, Any], path: str = "default"
    ) -> torch.Tensor:
        assert self.visual is not None
        return self.visual(mm_kwargs["vision_pixels"], mm_kwargs["vision_grid_thw"])

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        inputs_embeds = self.model.embed_input_ids(input_ids)
        if not multimodal_embeddings:
            return inputs_embeds
        assert is_multimodal is not None
        return _merge_multimodal_embeddings(
            inputs_embeds=inputs_embeds,
            multimodal_embeddings=multimodal_embeddings,
            is_multimodal=is_multimodal,
        )

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        if STEP:
            from . import native_step

            out = native_step.forward(self.model, input_ids, positions, inputs_embeds)
            if out is not None:
                if expert_pool.STATS and expert_pool.POOL is not None:
                    expert_pool.POOL.account(positions.shape[0])
                return out
        if inputs_embeds is None:
            assert input_ids is not None
            inputs_embeds = self.model.embed_input_ids(input_ids)
        rows = native_step.loop_rows(self.model, positions) if STEP else None  # None: every row
        out = self.model(positions[:rows], inputs_embeds[:rows])
        if STEP:
            out = native_step.pad_rows(out, positions.shape[0])
            native_step.reserve_after_loop(self.model, positions, self.visual)
        tap = getattr(self.model, "tap", None)
        if tap:
            # Bring-up check (PAITON_INK2_TAP_DIR, eager runs): per-visit
            # states and logits of every forward, in the reference's layout.
            final = out[0] if isinstance(out, tuple) else out
            logits = self.compute_logits(final)
            assert logits is not None
            path = f"{TAP_DIR}/fwd{next(_TAP_COUNT):05d}-{os.getpid()}.pt"
            torch.save(
                {
                    "positions": positions.cpu(),
                    "hidden": torch.stack(tap),
                    "final": final.float().cpu(),
                    "last_logits": logits[-1].float().cpu(),
                    "argmax": logits.argmax(-1).cpu(),
                },
                path,
            )
            tap.clear()
        return out

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        if LMHEAD != "bf16":
            if self._lm_head_rows is None:
                # every padded row of the matrix: the draft model reads the same rows for its base logits
                self._lm_head_rows = native_ops.head_rows(self.lm_head.weight, LMHEAD)
            vocab = self.text_config.vocab_size
            return native_ops.lm_head_rows(
                hidden_states,
                self._lm_head_rows[0][:vocab],
                self._lm_head_rows[1][:vocab],
                self.text_config.final_logit_softcapping,
                LMHEAD,
            )
        if NATIVE_OPS:
            return native_ops.lm_head(
                hidden_states,
                self.lm_head.weight,
                self.text_config.vocab_size,
                self.text_config.final_logit_softcapping,
            )
        return ops_dump.record(
            "lm_head",
            {"hidden": hidden_states, "weight_key": "model.llm.unembed.weight"},
            lambda: self.logits_processor(self.lm_head, hidden_states),
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params = dict(self.named_parameters())
        num_layers = self.text_config.num_hidden_layers
        # Truncated models (e.g. fewer layers via hf_overrides) skip the rest.
        layer_limits = {
            "layers": num_layers,
            "attn_queries": num_layers - 1,
            "mlp_queries": num_layers,
        }
        loaded: set[str] = set()
        loaded_shards: set[tuple[str, int]] = set()
        visual_weights: list[tuple[str, torch.Tensor]] = []
        for name, weight in weights:
            if name.startswith("model.visual."):
                if self.visual is not None:
                    visual_weights.append((name.removeprefix("model.visual."), weight))
                continue
            for old, new in self._renames:
                name = name.replace(old, new)
            shard_id = None
            for old, (new, shard) in self._shards.items():
                if old in name:
                    name = name.replace(old, new)
                    shard_id = shard
                    break
            if w3x.replaces(name):  # a 3-bit layer: its experts come from the W3X file below
                continue
            if name not in params:
                m = re.search(
                    r"\.(layers|attn_queries|mlp_queries)\.(\d+)(?:\.|$)", name
                )
                if m is not None and int(m.group(2)) >= layer_limits[m.group(1)]:
                    continue
                raise ValueError(f"Unexpected checkpoint tensor: {name}")
            param = params[name]
            if param.dtype != weight.dtype:
                raise ValueError(
                    f"{name}: checkpoint dtype {weight.dtype} != {param.dtype}"
                )
            loader: Callable[..., None] = getattr(
                param, "weight_loader", default_weight_loader
            )
            if shard_id is None:
                loader(param, weight)
                loaded.add(name)
            else:
                loader(param, weight, shard_id)
                loaded_shards.add((name, shard_id))
        num_shards = Counter(new for new, _ in self._shards.values())
        for name, count in Counter(name for name, _ in loaded_shards).items():
            fused = next(f for f in num_shards if f in name)
            if count == num_shards[fused]:
                loaded.add(name)
        if self.visual is not None:
            loaded |= {f"visual.{n}" for n in self.visual.load_weights(visual_weights)}
        for layer in w3x.layers():
            if layer < num_layers:
                experts = self.model.layers[layer].mlp.experts
                loaded |= {f"model.layers.{layer}.mlp.experts.{n}" for n in experts.load_w3()}
        if missing := params.keys() - loaded:
            raise ValueError(f"Missing checkpoint tensors: {sorted(missing)}")
        return loaded


__all__ = ["Inkling2ForConditionalGeneration"]


if os.environ.get("PAITON_INK2_TIME"):
    # Bring-up timing of the forward: time spent in Python and launches, then
    # the wait until the card has finished (a synchronize, so not for serving).
    # PAITON_INK2_TIME=2 adds one line (and one entry of TIMES) for every forward of PAITON_INK2_TIME_ROWS rows or
    # more (default 64): rows, keys, the two times, the time since the previous forward ended and the sequencer's
    # library calls.
    import time

    _forward, _stat = Inkling2ForConditionalGeneration.forward, [0, 0.0, 0.0]
    _each, _last, TIMES = os.environ["PAITON_INK2_TIME"] == "2", [None], []
    _rows = int(os.environ.get("PAITON_INK2_TIME_ROWS", "64"))

    def _timed_forward(self, *args, **kwargs):
        positions = kwargs.get("positions", args[1] if len(args) > 1 else None)
        each = _each and positions is not None and positions.shape[0] >= _rows
        step = getattr(self.model, "_native_step", None) if each else None
        before = step.call_counts() if step is not None else None
        t0 = time.perf_counter()
        out = _forward(self, *args, **kwargs)
        t1 = time.perf_counter()
        torch.cuda.synchronize()
        _stat[0] += 1
        _stat[1] += t1 - t0
        _stat[2] += time.perf_counter() - t1
        if _stat[0] % 100 == 0:
            print(f"INK2 TIME forwards {_stat[0]}: python and launches {10 * _stat[1]:.2f} ms, "
                  f"then wait for the card {10 * _stat[2]:.2f} ms (mean of 100)", flush=True)
            _stat[1] = _stat[2] = 0.0
        t2 = time.perf_counter()
        if each:
            step = getattr(self.model, "_native_step", None)
            calls = [n - b for n, b in zip(step.call_counts(), before)] if step is not None and before else []
            TIMES.append((positions.shape[0], int(positions.max()) + 1, 1e3 * (t1 - t0), 1e3 * (t2 - t1),
                          1e3 * (t0 - (_last[0] or t0)), calls))
            if _rows >= 64:
                print("INK2 TIME forward of {} rows, {} keys: python and launches {:.2f} ms, card {:.2f} ms, {:.2f} ms "
                      "since the previous forward, library calls {}".format(*TIMES[-1]), flush=True)
        _last[0] = t2
        return out

    Inkling2ForConditionalGeneration.forward = _timed_forward


if os.environ.get("PAITON_INK2_HASH"):
    # Bring-up check: one line per forward and per logits call with a hash of the result's bytes, appended to
    # <PAITON_INK2_HASH>.<pid>. Two runs made the same forwards with the same bits when their files are equal.
    # Each line synchronizes, so not for serving. PAITON_INK2_HASH_TAPS=5,23,41 also asks every forward for the
    # drafter's taps at those visits and hashes them (the caller still gets the hidden rows alone).
    import hashlib

    _hash_path = f"{os.environ['PAITON_INK2_HASH']}.{os.getpid()}"
    _hash_taps = tuple(int(v) for v in os.environ.get("PAITON_INK2_HASH_TAPS", "").split(",") if v)

    def _hashed(name, fn):
        def wrapper(self, *args, **kwargs):
            taps = name == "forward" and _hash_taps and not self.model.aux_hidden_state_layers
            if taps:
                self.model.aux_hidden_state_layers = _hash_taps
            try:
                out = fn(self, *args, **kwargs)
            finally:
                if taps:
                    self.model.aux_hidden_state_layers = ()
            tensors = [out] if isinstance(out, torch.Tensor) else [out[0], *out[1]]
            if taps:
                out = out[0]
            with open(_hash_path, "a") as f:
                for t in tensors:
                    data = t.contiguous().view(torch.uint8).cpu().numpy()
                    print(name, tuple(t.shape), hashlib.sha256(data.tobytes()).hexdigest(), file=f)
            return out

        return wrapper

    Inkling2ForConditionalGeneration.forward = _hashed("forward", Inkling2ForConditionalGeneration.forward)
    Inkling2ForConditionalGeneration.compute_logits = _hashed(
        "logits", Inkling2ForConditionalGeneration.compute_logits
    )
