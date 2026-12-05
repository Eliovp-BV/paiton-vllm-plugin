# SPDX-License-Identifier: Apache-2.0
"""Image input for Qwen4-35B-A3B (opt-in `--vision`): keeps the vision tower off Triton on gfx1201.

vLLM 0.29's Qwen3-VL vision tower runs three Triton kernels on RDNA4 by default: the attention (flash_attn's Triton-AMD
backend), the rotary embedding (flash_attn.ops.triton.rotary) and the position-embedding interpolation
(qwen3_vl.triton_pos_embed_interpolate). With this plugin loaded (`paiton_q4_vision` in VLLM_PLUGINS, set by the
entrypoint only with --vision) and the server started with `--mm-encoder-attn-backend TORCH_SDPA`:
  * attention: the native HIP head-dim-72 kernel (libq4vit_h72.so, the 27B release's attn_vit_h72_bf16), one varlen
    launch per layer over all images of the batch; anything it does not cover (other head sizes, GQA, fp16, no
    cu_seqlens) stays on vLLM's torch SDPA path;
  * rotary and position embedding: vLLM's own non-Triton implementations (forward_native, pos_embed_interpolate_native).
Without --vision the plugin is not loaded and nothing here runs.
"""

import ctypes
import logging
import os

logger = logging.getLogger("vllm.paiton.q4.vision")  # under "vllm": printed by vLLM's log handler

LIB = os.environ.get("PAITON_Q4_VIT_LIB", "/opt/paiton/q4/vit/libq4vit_h72.so")
HEAD_DIM = 72
_lib = None


def lib():
    global _lib
    if _lib is None:
        _lib = ctypes.CDLL(LIB)
        f = _lib.pdk_attn_vit_h72_bf16
        f.restype = ctypes.c_int
        f.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 4 + [ctypes.c_float, ctypes.c_void_p]
    return _lib


def attn_vit(q, k, v, cu_seqlens, max_seqlen, scale):
    """q, k, v: [..., tokens, heads, 72] bf16 (batch 1); cu_seqlens: int32 on the device, one segment per image (zero
    length padding allowed). Returns q's shape. The kernel reads contiguous rows: v comes as a strided view of the qkv
    projection, so it is copied once."""
    import torch

    shape = q.shape
    q, k, v = (t.reshape(-1, shape[-2], HEAD_DIM).contiguous() for t in (q, k, v))
    out = torch.empty_like(q)
    rc = lib().pdk_attn_vit_h72_bf16(q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(), cu_seqlens.data_ptr(),
                                     cu_seqlens.numel() - 1, int(max_seqlen), shape[-2], HEAD_DIM, float(scale),
                                     ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
    if rc:
        raise RuntimeError(f"attn_vit_h72_bf16 returned {rc}")
    return out.view(shape)


def install() -> list[str]:
    import torch
    from vllm.model_executor.layers.attention import mm_encoder_attention as M
    from vllm.model_executor.layers.rotary_embedding.common import ApplyRotaryEmb
    from vllm.model_executor.models import qwen3_vl
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    done = []
    sdpa = AttentionBackendEnum.TORCH_SDPA
    cls = M.MMEncoderAttention
    if not getattr(cls.forward_cuda, "_paiton_q4", False):
        orig_max, orig_fwd = cls.compute_max_seqlen.__func__, cls.forward_cuda

        def compute_max_seqlen(c, attn_backend, cu_seqlens):
            if attn_backend == sdpa and len(cu_seqlens) >= 2:  # the native kernel needs the host-side bound too
                return int((cu_seqlens[1:] - cu_seqlens[:-1]).max())
            return orig_max(c, attn_backend, cu_seqlens)

        def forward_cuda(self, query, key, value, cu_seqlens=None, max_seqlen=None, sequence_lengths=None):
            if (self.attn_backend == sdpa and cu_seqlens is not None and max_seqlen is not None
                    and self.head_size == HEAD_DIM and self.num_heads == self.num_kv_heads
                    and query.dtype == torch.bfloat16 and query.dim() == 4 and query.shape[0] == 1):
                return attn_vit(query, key, value, cu_seqlens, max_seqlen, self.scale)
            return orig_fwd(self, query, key, value, cu_seqlens, max_seqlen, sequence_lengths)

        forward_cuda._paiton_q4 = True
        cls.compute_max_seqlen = classmethod(compute_max_seqlen)
        cls.forward_cuda = forward_cuda
        lib()  # fail at start-up, not at the first image
        done.append("attention: native attn_vit_h72_bf16")
    ApplyRotaryEmb.forward_hip = ApplyRotaryEmb.forward_native
    done.append("rotary: forward_native")
    qwen3_vl.HAS_TRITON = False
    done.append("pos-embed: pos_embed_interpolate_native")
    return done


def register() -> None:
    """vLLM general-plugin entry point: runs in every vLLM process."""
    logger.info("[paiton.q4.vision] %s (pid %d)", "; ".join(install()), os.getpid())
