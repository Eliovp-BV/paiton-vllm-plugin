# SPDX-License-Identifier: Apache-2.0
"""Image input for Qwen4-35B-A3B (opt-in `--vision`): keeps the vision tower off Triton on gfx1201.

vLLM 0.29's Qwen3-VL vision tower runs three Triton kernels on RDNA4 by default: the attention (flash_attn's Triton-AMD
backend), the rotary embedding (flash_attn.ops.triton.rotary) and the position-embedding interpolation
(qwen3_vl.triton_pos_embed_interpolate). With this plugin loaded (`paiton_q4_vision` in VLLM_PLUGINS, set by the
entrypoint only with --vision) and the server started with `--mm-encoder-attn-backend TORCH_SDPA`, all three run in
native HIP from libq4vit_h72.so:
  * attention: the 27B release's head-dim-72 kernel (attn_vit_h72_bf16), one varlen launch per layer over all images
    of the batch;
  * rotary: q4vit_rotary_neox_bf16 (fp32 math, one rounding, as the Triton kernel);
  * position embedding: q4vit_pos_embed_bf16 (the Triton kernel's bilinear weights and spatial-merge order).
Shapes or dtypes these do not cover fall back to vLLM's torch code (SDPA, forward_native, pos_embed_interpolate_native),
never to Triton. vLLM's torch fallbacks for rotary and position embedding also hold about 0.9 GiB more at the
profile run of a 4K image, which the context limit cannot spare. Without --vision the plugin is not loaded.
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
        f = _lib.q4vit_rotary_neox_bf16
        f.restype = ctypes.c_int
        f.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_longlong] + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        f = _lib.q4vit_pos_embed_bf16
        f.restype = ctypes.c_int
        f.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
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


def _stream():
    import torch
    return ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)


def rotary(x, cos, sin):
    """x: [..., seq, heads, head_dim] bf16 contiguous; cos, sin: [seq, head_dim // 2] bf16. Neox halves."""
    import torch
    out = torch.empty_like(x)
    rc = lib().q4vit_rotary_neox_bf16(x.data_ptr(), cos.data_ptr(), sin.data_ptr(), out.data_ptr(),
                                      x.numel() // (x.shape[-2] * x.shape[-1]), x.shape[-2], x.shape[-1], cos.shape[0], _stream())
    if rc:
        raise RuntimeError(f"q4vit_rotary_neox_bf16 returned {rc}")
    return out


def pos_embed(embed_weight, t, h, w, num_grid_per_side, m_size, dtype):
    """(t * h * w, hidden) bf16, the frames repeated (images: t = 1)."""
    import torch
    hidden = embed_weight.shape[1]
    out = torch.empty(h * w, hidden, device=embed_weight.device, dtype=dtype)
    rc = lib().q4vit_pos_embed_bf16(embed_weight.data_ptr(), out.data_ptr(), h, w, num_grid_per_side, m_size, hidden, _stream())
    if rc:
        raise RuntimeError(f"q4vit_pos_embed_bf16 returned {rc}")
    return out if t == 1 else out.repeat(t, 1)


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
    if not getattr(ApplyRotaryEmb.forward_hip, "_paiton_q4", False):
        native_rot = ApplyRotaryEmb.forward_native

        def forward_hip(self, x, cos, sin):
            if (self.is_neox_style and x.dtype == torch.bfloat16 and cos.dtype == torch.bfloat16 and sin.dtype == torch.bfloat16
                    and x.is_contiguous() and cos.is_contiguous() and sin.is_contiguous() and x.dim() in (3, 4)
                    and cos.dim() == 2 and cos.shape == sin.shape and x.shape[-3] == cos.shape[0]
                    and x.shape[-1] == 2 * cos.shape[1]):
                return rotary(x, cos, sin)
            return native_rot(self, x, cos, sin)

        forward_hip._paiton_q4 = True
        ApplyRotaryEmb.forward_hip = forward_hip
        done.append("rotary: native q4vit_rotary_neox_bf16")
    if not getattr(qwen3_vl.pos_embed_interpolate_native, "_paiton_q4", False):
        native_pe = qwen3_vl.pos_embed_interpolate_native

        def interpolate(embed_weight, t, h, w, num_grid_per_side, m_size, dtype):
            if embed_weight.dtype == torch.bfloat16 and dtype == torch.bfloat16 and embed_weight.is_contiguous():
                return pos_embed(embed_weight, t, h, w, num_grid_per_side, m_size, dtype)
            return native_pe(embed_weight, t, h, w, num_grid_per_side, m_size, dtype)

        interpolate._paiton_q4 = True
        qwen3_vl.HAS_TRITON = False  # fast_pos_embed_interpolate then calls the module's pos_embed_interpolate_native
        qwen3_vl.pos_embed_interpolate_native = interpolate
        done.append("pos-embed: native q4vit_pos_embed_bf16")
    return done


def register() -> None:
    """vLLM general-plugin entry point: runs in every vLLM process."""
    logger.info("[paiton.q4.vision] %s (pid %d)", "; ".join(install()), os.getpid())
