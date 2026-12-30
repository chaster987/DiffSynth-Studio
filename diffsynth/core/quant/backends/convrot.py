r"""Cross-hardware ConvRot (Regular Hadamard Rotation) quantization backend for DiffSynth-Studio.

Provides drop-in `nn.Linear` quantized layers with block-wise Regular Hadamard rotation
matching the comfy-kitchen / EntroPack / xpu-fast-ops orthogonal basis:
    H4 = [[ 1,  1,  1, -1],
          [ 1,  1, -1,  1],
          [ 1, -1,  1,  1],
          [-1,  1,  1,  1]] / 2,   H_{4^k} = H4^{\otimes k},   H_G H_G^T = I, H_G = H_G^T.

Registered methods:
- `convrot_int8_w8a8`: W8A8 symmetric INT8 weight + per-row dynamic INT8 activation with
  ConvRot rotation. Dispatches to `xpu_fast_ops` SYCL+oneDNN / Triton-XPU when available on
  Intel Arc XPU, zero-copy TN `torch._int_mm` on XPU and CUDA, and exact fallback elsewhere.
  Supports online rotation-space LoRA (`attach_convrot_lora`) that shares the rotated INT8
  input `(X H)` and row scales with the backbone without dequantizing or merging.
- `convrot_int8_w8a16`: W8A16 weight-only ConvRot INT8 (for activation-sensitive layers).
- `convrot_int4_w4a16`: W4A16 packed 4-bit (2 nibbles/byte `uint8`) groupwise symmetric
  weight quantization in the ConvRot rotated domain (~4.25-4.5 bpp actual storage), enabling
  true multi-bitwidth mixed quantization (`BF16 / INT8 / INT4`) across both CUDA and XPU.

All quantized layers subclass `(DtypeGuardMixin, torch.nn.Linear)`, keep every serialized tensor
under `<layer_name>.*`, support `meta` shells for Disk Offload, and pass gradients to their
inputs (`is_differentiable=True`) for frozen-base LoRA training.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...vram.dtype_guard import DtypeGuardMixin
from ..base import BackendConfig, QuantBackend, register_quant_backend
from ..config import register_quant_method

try:
    from xpu_fast_ops.sycl_ext import load_sycl_ext as _load_xpu_sycl_ext
except Exception:
    _load_xpu_sycl_ext = None


_HADAMARD_CACHE: dict[tuple[int, str, torch.dtype], torch.Tensor] = {}


def _resolve_convrot_groupsize(in_features: int, convrot: bool, requested_groupsize: int) -> tuple[bool, int]:
    """Deterministically resolve effective `(use_convrot, group_size)` from layer width.

    `requested_groupsize` must be a power of 4 >= 4. If `in_features` is not divisible by
    `requested_groupsize`, steps down by factors of 4 (`256 -> 64 -> 16 -> 4`). If not
    divisible by 4, disables rotation for that layer cleanly.
    """
    if not convrot:
        return False, 1
    gs = int(requested_groupsize)
    if gs < 4 or (gs & (gs - 1)) != 0 or ((gs.bit_length() - 1) % 2) != 0:
        raise ValueError(f"`convrot_groupsize` must be a power of 4 >= 4, got {requested_groupsize}.")
    while gs >= 4 and in_features % gs != 0:
        gs //= 4
    if gs < 4:
        return False, 1
    return True, gs


def build_regular_hadamard(
    size: int,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build normalized symmetric orthogonal Regular Hadamard matrix `H_size`."""
    dev = torch.device(device)
    key = (size, str(dev), dtype)
    cached = _HADAMARD_CACHE.get(key)
    if cached is not None:
        return cached
    if size < 4 or (size & (size - 1)) != 0 or ((size.bit_length() - 1) % 2) != 0:
        raise ValueError(f"Regular Hadamard size must be a power of 4 >= 4, got {size}.")
    h4 = torch.tensor(
        [[1.0, 1.0, 1.0, -1.0], [1.0, 1.0, -1.0, 1.0], [1.0, -1.0, 1.0, 1.0], [-1.0, 1.0, 1.0, 1.0]],
        dtype=torch.float32,
        device=dev,
    )
    h = h4
    cur = 4
    while cur < size:
        h = torch.kron(h, h4)
        cur *= 4
    h = (h / math.sqrt(size)).to(dtype).contiguous()
    _HADAMARD_CACHE[key] = h
    return h


def apply_regular_hadamard(x: torch.Tensor, group_size: int) -> torch.Tensor:
    """Apply block-wise Regular Hadamard transform `x @ H_G` along the last dimension.

    Because `H_G` is symmetric orthogonal (`H_G^T = H_G = H_G^{-1}`), the same transform
    serves as both forward and inverse rotation.
    """
    if group_size <= 1:
        return x
    orig_shape = x.shape
    k = orig_shape[-1]
    if k % group_size != 0:
        raise ValueError(f"Last dimension {k} is not divisible by convrot group_size {group_size}.")
    n_groups = k // group_size
    x_f = x.to(torch.float32).reshape(-1, n_groups, group_size)
    if group_size <= 256:
        # Radix-4 butterfly: O(N log4 G), zero matrix DRAM load.
        stages = (group_size.bit_length() - 1) // 2
        y = x_f
        for stage in range(stages):
            stride = 1 << (2 * stage)
            outer = group_size // (4 * stride)
            view = y.reshape(-1, n_groups, outer, 4, stride)
            a, b, c, d = view[:, :, :, 0, :], view[:, :, :, 1, :], view[:, :, :, 2, :], view[:, :, :, 3, :]
            s = a + b + c + d
            y = torch.stack((s - 2.0 * d, s - 2.0 * c, s - 2.0 * b, s - 2.0 * a), dim=3).reshape(
                -1, n_groups, group_size
            )
        y = y * (1.0 / math.sqrt(group_size))
    else:
        h = build_regular_hadamard(group_size, device=x.device, dtype=torch.float32)
        y = torch.matmul(x_f, h)
    return y.reshape(orig_shape)


def quantize_rowwise_int8(x_f32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-row INT8 quantization returning `(q_i8, scale_f32)`."""
    absmax = x_f32.abs().amax(dim=-1, keepdim=True)
    scale = (absmax / 127.0).clamp(min=1e-12)
    q = torch.clamp(torch.round(x_f32 / scale), -127.0, 127.0).to(torch.int8).contiguous()
    return q, scale.squeeze(-1).contiguous()


def _int8_gemm_nt(
    x_q: torch.Tensor,
    w_q: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    bias: Optional[torch.Tensor],
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Compute `(x_q @ w_q.T) * (x_scale[:, None] * w_scale[None, :]) + bias`.

    Uses:
    1. `xpu_fast_ops` native SYCL+oneDNN `s8->bf16` fused GEMM when available on XPU;
    2. Zero-copy TN `torch._int_mm(x_q, w_q.t())` on XPU and CUDA (avoiding the 4x layout
       regression from `.t().contiguous()`);
    3. Exact INT32 fallback for small/unaligned shapes or CPU.
    """
    dev_type = x_q.device.type
    m, k = x_q.shape
    n = w_q.shape[0]

    # Path 1: Native SYCL+oneDNN fused W8A8 on Intel Arc XPU
    if dev_type == "xpu" and _load_xpu_sycl_ext is not None:
        ext = _load_xpu_sycl_ext()
        if ext is not None and out_dtype == torch.bfloat16:
            b_arg = bias.to(device=x_q.device, dtype=torch.bfloat16) if bias is not None else None
            return ext.onednn_w8a8_gemm(
                x_q.contiguous(), w_q.contiguous(), x_scale.contiguous(), w_scale.contiguous(), b_arg, None, True, True
            )

    # Path 2: Zero-copy TN `torch._int_mm` on XPU or CUDA
    use_int_mm = False
    if hasattr(torch, "_int_mm"):
        if dev_type == "xpu" and m > 0 and k > 0 and n > 0:
            use_int_mm = True
        elif dev_type == "cuda" and m > 16 and (k % 8 == 0) and (n % 8 == 0):
            use_int_mm = True

    if use_int_mm:
        acc = torch._int_mm(x_q.contiguous(), w_q.t())
    elif dev_type in ("cuda", "xpu"):
        # Small/unaligned edge shapes: exact FP32 accumulation on device avoids host sync
        acc = torch.matmul(x_q.to(torch.float32), w_q.to(torch.float32).t())
    else:
        acc = torch.matmul(x_q.to(torch.int32), w_q.t().to(torch.int32))

    out = acc.to(torch.float32) * (x_scale.reshape(-1, 1) * w_scale.reshape(1, -1))
    if bias is not None:
        out = out + bias.to(device=out.device, dtype=torch.float32).reshape(1, -1)
    return out.to(out_dtype)


def _rotate_and_quantize_activation(
    x_2d: torch.Tensor,
    use_convrot: bool,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse activation ConvRot rotation + per-row INT8 quantization (with SYCL fast path on XPU)."""
    if use_convrot and group_size == 256 and x_2d.device.type == "xpu" and _load_xpu_sycl_ext is not None:
        ext = _load_xpu_sycl_ext()
        if ext is not None and hasattr(ext, "rht256_quant"):
            x_bf16 = x_2d if x_2d.dtype == torch.bfloat16 else x_2d.to(torch.bfloat16)
            return ext.rht256_quant(x_bf16.contiguous())
    x_rot = apply_regular_hadamard(x_2d, group_size) if use_convrot else x_2d.to(torch.float32)
    return quantize_rowwise_int8(x_rot)


def _dequantize_convrot_int8(
    weight_q: torch.Tensor,
    weight_scale: torch.Tensor,
    use_convrot: bool,
    group_size: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Reconstruct unrotated FP weight from ConvRot INT8 codes and per-channel scales."""
    w_rot = weight_q.to(torch.float32) * weight_scale.to(torch.float32).unsqueeze(1)
    w_fp = apply_regular_hadamard(w_rot, group_size) if use_convrot else w_rot
    return w_fp.to(dtype)


def _pack_int4_signed(codes: torch.Tensor) -> torch.Tensor:
    """Pack signed int4 values in `[-8, 7]` (shape `[N, K]`, K even) into `uint8 [N, K // 2]`."""
    u = (codes.to(torch.int16) + 8).clamp(0, 15).to(torch.uint8)
    low = u[:, 0::2]
    high = u[:, 1::2]
    return (low | (high << 4)).contiguous()


def _unpack_int4_signed(packed: torch.Tensor, in_features: int) -> torch.Tensor:
    """Unpack `uint8 [N, ceil(K/2)]` back to signed `float32 [N, K]` in `[-8, 7]`."""
    n, half = packed.shape
    low = (packed & 0x0F).to(torch.int16) - 8
    high = ((packed >> 4) & 0x0F).to(torch.int16) - 8
    out = torch.stack((low, high), dim=-1).reshape(n, half * 2)
    return out[:, :in_features].to(torch.float32)


def _quantize_convrot_int4(
    weight: torch.Tensor,
    use_convrot: bool,
    convrot_groupsize: int,
    quant_group_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate weight with ConvRot and symmetrically quantize to packed signed INT4 per group."""
    out_features, in_features = weight.shape
    w_f32 = apply_regular_hadamard(weight.to(torch.float32), convrot_groupsize) if use_convrot else weight.to(torch.float32)
    padded_k = ((in_features + quant_group_size - 1) // quant_group_size) * quant_group_size
    if padded_k != in_features:
        w_f32 = F.pad(w_f32, (0, padded_k - in_features))
    groups = w_f32.view(out_features, padded_k // quant_group_size, quant_group_size)
    amax = groups.abs().amax(dim=-1)
    scale = (amax / 7.0).clamp(min=1e-12).to(torch.float32).contiguous()
    codes = torch.clamp(torch.round(groups / scale.unsqueeze(-1)), -8.0, 7.0).view(out_features, padded_k)
    packed = _pack_int4_signed(codes[:, : ((in_features + 1) // 2) * 2])
    return packed, scale


def _dequantize_convrot_int4_rotated(
    packed: torch.Tensor,
    weight_scale: torch.Tensor,
    in_features: int,
    quant_group_size: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Unpack ConvRot INT4 codes directly in the rotated domain (skips weight inverse Hadamard)."""
    codes = _unpack_int4_signed(packed, in_features)
    scales_expanded = weight_scale.to(torch.float32).repeat_interleave(quant_group_size, dim=1)[:, :in_features]
    return (codes * scales_expanded).to(dtype)


def _dequantize_convrot_int4(
    packed: torch.Tensor,
    weight_scale: torch.Tensor,
    in_features: int,
    use_convrot: bool,
    convrot_groupsize: int,
    quant_group_size: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Unpack ConvRot INT4 codes, rescale per group, and invert Regular Hadamard rotation."""
    w_rot = _dequantize_convrot_int4_rotated(packed, weight_scale, in_features, quant_group_size, torch.float32)
    w_fp = apply_regular_hadamard(w_rot, convrot_groupsize) if use_convrot else w_rot
    return w_fp.to(dtype)


class ConvRotOnlineLoRAAdapter:
    """Online rotation-space LoRA adapter attached to a `ConvRotInt8Linear`.

    Stores pre-rotated INT8 `A_rot = A @ H_G` and scaled BF16 `B^T` so forward reuses the
    backbone's rotated INT8 `(x_rot_q, x_rot_scale)` with zero dequantize-and-merge error.
    """

    def __init__(self, a_rot_q: torch.Tensor, a_rot_scale: torch.Tensor, b_t: torch.Tensor, name: str = ""):
        self.a_rot_q = a_rot_q
        self.a_rot_scale = a_rot_scale
        self.b_t = b_t
        self.name = name

    @classmethod
    @torch.no_grad()
    def from_lora_ab(
        cls,
        lora_down: torch.Tensor,
        lora_up: torch.Tensor,
        *,
        strength: float = 1.0,
        alpha: Optional[float] = None,
        use_convrot: bool = True,
        group_size: int = 256,
        dtype: torch.dtype = torch.bfloat16,
        name: str = "",
    ) -> "ConvRotOnlineLoRAAdapter":
        rank = int(lora_down.shape[0])
        eff_alpha = float(rank) if alpha is None else float(alpha)
        scale = float(strength) * (eff_alpha / float(rank))
        a_f32 = lora_down.detach().to(torch.float32)
        a_rot = apply_regular_hadamard(a_f32, group_size) if use_convrot else a_f32
        a_q, a_s = quantize_rowwise_int8(a_rot)
        b_t = (lora_up.detach().to(torch.float32) * scale).to(dtype).t().contiguous()
        return cls(a_q, a_s, b_t, name=name)

    def to(self, device: torch.device) -> "ConvRotOnlineLoRAAdapter":
        if self.a_rot_q.device != device:
            self.a_rot_q = self.a_rot_q.to(device=device)
            self.a_rot_scale = self.a_rot_scale.to(device=device)
            self.b_t = self.b_t.to(device=device)
        return self

    def apply_into(self, out_2d: torch.Tensor, x_rot_q: torch.Tensor, x_rot_scale: torch.Tensor) -> torch.Tensor:
        self.to(x_rot_q.device)
        h = _int8_gemm_nt(x_rot_q, self.a_rot_q, x_rot_scale, self.a_rot_scale, None, out_2d.dtype)
        b_t = self.b_t if self.b_t.dtype == out_2d.dtype else self.b_t.to(out_2d.dtype)
        return out_2d.addmm_(h, b_t)


class _ConvRotInt8Function(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_2d, weight_q, weight_scale, bias, use_convrot, group_size, activation_quant, online_loras):
        out_dtype = x_2d.dtype
        if activation_quant:
            x_q, x_s = _rotate_and_quantize_activation(x_2d, use_convrot, group_size)
            out = _int8_gemm_nt(x_q, weight_q, x_s, weight_scale, bias, out_dtype)
            if online_loras:
                out = out.clone()
                for adapter in online_loras:
                    adapter.apply_into(out, x_q, x_s)
        else:
            w_fp = _dequantize_convrot_int8(weight_q, weight_scale, use_convrot, group_size, out_dtype)
            b_arg = bias.to(out_dtype) if bias is not None else None
            out = F.linear(x_2d, w_fp, b_arg)
            if online_loras:
                x_q, x_s = _rotate_and_quantize_activation(x_2d, use_convrot, group_size)
                out = out.clone()
                for adapter in online_loras:
                    adapter.apply_into(out, x_q, x_s)

        ctx.save_for_backward(weight_q, weight_scale)
        ctx.use_convrot = use_convrot
        ctx.group_size = group_size
        ctx.has_bias = bias is not None
        return out

    @staticmethod
    def backward(ctx, grad_output):
        weight_q, weight_scale = ctx.saved_tensors
        grad_2d = grad_output.reshape(-1, grad_output.shape[-1])
        w_fp = _dequantize_convrot_int8(weight_q, weight_scale, ctx.use_convrot, ctx.group_size, grad_2d.dtype)
        grad_x = torch.mm(grad_2d, w_fp)
        grad_bias = grad_2d.sum(dim=0) if (ctx.has_bias and ctx.needs_input_grad[3]) else None
        return grad_x, None, None, grad_bias, None, None, None, None


class _ConvRotInt4Function(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_2d, packed_weight, weight_scale, bias, in_features, use_convrot, convrot_groupsize, quant_group_size):
        out_dtype = x_2d.dtype
        # Rotate input X instead of inverse-rotating the full [N, K] weight matrix:
        # since H_G is symmetric orthogonal, X (W_rot H_G)^T == (X H_G) W_rot^T.
        x_eff = apply_regular_hadamard(x_2d, convrot_groupsize).to(out_dtype) if use_convrot else x_2d
        w_rot = _dequantize_convrot_int4_rotated(packed_weight, weight_scale, in_features, quant_group_size, out_dtype)
        b_arg = bias.to(out_dtype) if bias is not None else None
        out = F.linear(x_eff, w_rot, b_arg)
        ctx.save_for_backward(packed_weight, weight_scale)
        ctx.in_features = in_features
        ctx.use_convrot = use_convrot
        ctx.convrot_groupsize = convrot_groupsize
        ctx.quant_group_size = quant_group_size
        ctx.has_bias = bias is not None
        return out

    @staticmethod
    def backward(ctx, grad_output):
        packed_weight, weight_scale = ctx.saved_tensors
        grad_2d = grad_output.reshape(-1, grad_output.shape[-1])
        w_rot = _dequantize_convrot_int4_rotated(
            packed_weight, weight_scale, ctx.in_features, ctx.quant_group_size, grad_2d.dtype
        )
        grad_x_rot = torch.mm(grad_2d, w_rot)
        grad_x = apply_regular_hadamard(grad_x_rot, ctx.convrot_groupsize).to(grad_2d.dtype) if ctx.use_convrot else grad_x_rot
        grad_bias = grad_2d.sum(dim=0) if (ctx.has_bias and ctx.needs_input_grad[3]) else None
        return grad_x, None, None, grad_bias, None, None, None, None


class ConvRotInt8Linear(DtypeGuardMixin, nn.Linear):
    """Cross-hardware ConvRot INT8 Linear (`W8A8` or `W8A16`) with online rotation-space LoRA support."""

    @property
    def dtype_guarded_tensor_names(self):
        return ("weight", "weight_scale")

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool,
        compute_dtype: torch.dtype,
        *,
        convrot: bool = True,
        convrot_groupsize: int = 256,
        activation_quant: bool = True,
    ):
        with torch.device("meta"):
            super().__init__(in_features, out_features, bias=bias, dtype=compute_dtype)
        del self.weight
        self.register_buffer("weight", torch.empty(out_features, in_features, dtype=torch.int8, device="meta"))
        self.register_buffer("weight_scale", torch.empty(out_features, dtype=torch.float32, device="meta"))
        self.compute_dtype = compute_dtype
        self.use_convrot, self.convrot_groupsize = _resolve_convrot_groupsize(in_features, convrot, convrot_groupsize)
        self.activation_quant = bool(activation_quant)
        self._online_loras: list[ConvRotOnlineLoRAAdapter] = []
        if self.bias is not None:
            self.bias.requires_grad_(False)

    def attach_convrot_lora(
        self,
        lora_down: torch.Tensor,
        lora_up: torch.Tensor,
        *,
        strength: float = 1.0,
        alpha: Optional[float] = None,
        name: str = "",
    ) -> ConvRotOnlineLoRAAdapter:
        """Attach an online rotation-space LoRA adapter sharing `(X H)` with this quantized layer."""
        adapter = ConvRotOnlineLoRAAdapter.from_lora_ab(
            lora_down,
            lora_up,
            strength=strength,
            alpha=alpha,
            use_convrot=self.use_convrot,
            group_size=self.convrot_groupsize,
            dtype=self.compute_dtype,
            name=name,
        )
        if not self.weight.is_meta:
            adapter.to(self.weight.device)
        self._online_loras.append(adapter)
        return adapter

    def clear_convrot_loras(self) -> None:
        self._online_loras.clear()

    def dequantize_weight(self, dtype: torch.dtype) -> torch.Tensor:
        return _dequantize_convrot_int8(self.weight, self.weight_scale, self.use_convrot, self.convrot_groupsize, dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        loras = tuple(self._online_loras) if self._online_loras else ()
        out = _ConvRotInt8Function.apply(
            x_2d,
            self.weight,
            self.weight_scale,
            self.bias,
            self.use_convrot,
            self.convrot_groupsize,
            self.activation_quant,
            loras,
        )
        return out.reshape(*orig_shape[:-1], self.out_features)


class ConvRotInt4Linear(DtypeGuardMixin, nn.Linear):
    """Cross-hardware ConvRot packed 4-bit (`W4A16`, groupwise symmetric) Linear."""

    @property
    def dtype_guarded_tensor_names(self):
        return ("weight", "weight_scale")

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool,
        compute_dtype: torch.dtype,
        *,
        convrot: bool = True,
        convrot_groupsize: int = 256,
        quant_group_size: int = 64,
    ):
        with torch.device("meta"):
            super().__init__(in_features, out_features, bias=bias, dtype=compute_dtype)
        del self.weight
        packed_k = (in_features + 1) // 2
        n_groups = (in_features + quant_group_size - 1) // quant_group_size
        self.register_buffer("weight", torch.empty(out_features, packed_k, dtype=torch.uint8, device="meta"))
        self.register_buffer("weight_scale", torch.empty(out_features, n_groups, dtype=torch.float32, device="meta"))
        self.compute_dtype = compute_dtype
        self.use_convrot, self.convrot_groupsize = _resolve_convrot_groupsize(in_features, convrot, convrot_groupsize)
        self.quant_group_size = int(quant_group_size)
        if self.bias is not None:
            self.bias.requires_grad_(False)

    def dequantize_weight(self, dtype: torch.dtype) -> torch.Tensor:
        return _dequantize_convrot_int4(
            self.weight,
            self.weight_scale,
            self.in_features,
            self.use_convrot,
            self.convrot_groupsize,
            self.quant_group_size,
            dtype,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        out = _ConvRotInt4Function.apply(
            x_2d,
            self.weight,
            self.weight_scale,
            self.bias,
            self.in_features,
            self.use_convrot,
            self.convrot_groupsize,
            self.quant_group_size,
        )
        return out.reshape(*orig_shape[:-1], self.out_features)


@dataclass
class ConvRotInt8W8A8Config(BackendConfig):
    convrot: bool = True
    convrot_groupsize: int = 256
    bits: int = field(init=False, default=8)
    activation_quant: bool = field(init=False, default=True)


@dataclass
class ConvRotInt8W8A16Config(BackendConfig):
    convrot: bool = True
    convrot_groupsize: int = 256
    bits: int = field(init=False, default=8)
    activation_quant: bool = field(init=False, default=False)


@dataclass
class ConvRotInt4W4A16Config(BackendConfig):
    convrot: bool = True
    convrot_groupsize: int = 256
    quant_group_size: int = 64
    bits: int = field(init=False, default=4)
    activation_quant: bool = field(init=False, default=False)


@register_quant_backend("convrot")
class ConvRotQuantBackend(QuantBackend):
    """Cross-hardware ConvRot quantization backend supporting Intel Arc XPU, NVIDIA CUDA, and CPU."""

    project_url = "https://github.com/chaster987/xpu-fast-ops"

    def capabilities(self) -> dict:
        return {
            "is_serializable": True,
            "is_differentiable": True,
            "is_compileable": False,
            "requires_calibration": False,
        }

    def quantized_linear_classes(self) -> tuple:
        return (ConvRotInt8Linear, ConvRotInt4Linear)

    def create_quantized_linear(
        self,
        linear: torch.nn.Linear,
        compute_device=None,
        model_device=None,
    ) -> torch.nn.Module:
        weight = linear.weight.detach()
        if compute_device is not None:
            weight = weight.to(device=compute_device)
        compute_dtype = weight.dtype
        use_convrot, eff_gs = _resolve_convrot_groupsize(
            linear.in_features, self.config.convrot, self.config.convrot_groupsize
        )

        if self.config.bits == 4:
            packed, scale = _quantize_convrot_int4(
                weight, use_convrot, eff_gs, self.config.quant_group_size
            )
            quant_linear = ConvRotInt4Linear(
                linear.in_features,
                linear.out_features,
                bias=linear.bias is not None,
                compute_dtype=compute_dtype,
                convrot=self.config.convrot,
                convrot_groupsize=self.config.convrot_groupsize,
                quant_group_size=self.config.quant_group_size,
            )
            quant_linear.weight = packed
            quant_linear.weight_scale = scale
        else:
            w_rot = apply_regular_hadamard(weight.to(torch.float32), eff_gs) if use_convrot else weight.to(torch.float32)
            w_q, w_s = quantize_rowwise_int8(w_rot)
            quant_linear = ConvRotInt8Linear(
                linear.in_features,
                linear.out_features,
                bias=linear.bias is not None,
                compute_dtype=compute_dtype,
                convrot=self.config.convrot,
                convrot_groupsize=self.config.convrot_groupsize,
                activation_quant=self.config.activation_quant,
            )
            quant_linear.weight = w_q
            quant_linear.weight_scale = w_s

        if linear.bias is not None:
            quant_linear.bias = nn.Parameter(
                linear.bias.detach().to(device=quant_linear.weight.device), requires_grad=False
            )
        return quant_linear if model_device is None else quant_linear.to(device=model_device)

    def create_quantized_linear_shell(self, linear: torch.nn.Linear, compute_dtype: torch.dtype) -> torch.nn.Module:
        if self.config.bits == 4:
            return ConvRotInt4Linear(
                linear.in_features,
                linear.out_features,
                bias=linear.bias is not None,
                compute_dtype=compute_dtype,
                convrot=self.config.convrot,
                convrot_groupsize=self.config.convrot_groupsize,
                quant_group_size=self.config.quant_group_size,
            )
        return ConvRotInt8Linear(
            linear.in_features,
            linear.out_features,
            bias=linear.bias is not None,
            compute_dtype=compute_dtype,
            convrot=self.config.convrot,
            convrot_groupsize=self.config.convrot_groupsize,
            activation_quant=self.config.activation_quant,
        )

    def dequantize_to_linear(
        self,
        module: torch.nn.Module,
        compute_dtype: torch.dtype,
        compute_device=None,
        model_device=None,
    ) -> torch.nn.Linear:
        if compute_device is not None:
            module = module.to(device=compute_device)
        fp_weight = module.dequantize_weight(compute_dtype)
        linear = nn.Linear(module.in_features, module.out_features, bias=module.bias is not None, device="meta")
        linear.weight = nn.Parameter(fp_weight, requires_grad=False)
        if module.bias is not None:
            linear.bias = nn.Parameter(
                module.bias.detach().to(dtype=compute_dtype, device=fp_weight.device), requires_grad=False
            )
        return linear if model_device is None else linear.to(device=model_device)


register_quant_method(
    "convrot_int8_w8a8",
    "convrot",
    ConvRotInt8W8A8Config.from_kwargs,
    label="W8A8, int8 + Regular Hadamard ConvRot + online rotation-space LoRA (CUDA / Intel Arc XPU / CPU)",
)
register_quant_method(
    "convrot_int8_w8a16",
    "convrot",
    ConvRotInt8W8A16Config.from_kwargs,
    label="W8A16, int8 weight-only + Regular Hadamard ConvRot (CUDA / Intel Arc XPU / CPU)",
)
register_quant_method(
    "convrot_int4_w4a16",
    "convrot",
    ConvRotInt4W4A16Config.from_kwargs,
    label="W4A16, packed int4 groupwise + Regular Hadamard ConvRot (CUDA / Intel Arc XPU / CPU)",
)
