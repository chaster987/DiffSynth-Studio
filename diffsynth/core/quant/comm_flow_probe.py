"""White-box DiT communication-flow probe, parallel-orthogonal residual decomposition,
zero-overhead parallel gain rescue, and early-stop x0 trajectory verification.

Clean-room Apache-2.0 implementation native to DiffSynth-Studio.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any, Callable, Optional, Sequence

import torch
import torch.nn as nn

from .backends.convrot import ConvRotInt4Linear, ConvRotInt8Linear


_BLOCK_IDX_RE = re.compile(r"(?:layers|blocks|transformer_blocks|single_transformer_blocks|double_blocks)\.(\d+)\.")


@dataclass(frozen=True)
class ResidualDecomposition:
    """Parallel-orthogonal decomposition of quantization error `v = y_cand - y_ref`."""

    total_err_sq: float
    parallel_err_sq: float
    orthogonal_err_sq: float
    ref_energy_sq: float
    parallel_frac: float
    scalar_gain: float
    rescued_err_sq: float
    num_tokens: int


@dataclass(frozen=True)
class GainRescueReport:
    """Before/after error summary for zero-overhead parallel gain rescaling."""

    err_before: float
    err_after: float
    reduction_pct: float
    gain_mean: float
    gain_min: float
    gain_max: float
    channels_adjusted: int


@dataclass
class LayerFlowStats:
    """Measured white-box communication-flow statistics for one `nn.Linear` layer."""

    name: str
    role: str
    block_index: int
    rel_depth: float
    num_calls: int
    mean_in_norm: float
    mean_out_norm: float
    centered_out_energy: float
    injection_ratio: float
    flow_weight: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def classify_dit_layer_role(layer_name: str) -> str:
    """Classify a DiT `nn.Linear` layer into a structural communication role."""
    low = layer_name.lower()
    if any(tok in low for tok in ("adaln", "mod", "embed", "final", "norm_out", "time_", "t_embed", "x_embed", "cap_embed")):
        return "mod_io"
    if any(tok in low for tok in (".wo", "to_out", "o_proj", "attn.out", "attn.proj", "out_proj", "attn.o")):
        return "attn_out"
    if any(tok in low for tok in (".wk", ".wv", "to_k", "to_v", "k_proj", "v_proj", "add_k_proj", "add_v_proj", "attn.k", "attn.v")):
        return "attn_kv"
    if any(tok in low for tok in (".wq", "to_q", "q_proj", "add_q_proj", "attn.q")):
        return "attn_q"
    if "qkv" in low:
        return "attn_qkv"
    if any(tok in low for tok in ("ffn", "mlp", "feed_forward", ".w1", ".w2", ".w3", "fc1", "fc2", "net.0", "net.2")):
        if any(tok in low for tok in ("down", ".w2", "fc2", "net.2")):
            return "ffn_down"
        return "ffn_up"
    return "other"


def parse_block_index(layer_name: str) -> int:
    """Extract transformer block index from a module name, or -1 if non-block."""
    m = _BLOCK_IDX_RE.search(layer_name)
    if m is not None:
        return int(m.group(1))
    return -1


@torch.no_grad()
def decompose_parallel_orthogonal(
    y_cand: torch.Tensor,
    y_ref: torch.Tensor,
    *,
    centered: bool = True,
    eps: float = 1e-12,
) -> ResidualDecomposition:
    """Decompose output perturbation `v = y_cand - y_ref` along reference signal `d`.

    When `centered=True`, subtracts the token-axis DC mean per channel before decomposition
    so channel DC offsets do not mask AC structural error. Guarantees the exact Pythagorean
    identity `parallel_err_sq + orthogonal_err_sq == total_err_sq`.
    """
    yc = y_cand.detach().to(torch.float32).reshape(-1, y_cand.shape[-1])
    yr = y_ref.detach().to(torch.float32).reshape(-1, y_ref.shape[-1])
    n_tok = int(yr.shape[0])

    if centered and n_tok > 1:
        d = yr - yr.mean(dim=0, keepdim=True)
        yc_c = yc - yc.mean(dim=0, keepdim=True)
    else:
        d = yr
        yc_c = yc

    v = yc_c - d
    ref_energy_sq = float(torch.sum(d * d).item())
    total_err_sq = float(torch.sum(v * v).item())

    if ref_energy_sq <= eps:
        return ResidualDecomposition(
            total_err_sq=total_err_sq,
            parallel_err_sq=0.0,
            orthogonal_err_sq=total_err_sq,
            ref_energy_sq=ref_energy_sq,
            parallel_frac=0.0,
            scalar_gain=1.0,
            rescued_err_sq=total_err_sq,
            num_tokens=n_tok,
        )

    dot_vd = float(torch.sum(v * d).item())
    gamma = dot_vd / ref_energy_sq
    parallel_err_sq = min(total_err_sq, (dot_vd * dot_vd) / ref_energy_sq)
    orthogonal_err_sq = max(0.0, total_err_sq - parallel_err_sq)
    parallel_frac = parallel_err_sq / max(total_err_sq, eps)

    # Optimal scalar gain alpha* minimizing ||alpha * yc_c - d||^2
    cand_energy_sq = float(torch.sum(yc_c * yc_c).item())
    if cand_energy_sq > eps:
        dot_cd = float(torch.sum(yc_c * d).item())
        scalar_gain = dot_cd / cand_energy_sq
        rescued_diff = scalar_gain * yc_c - d
        rescued_err_sq = float(torch.sum(rescued_diff * rescued_diff).item())
    else:
        scalar_gain = 1.0
        rescued_err_sq = total_err_sq

    return ResidualDecomposition(
        total_err_sq=total_err_sq,
        parallel_err_sq=parallel_err_sq,
        orthogonal_err_sq=orthogonal_err_sq,
        ref_energy_sq=ref_energy_sq,
        parallel_frac=parallel_frac,
        scalar_gain=scalar_gain,
        rescued_err_sq=rescued_err_sq,
        num_tokens=n_tok,
    )


@torch.no_grad()
def compute_channel_gain_rescue(
    y_cand: torch.Tensor,
    y_ref: torch.Tensor,
    *,
    centered: bool = True,
    clamp_range: tuple[float, float] = (0.75, 1.35),
    eps: float = 1e-10,
) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    """Compute optimal per-output-channel rescale `alpha` and bias shift `delta_b`.

    Returns `(alpha [out], delta_b [out], err_before_sq, err_after_sq)` in float32.
    """
    yc = y_cand.detach().to(torch.float32).reshape(-1, y_cand.shape[-1])
    yr = y_ref.detach().to(torch.float32).reshape(-1, y_ref.shape[-1])
    n_tok = int(yr.shape[0])

    if centered and n_tok > 1:
        mu_r = yr.mean(dim=0)
        mu_c = yc.mean(dim=0)
        dr = yr - mu_r.unsqueeze(0)
        dc = yc - mu_c.unsqueeze(0)
    else:
        mu_r = torch.zeros(yr.shape[-1], dtype=torch.float32, device=yr.device)
        mu_c = torch.zeros(yc.shape[-1], dtype=torch.float32, device=yc.device)
        dr = yr
        dc = yc

    err_before = torch.sum((dc - dr) ** 2, dim=0)
    denom = torch.sum(dc * dc, dim=0)
    numer = torch.sum(dc * dr, dim=0)
    valid = (denom > eps) & (torch.sum(dr * dr, dim=0) > eps)

    alpha = torch.ones_like(denom)
    raw_alpha = torch.where(valid, numer / denom.clamp(min=eps), torch.ones_like(denom))
    lo, hi = float(clamp_range[0]), float(clamp_range[1])
    cand_alpha = raw_alpha.clamp(min=lo, max=hi)

    err_after_cand = torch.sum((dc * cand_alpha.unsqueeze(0) - dr) ** 2, dim=0)
    improved = valid & (err_after_cand < err_before)
    alpha = torch.where(improved, cand_alpha, alpha)
    delta_b = torch.where(improved, mu_r - alpha * mu_c, torch.zeros_like(mu_r))

    err_after = torch.sum((dc * alpha.unsqueeze(0) - dr) ** 2, dim=0)
    return alpha, delta_b, float(err_before.sum().item()), float(err_after.sum().item())


@torch.no_grad()
def apply_parallel_gain_rescue(
    quant_linear: nn.Module,
    x_calib: torch.Tensor,
    y_ref: torch.Tensor,
    *,
    centered: bool = True,
    clamp_range: tuple[float, float] = (0.75, 1.35),
    adjust_bias: bool = True,
) -> GainRescueReport:
    """Apply zero-overhead per-channel parallel gain rescue to a ConvRot quantized linear layer.

    Folds the optimal per-channel amplitude factor `alpha` directly into `weight_scale`
    (0 extra bytes, 0 extra runtime FLOPs). Only accepts channels that strictly reduce error.
    """
    if not isinstance(quant_linear, (ConvRotInt8Linear, ConvRotInt4Linear)):
        raise TypeError(
            f"`apply_parallel_gain_rescue` supports ConvRotInt8Linear / ConvRotInt4Linear, "
            f"got {type(quant_linear).__name__}."
        )

    dev = quant_linear.weight.device
    x_dev = x_calib.to(device=dev, dtype=quant_linear.compute_dtype)
    y_cand = quant_linear(x_dev).to(torch.float32)
    y_ref_dev = y_ref.to(device=dev, dtype=torch.float32)

    alpha, delta_b, err_before, err_after = compute_channel_gain_rescue(
        y_cand, y_ref_dev, centered=centered, clamp_range=clamp_range
    )

    adjusted_mask = (alpha - 1.0).abs() > 1e-6
    n_adj = int(adjusted_mask.sum().item())
    if n_adj > 0:
        if isinstance(quant_linear, ConvRotInt8Linear):
            quant_linear.weight_scale.mul_(alpha.to(device=dev, dtype=quant_linear.weight_scale.dtype))
        else:
            quant_linear.weight_scale.mul_(alpha.to(device=dev, dtype=quant_linear.weight_scale.dtype).unsqueeze(1))
        if adjust_bias and quant_linear.bias is not None:
            quant_linear.bias.data.add_(delta_b.to(device=dev, dtype=quant_linear.bias.dtype))

    reduction_pct = 100.0 * (err_before - err_after) / max(err_before, 1e-12)
    return GainRescueReport(
        err_before=err_before,
        err_after=err_after,
        reduction_pct=reduction_pct,
        gain_mean=float(alpha.mean().item()),
        gain_min=float(alpha.min().item()),
        gain_max=float(alpha.max().item()),
        channels_adjusted=n_adj,
    )


class CommFlowProbe:
    """White-box DiT communication-flow probe for sensitivity weighting & dynamic telemetry.

    Hooks `nn.Linear` layers during calibration steps to measure:
      - Centered output variance energy (avoiding DC mean masking and small-norm inflation);
      - Residual injection magnitude (`||y|| / ||x||`);
      - Architectural communication roles (`attn_out` projection sink, deep-half `attn_kv`
        non-local highway, `mod_io` global conditioning) with depth-aware flow weights;
      - Optional step-by-step block telemetry (`step_traces`) for video DiT acceleration studies.
    """

    def __init__(
        self,
        *,
        wo_weight: float = 2.5,
        kv_deep_weight: float = 2.0,
        kv_shallow_weight: float = 1.0,
        mod_io_weight: float = 3.0,
        q_weight: float = 1.15,
        ffn_weight: float = 1.0,
        deep_threshold: float = 0.5,
        record_step_traces: bool = False,
    ):
        self.wo_weight = float(wo_weight)
        self.kv_deep_weight = float(kv_deep_weight)
        self.kv_shallow_weight = float(kv_shallow_weight)
        self.mod_io_weight = float(mod_io_weight)
        self.q_weight = float(q_weight)
        self.ffn_weight = float(ffn_weight)
        self.deep_threshold = float(deep_threshold)
        self.record_step_traces = bool(record_step_traces)

        self.layer_stats: dict[str, LayerFlowStats] = {}
        self.step_traces: list[dict[str, Any]] = []
        self._current_step: int = 0

    def set_step(self, step_idx: int) -> None:
        """Tag subsequent hooked forward calls with the current denoising step index."""
        self._current_step = int(step_idx)

    @torch.no_grad()
    def collect(
        self,
        model: nn.Module,
        forward_fn: Callable[[], Any],
        *,
        layer_filter: Optional[Callable[[str, nn.Module], bool]] = None,
    ) -> dict[str, LayerFlowStats]:
        """Run `forward_fn` with lightweight forward hooks and populate `self.layer_stats`."""
        self.layer_stats.clear()
        self.step_traces.clear()

        targeted: list[tuple[str, nn.Linear]] = []
        for name, mod in model.named_modules():
            if not name or not isinstance(mod, nn.Linear):
                continue
            if layer_filter is not None and not layer_filter(name, mod):
                continue
            targeted.append((name, mod))

        block_indices = [parse_block_index(n) for n, _ in targeted]
        max_block = max([b for b in block_indices if b >= 0], default=0)

        acc: dict[str, dict[str, float]] = {}
        prev_out_dir: dict[str, torch.Tensor] = {}
        handles = []

        def make_hook(layer_name: str, role: str, blk_idx: int):
            def fwd_hook(_mod, inputs, output):
                if not inputs or not isinstance(inputs[0], torch.Tensor) or not isinstance(output, torch.Tensor):
                    return
                x = inputs[0].detach().to(torch.float32).reshape(-1, inputs[0].shape[-1])
                y = output.detach().to(torch.float32).reshape(-1, output.shape[-1])
                if x.numel() == 0 or y.numel() == 0:
                    return
                in_norm = float(x.norm(dim=-1).mean().item())
                out_norm = float(y.norm(dim=-1).mean().item())
                if y.shape[0] > 1:
                    yc = y - y.mean(dim=0, keepdim=True)
                else:
                    yc = y
                cent_energy = float(torch.sum(yc * yc).item()) / max(int(y.shape[0]), 1)
                inj = out_norm / max(in_norm, 1e-8)

                st = acc.setdefault(
                    layer_name,
                    {"calls": 0.0, "in_norm": 0.0, "out_norm": 0.0, "cent_energy": 0.0, "inj": 0.0},
                )
                st["calls"] += 1.0
                st["in_norm"] += in_norm
                st["out_norm"] += out_norm
                st["cent_energy"] += cent_energy
                st["inj"] += inj

                if self.record_step_traces and role in ("attn_out", "ffn_down", "attn_kv"):
                    # Track compact step-to-step mean channel direction cosine for video DiT telemetry
                    y_summary = y.mean(dim=0)
                    y_unit = y_summary / y_summary.norm().clamp(min=1e-8)
                    prev = prev_out_dir.get(layer_name)
                    cos_prev = float(torch.dot(y_unit, prev).item()) if prev is not None else 1.0
                    prev_out_dir[layer_name] = y_unit.detach()
                    self.step_traces.append(
                        {
                            "step": self._current_step,
                            "layer": layer_name,
                            "role": role,
                            "block": blk_idx,
                            "in_norm": round(in_norm, 5),
                            "out_norm": round(out_norm, 5),
                            "injection_ratio": round(inj, 5),
                            "centered_energy": round(cent_energy, 5),
                            "step_cos_sim": round(cos_prev, 5),
                        }
                    )
            return fwd_hook

        for name, mod in targeted:
            role = classify_dit_layer_role(name)
            blk_idx = parse_block_index(name)
            handles.append(mod.register_forward_hook(make_hook(name, role, blk_idx)))

        try:
            forward_fn()
        finally:
            for h in handles:
                h.remove()

        for name, _mod in targeted:
            role = classify_dit_layer_role(name)
            blk_idx = parse_block_index(name)
            rel_depth = (blk_idx / float(max_block)) if (blk_idx >= 0 and max_block > 0) else 0.0
            st = acc.get(name)
            if st and st["calls"] > 0:
                c = st["calls"]
                mean_in = st["in_norm"] / c
                mean_out = st["out_norm"] / c
                cent_e = st["cent_energy"] / c
                inj = st["inj"] / c
                n_calls = int(c)
            else:
                mean_in = mean_out = cent_e = inj = 0.0
                n_calls = 0

            fw = self._compute_flow_weight(role, rel_depth, inj)
            self.layer_stats[name] = LayerFlowStats(
                name=name,
                role=role,
                block_index=blk_idx,
                rel_depth=round(rel_depth, 4),
                num_calls=n_calls,
                mean_in_norm=mean_in,
                mean_out_norm=mean_out,
                centered_out_energy=cent_e,
                injection_ratio=inj,
                flow_weight=fw,
            )
        return self.layer_stats

    def _compute_flow_weight(self, role: str, rel_depth: float, injection_ratio: float) -> float:
        if role == "mod_io":
            return self.mod_io_weight
        if role == "attn_out":
            # Projection sink: boost with bounded measured residual injection ratio
            inj_boost = min(1.5, max(0.85, 0.85 + 0.5 * injection_ratio))
            return self.wo_weight * inj_boost
        if role in ("attn_kv", "attn_qkv"):
            if rel_depth >= self.deep_threshold:
                ramp = (rel_depth - self.deep_threshold) / max(1.0 - self.deep_threshold, 1e-6)
                return self.kv_shallow_weight + (self.kv_deep_weight - self.kv_shallow_weight) * (0.5 + 0.5 * ramp)
            return self.kv_shallow_weight
        if role == "attn_q":
            return self.q_weight
        return self.ffn_weight

    def weight_for(self, layer_name: str, default: float = 1.0) -> float:
        st = self.layer_stats.get(layer_name)
        return st.flow_weight if st is not None else float(default)

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": {
                "wo_weight": self.wo_weight,
                "kv_deep_weight": self.kv_deep_weight,
                "kv_shallow_weight": self.kv_shallow_weight,
                "mod_io_weight": self.mod_io_weight,
                "q_weight": self.q_weight,
                "ffn_weight": self.ffn_weight,
                "deep_threshold": self.deep_threshold,
            },
            "layers": {k: v.to_dict() for k, v in self.layer_stats.items()},
            "step_traces": self.step_traces,
        }


@torch.no_grad()
def verify_early_trajectory(
    step_velocity_fn: Callable[[int, torch.Tensor], torch.Tensor],
    init_latents: torch.Tensor,
    sigmas: Sequence[float],
    ref_x0_preds: Sequence[torch.Tensor],
    *,
    num_steps: int = 2,
) -> dict[str, float]:
    """Evaluate a candidate quantized DiT via early-stop Flow-Matching `x_hat_0` trajectory drift.

    Computes `x_hat_0 = x_t - sigma_t * v_t` over the first `num_steps` steps (no VAE decode)
    and compares against golden reference `ref_x0_preds` using centered parallel-orthogonal
    decomposition.
    """
    k = min(int(num_steps), len(sigmas) - 1, len(ref_x0_preds))
    if k <= 0:
        raise ValueError("Need at least 1 early step with valid sigmas and reference x0 predictions.")

    x_t = init_latents.clone()
    total_mse = 0.0
    total_centered_err = 0.0
    total_orth_err = 0.0
    total_ref_energy = 0.0

    for step_idx in range(k):
        sigma_t = float(sigmas[step_idx])
        sigma_next = float(sigmas[step_idx + 1])
        v_t = step_velocity_fn(step_idx, x_t)
        x0_hat = x_t.to(torch.float32) - sigma_t * v_t.to(torch.float32)
        ref_x0 = ref_x0_preds[step_idx].to(device=x0_hat.device, dtype=torch.float32)

        diff = x0_hat - ref_x0
        total_mse += float(torch.mean(diff * diff).item())
        decomp = decompose_parallel_orthogonal(x0_hat, ref_x0, centered=True)
        total_centered_err += decomp.total_err_sq / max(decomp.num_tokens, 1)
        total_orth_err += decomp.orthogonal_err_sq / max(decomp.num_tokens, 1)
        total_ref_energy += decomp.ref_energy_sq / max(decomp.num_tokens, 1)

        # Euler Flow-Matching step update
        x_t = (x_t.to(torch.float32) + (sigma_next - sigma_t) * v_t.to(torch.float32)).to(init_latents.dtype)

    return {
        "steps_evaluated": float(k),
        "x0_mse": total_mse / k,
        "x0_centered_err": total_centered_err / k,
        "x0_orth_err": total_orth_err / k,
        "x0_rel_centered_err": total_centered_err / max(total_ref_energy, 1e-12),
        "x0_parallel_frac": max(0.0, 1.0 - total_orth_err / max(total_centered_err, 1e-12)),
    }
