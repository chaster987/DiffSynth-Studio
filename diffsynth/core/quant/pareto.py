"""Exact Multi-Choice Knapsack (MCKP) Pareto Mixed-Quantization Planner for DiffSynth-Studio.

Given a model and a set of candidate quantization configs (including native FP keep-precision
options such as `"bf16"` and any `QuantizeConfig` registered in `diffsynth.core.quant`),
`ParetoQuantPlanner`:
  1. Optionally collects lightweight calibration activations across diffusion timesteps via
     forward hooks (`calibrate_activations`), capturing joint weight + dynamic activation
     quantization sensitivity (essential for W8A8 methods such as ConvRot / EntroPack / TorchAO).
  2. Measures each `(layer, candidate)` pair's output distortion `Delta_{i,c}` and exact
     serialized byte cost `b_{i,c}` (packed tensors + scales/markers + safetensors header
     entry overhead).
  3. Solves the exact Multi-Choice Knapsack Problem (MCKP) globally to integer optimality using
     Sinha-Zoltners LP relaxation + Lagrangian reduced-cost Branch-and-Bound (`solve_mckp_exact`).
  4. Exports a standard DiffSynth-Studio `MixedQuantizeConfig` (or `QuantizeConfig`) with
     disjoint exact `target_modules` lists, seamlessly compatible with `ModelConfig(quantize=...)`,
     `save_quantized_model()`, `FastAutoWrappedQuantizedModule`, and Disk Offload.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .comm_flow_probe import CommFlowProbe, decompose_parallel_orthogonal
from .config import MixedQuantizeConfig, QuantizeConfig


_FP_CANDIDATE_DTYPES: dict[str, torch.dtype] = {
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
    "fp16": torch.float16,
    "float16": torch.float16,
    "fp32": torch.float32,
    "float32": torch.float32,
}

_TORCH_DTYPE_TO_SAFETENSORS_TAG: dict[torch.dtype, str] = {
    torch.bool: "BOOL",
    torch.uint8: "U8",
    torch.int8: "I8",
    torch.int16: "I16",
    torch.int32: "I32",
    torch.int64: "I64",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.float32: "F32",
    torch.float64: "F64",
}
if hasattr(torch, "float8_e4m3fn"):
    _TORCH_DTYPE_TO_SAFETENSORS_TAG[torch.float8_e4m3fn] = "F8_E4M3"
if hasattr(torch, "float8_e5m2"):
    _TORCH_DTYPE_TO_SAFETENSORS_TAG[torch.float8_e5m2] = "F8_E5M2"


@dataclass(frozen=True)
class LayerOption:
    """One candidate quantization option for a single layer."""

    candidate_id: str
    cost_bytes: int
    error: float
    tensor_bytes: int = 0
    header_bytes: int = 0
    parallel_frac: float = 0.0
    scalar_gain: float = 1.0


@dataclass
class LayerProfile:
    """Profiled sensitivity and exact byte costs for one `nn.Linear` layer."""

    name: str
    shape: tuple[int, int]
    has_bias: bool
    options: list[LayerOption]


@dataclass
class AllocationResult:
    """Result of solving exact MCKP at a given byte budget."""

    budget_bytes: int
    used_bytes: int
    total_error: float
    lp_lower_bound: float
    optimality_gap: float
    is_exact: bool
    solve_time_ms: float
    nodes_explored: int
    assignments: dict[str, str]              # layer_name -> candidate_id
    counts_by_candidate: dict[str, int] = field(default_factory=dict)
    bytes_by_candidate: dict[str, int] = field(default_factory=dict)

    @property
    def used_gib(self) -> float:
        return self.used_bytes / (1024**3)

    @property
    def budget_gib(self) -> float:
        return self.budget_bytes / (1024**3)

    def to_dict(self) -> dict[str, Any]:
        return {
            "budget_bytes": self.budget_bytes,
            "budget_gib": round(self.budget_gib, 4),
            "used_bytes": self.used_bytes,
            "used_gib": round(self.used_gib, 4),
            "total_error": self.total_error,
            "lp_lower_bound": self.lp_lower_bound,
            "optimality_gap": self.optimality_gap,
            "is_exact": self.is_exact,
            "solve_time_ms": round(self.solve_time_ms, 3),
            "nodes_explored": self.nodes_explored,
            "counts_by_candidate": dict(self.counts_by_candidate),
            "bytes_by_candidate": dict(self.bytes_by_candidate),
            "assignments": dict(self.assignments),
        }


def _safetensors_entry_header_bytes(key: str, tensor: torch.Tensor, offset_end_hint: int = 10**9) -> int:
    """Exact UTF-8 JSON entry length for one tensor inside a safetensors header."""
    tag = _TORCH_DTYPE_TO_SAFETENSORS_TAG.get(tensor.dtype, str(tensor.dtype))
    entry = {key: {"dtype": tag, "shape": list(tensor.shape), "data_offsets": [offset_end_hint, offset_end_hint + tensor.numel() * tensor.element_size()]}}
    # Subtract outer `{}` and add trailing comma separator
    return len(json.dumps(entry, separators=(",", ":")).encode("utf-8")) - 1


def estimate_safetensors_layer_bytes(
    layer_name: str,
    module: nn.Module,
    quant_config: Optional[QuantizeConfig] = None,
) -> tuple[int, int, int]:
    """Return `(total_bytes, tensor_bytes, header_bytes)` for a single layer in safetensors format.

    Accounts for all packed weights, scales, markers, biases, and safetensors JSON header entries.
    """
    raw_sd = {f"{layer_name}.{k}": v.detach() for k, v in module.state_dict().items()}
    if quant_config is not None and quant_config.backend.capabilities().get("is_serializable", False):
        flat_tensors, _meta = quant_config.backend.flatten_state_dict(raw_sd)
    else:
        flat_tensors = raw_sd

    tensor_bytes = 0
    header_bytes = 0
    for key, val in flat_tensors.items():
        if not isinstance(val, torch.Tensor):
            continue
        tensor_bytes += int(val.numel() * val.element_size())
        header_bytes += _safetensors_entry_header_bytes(key, val)
    return tensor_bytes + header_bytes, tensor_bytes, header_bytes


def _prune_dominated(options: Sequence[LayerOption]) -> list[LayerOption]:
    """Remove strictly dominated options; result has strictly increasing cost and decreasing error."""
    ordered = sorted(options, key=lambda o: (o.cost_bytes, o.error))
    pruned: list[LayerOption] = []
    for opt in ordered:
        if not pruned:
            pruned.append(opt)
            continue
        prev = pruned[-1]
        if opt.cost_bytes == prev.cost_bytes:
            # Same cost: earlier one already has <= error
            continue
        if opt.error >= prev.error - 1e-15:
            # Higher cost without strictly lower error: dominated
            continue
        pruned.append(opt)
    return pruned


def _lower_convex_hull(opts: list[LayerOption]) -> list[int]:
    """Indices into `opts` forming the LP-nondominated lower convex envelope of `(cost, error)`."""
    hull: list[int] = []
    for idx, opt in enumerate(opts):
        while len(hull) >= 2:
            o1 = opts[hull[-2]]
            o2 = opts[hull[-1]]
            # Slope = error reduction per byte (positive). Hull requires strictly decreasing slope.
            # Keep o2 iff (o1.err - o2.err)/(o2.cost - o1.cost) > (o2.err - opt.err)/(opt.cost - o2.cost)
            lhs = (o1.error - o2.error) * (opt.cost_bytes - o2.cost_bytes)
            rhs = (o2.error - opt.error) * (o2.cost_bytes - o1.cost_bytes)
            if lhs <= rhs + 1e-15:
                hull.pop()
            else:
                break
        hull.append(idx)
    return hull


def solve_mckp_exact(
    layers: Sequence[LayerProfile],
    budget_bytes: int,
    *,
    max_nodes: int = 200_000,
    rel_tol: float = 0.0,
) -> AllocationResult:
    """Solve the Multi-Choice Knapsack Problem (MCKP) globally to exact integer optimality.

    Minimizes `sum_i error[i, c_i]` subject to `sum_i cost_bytes[i, c_i] <= budget_bytes`
    choosing exactly one option `c_i` per layer `i`.

    Algorithm:
      1. Exact dominance pruning per layer.
      2. Sinha-Zoltners exact LP-MCKP relaxation on each layer's lower convex envelope, yielding
         an exact continuous lower bound `LB_0` and optimal dual slope `lambda* >= 0`.
      3. If the LP solution is integral, return immediately (certified exact, 0 nodes).
      4. Otherwise build a strong greedy integer incumbent and run exact Branch-and-Bound
         ordered by ascending Lagrangian reduced cost `r_{i,c} = (e + lambda* c) - min(e + lambda* c)`,
         pruning any subtree whose `LB_0 + sum r >= best_error - 1e-12`.
    """
    t0 = time.perf_counter()
    if not layers:
        return AllocationResult(
            budget_bytes=int(budget_bytes),
            used_bytes=0,
            total_error=0.0,
            lp_lower_bound=0.0,
            optimality_gap=0.0,
            is_exact=True,
            solve_time_ms=0.0,
            nodes_explored=0,
            assignments={},
        )

    budget = int(budget_bytes)
    n_layers = len(layers)
    pruned: list[list[LayerOption]] = []
    for layer in layers:
        if not layer.options:
            raise ValueError(f"Layer `{layer.name}` has no candidate options.")
        pruned.append(_prune_dominated(layer.options))

    min_cost = sum(opts[0].cost_bytes for opts in pruned)
    if budget < min_cost:
        raise ValueError(
            f"Budget {budget} bytes ({budget / 1024**3:.4f} GiB) is below the minimum feasible "
            f"storage {min_cost} bytes ({min_cost / 1024**3:.4f} GiB)."
        )

    max_cost = sum(opts[-1].cost_bytes for opts in pruned)
    if budget >= max_cost:
        chosen = [len(opts) - 1 for opts in pruned]
        total_err = sum(pruned[i][chosen[i]].error for i in range(n_layers))
        return _pack_allocation_result(
            layers, pruned, chosen, budget, max_cost, total_err, total_err, True, (time.perf_counter() - t0) * 1000.0, 0
        )

    # Step 2: Exact LP-MCKP via sorted hull increments
    hulls = [_lower_convex_hull(opts) for opts in pruned]
    increments: list[tuple[float, int, int, int]] = []  # (slope, layer_idx, from_opt_idx, to_opt_idx)
    for i, hull in enumerate(hulls):
        opts = pruned[i]
        for h_pos in range(len(hull) - 1):
            a, b = hull[h_pos], hull[h_pos + 1]
            dc = opts[b].cost_bytes - opts[a].cost_bytes
            de = opts[a].error - opts[b].error
            slope = de / dc if dc > 0 else float("inf")
            increments.append((slope, i, a, b))
    increments.sort(key=lambda item: item[0], reverse=True)

    lp_choice = [0] * n_layers
    cur_cost = min_cost
    cur_err = sum(opts[0].error for opts in pruned)
    crit_slope = 0.0
    crit_layer = -1
    lp_lb = cur_err

    for slope, i, a, b in increments:
        dc = pruned[i][b].cost_bytes - pruned[i][a].cost_bytes
        de = pruned[i][a].error - pruned[i][b].error
        if cur_cost + dc <= budget:
            lp_choice[i] = b
            cur_cost += dc
            cur_err -= de
            lp_lb = cur_err
        else:
            rem = budget - cur_cost
            crit_slope = slope
            crit_layer = i
            lp_lb = cur_err - slope * rem
            break

    # Check if LP solution is already integral (exact breakpoint)
    if crit_layer == -1 or cur_cost == budget or (cur_err - lp_lb) <= 1e-12:
        return _pack_allocation_result(
            layers,
            pruned,
            lp_choice,
            budget,
            cur_cost,
            cur_err,
            lp_lb,
            True,
            (time.perf_counter() - t0) * 1000.0,
            0,
        )

    # Step 3: Build a strong feasible integer incumbent by greedily filling residual slack
    best_choice = list(lp_choice)
    best_cost = cur_cost
    best_err = cur_err
    slack = budget - best_cost
    if slack > 0:
        # Try any single-layer upgrades from lp_choice that fit in slack, sorted by slope
        rem_moves: list[tuple[float, int, int, int, float]] = []
        for i in range(n_layers):
            base = best_choice[i]
            opts = pruned[i]
            for nxt in range(base + 1, len(opts)):
                dc = opts[nxt].cost_bytes - opts[base].cost_bytes
                if dc <= slack:
                    de = opts[base].error - opts[nxt].error
                    rem_moves.append((de / dc, i, nxt, dc, de))
        rem_moves.sort(key=lambda x: x[0], reverse=True)
        for _slope, i, nxt, _dc, _de in rem_moves:
            cur_idx = best_choice[i]
            if nxt <= cur_idx:
                continue
            dc = pruned[i][nxt].cost_bytes - pruned[i][cur_idx].cost_bytes
            if dc <= slack:
                de = pruned[i][cur_idx].error - pruned[i][nxt].error
                best_choice[i] = nxt
                best_cost += dc
                best_err -= de
                slack -= dc

    # If incumbent already matches LP lower bound within tolerance, done!
    stop_tol = max(1e-12, float(rel_tol) * max(abs(best_err), 1e-12))
    if best_err - lp_lb <= stop_tol:
        return _pack_allocation_result(
            layers,
            pruned,
            best_choice,
            budget,
            best_cost,
            best_err,
            lp_lb,
            True,
            (time.perf_counter() - t0) * 1000.0,
            0,
        )

    # Step 4: Exact Lagrangian Reduced-Cost Branch-and-Bound
    # For each layer i, L_i(c) = e_{i,c} + crit_slope * cost_{i,c}, r_{i,c} = L_i(c) - min_c L_i(c) >= 0.
    lam = crit_slope
    layer_min_lag: list[float] = []
    reduced_costs: list[list[float]] = []
    second_rc: list[float] = []
    for i in range(n_layers):
        lags = [opt.error + lam * opt.cost_bytes for opt in pruned[i]]
        m_lag = min(lags)
        layer_min_lag.append(m_lag)
        rcs = [max(0.0, v - m_lag) for v in lags]
        reduced_costs.append(rcs)
        if len(rcs) <= 1:
            second_rc.append(float("inf"))
        else:
            sorted_rcs = sorted(rcs)
            second_rc.append(sorted_rcs[1])

    lb0 = sum(layer_min_lag) - lam * budget

    # Branch order: critical fractional layer first, then ascending second-smallest reduced cost
    # (core layers near lambda* first, high-reduced-cost layers last so they prune immediately).
    order = sorted(
        range(n_layers),
        key=lambda i: (0 if i == crit_layer else 1, second_rc[i], -len(pruned[i])),
    )

    # Pre-sort each layer's options by ascending reduced cost (preferring LP-preferred options first)
    ordered_opts: list[list[tuple[int, int, float, float]]] = []  # (orig_opt_idx, cost, err, rc)
    for i in order:
        entries = [
            (c_idx, opt.cost_bytes, opt.error, reduced_costs[i][c_idx])
            for c_idx, opt in enumerate(pruned[i])
        ]
        # Prefer smaller reduced cost, then closer to higher precision to tighten incumbent quickly
        entries.sort(key=lambda t: (t[3], -t[1]))
        ordered_opts.append(entries)

    # Suffix min cost and suffix min error along `order` for instant feasibility/error pruning
    suffix_min_cost = [0] * (n_layers + 1)
    suffix_min_err = [0.0] * (n_layers + 1)
    for pos in range(n_layers - 1, -1, -1):
        i = order[pos]
        suffix_min_cost[pos] = suffix_min_cost[pos + 1] + pruned[i][0].cost_bytes
        suffix_min_err[pos] = suffix_min_err[pos + 1] + pruned[i][-1].error

    # Fast iterative/recursive DFS with explicit node budget
    cur_assign = [0] * n_layers
    nodes = 0
    truncated = False
    eps = max(1e-12, float(rel_tol) * max(abs(best_err), 1e-12))

    def dfs(pos: int, c_sum: int, e_sum: float, rc_sum: float) -> None:
        nonlocal best_err, best_cost, best_choice, nodes, truncated, eps
        if truncated:
            return
        if pos == n_layers:
            if e_sum < best_err - 1e-12 or (abs(e_sum - best_err) <= 1e-12 and c_sum < best_cost):
                best_err = e_sum
                best_cost = c_sum
                eps = max(1e-12, float(rel_tol) * max(abs(best_err), 1e-12))
                mapped = [0] * n_layers
                for p, layer_i in enumerate(order):
                    mapped[layer_i] = cur_assign[p]
                best_choice = mapped
            return

        nodes += 1
        if nodes > max_nodes:
            truncated = True
            return

        rem_min_c = suffix_min_cost[pos + 1]
        rem_min_e = suffix_min_err[pos + 1]
        for orig_idx, opt_cost, opt_err, opt_rc in ordered_opts[pos]:
            nc = c_sum + opt_cost
            if nc + rem_min_c > budget:
                continue
            ne = e_sum + opt_err
            if ne + rem_min_e >= best_err - eps:
                continue
            nrc = rc_sum + opt_rc
            if lb0 + nrc >= best_err - eps:
                # Since ordered_opts[pos] is sorted by ascending opt_rc, all remaining options
                # for this layer have >= opt_rc and can be pruned immediately!
                break
            cur_assign[pos] = orig_idx
            dfs(pos + 1, nc, ne, nrc)
            if truncated:
                return

    dfs(0, 0, 0.0, 0.0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return _pack_allocation_result(
        layers,
        pruned,
        best_choice,
        budget,
        best_cost,
        best_err,
        max(lp_lb, lb0),
        not truncated,
        elapsed_ms,
        nodes,
    )


def _pack_allocation_result(
    layers: Sequence[LayerProfile],
    pruned: list[list[LayerOption]],
    chosen: list[int],
    budget: int,
    used_bytes: int,
    total_error: float,
    lp_lb: float,
    is_exact: bool,
    solve_time_ms: float,
    nodes_explored: int,
) -> AllocationResult:
    assignments: dict[str, str] = {}
    counts: dict[str, int] = {}
    bytes_by_cand: dict[str, int] = {}
    for i, layer in enumerate(layers):
        opt = pruned[i][chosen[i]]
        assignments[layer.name] = opt.candidate_id
        counts[opt.candidate_id] = counts.get(opt.candidate_id, 0) + 1
        bytes_by_cand[opt.candidate_id] = bytes_by_cand.get(opt.candidate_id, 0) + opt.cost_bytes
    gap = max(0.0, total_error - lp_lb)
    return AllocationResult(
        budget_bytes=budget,
        used_bytes=used_bytes,
        total_error=total_error,
        lp_lower_bound=lp_lb,
        optimality_gap=0.0 if is_exact else gap,
        is_exact=is_exact,
        solve_time_ms=solve_time_ms,
        nodes_explored=nodes_explored,
        assignments=assignments,
        counts_by_candidate=counts,
        bytes_by_candidate=bytes_by_cand,
    )


@dataclass
class CandidateSpec:
    """Normalized candidate entry accepted by `ParetoQuantPlanner`."""

    candidate_id: str
    quant_config: Optional[QuantizeConfig] = None   # None => keep unquantized FP Linear
    fp_dtype: Optional[torch.dtype] = None

    @property
    def is_fp(self) -> bool:
        return self.quant_config is None


def _normalize_candidates(
    candidates: Sequence[Union[str, QuantizeConfig, tuple[str, QuantizeConfig]]],
) -> list[CandidateSpec]:
    specs: list[CandidateSpec] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(candidates):
        if isinstance(item, str):
            low = item.lower()
            if low in _FP_CANDIDATE_DTYPES:
                cid = low
                spec = CandidateSpec(candidate_id=cid, quant_config=None, fp_dtype=_FP_CANDIDATE_DTYPES[low])
            else:
                qcfg = QuantizeConfig(method=item)
                cid = item
                spec = CandidateSpec(candidate_id=cid, quant_config=qcfg)
        elif isinstance(item, QuantizeConfig):
            suffix = ""
            if item.backend_config_kwargs:
                kv = ",".join(f"{k}={v}" for k, v in sorted(item.backend_config_kwargs.items()))
                suffix = f"({kv})"
            cid = f"{item.method}{suffix}"
            if cid in seen_ids:
                cid = f"{cid}#{idx}"
            spec = CandidateSpec(candidate_id=cid, quant_config=item)
        elif isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str) and isinstance(item[1], QuantizeConfig):
            cid, qcfg = item
            spec = CandidateSpec(candidate_id=cid, quant_config=qcfg)
        else:
            raise TypeError(
                f"Unsupported candidate entry at index {idx}: {item!r}. Expected a string ('bf16' or method name), "
                "`QuantizeConfig`, or `(candidate_id, QuantizeConfig)`."
            )
        if spec.candidate_id in seen_ids:
            raise ValueError(f"Duplicate candidate_id `{spec.candidate_id}` in `ParetoQuantPlanner`.")
        seen_ids.add(spec.candidate_id)
        specs.append(spec)
    return specs


class ParetoQuantPlanner:
    """Activation-aware sensitivity profiler and exact MCKP Pareto allocator for `diffsynth.core.quant`.

    Example:
        planner = ParetoQuantPlanner(
            candidates=[
                "bf16",
                QuantizeConfig(method="convrot_int8_w8a8"),
                QuantizeConfig(method="convrot_int4_w4a16"),
            ]
        )
        planner.calibrate_activations(model, lambda: model(sample_x))
        planner.profile(model, compute_device="xpu")
        mixed_cfg, result = planner.allocate(budget_ratio=0.55)
        mixed_cfg.quantize_model(model, compute_device="xpu")
    """

    def __init__(
        self,
        candidates: Sequence[Union[str, QuantizeConfig, tuple[str, QuantizeConfig]]],
        *,
        target_modules: Optional[list[str]] = None,
        exclude_modules: Optional[list[str]] = None,
    ):
        self.candidates: list[CandidateSpec] = _normalize_candidates(candidates)
        self.candidate_map: dict[str, CandidateSpec] = {c.candidate_id: c for c in self.candidates}
        self.target_modules = target_modules
        self.exclude_modules = exclude_modules
        self._calib_samples: dict[str, list[torch.Tensor]] = {}
        self._calib_seen: dict[str, int] = {}
        self.layer_profiles: list[LayerProfile] = []
        self.fixed_non_linear_bytes: int = 0

    def _is_targeted_linear(self, full_name: str, module: nn.Module) -> bool:
        if full_name == "" or not isinstance(module, nn.Linear):
            return False
        if self.target_modules is not None and not QuantizeConfig._name_matches(full_name, self.target_modules):
            return False
        if QuantizeConfig._name_matches(full_name, self.exclude_modules):
            return False
        return True

    def calibrate_activations(
        self,
        model: nn.Module,
        forward_fn: Callable[[], Any],
        *,
        max_tokens_per_layer: int = 128,
        storage_dtype: torch.dtype = torch.bfloat16,
    ) -> dict[str, int]:
        """Collect representative activation input tokens per `nn.Linear` via lightweight forward hooks."""
        self._calib_samples.clear()
        self._calib_seen.clear()
        handles = []
        per_call_cap = max(8, max_tokens_per_layer)

        def make_hook(layer_name: str):
            def pre_hook(_module, inputs):
                if not inputs:
                    return
                x = inputs[0]
                if not isinstance(x, torch.Tensor) or x.numel() == 0:
                    return
                x_2d = x.detach().reshape(-1, x.shape[-1])
                n_tok = x_2d.shape[0]
                self._calib_seen[layer_name] = self._calib_seen.get(layer_name, 0) + n_tok
                if n_tok > per_call_cap:
                    stride = max(1, n_tok // per_call_cap)
                    x_sub = x_2d[::stride][:per_call_cap]
                else:
                    x_sub = x_2d
                self._calib_samples.setdefault(layer_name, []).append(x_sub.to(device="cpu", dtype=storage_dtype))
            return pre_hook

        for name, mod in model.named_modules():
            if self._is_targeted_linear(name, mod):
                handles.append(mod.register_forward_pre_hook(make_hook(name)))

        try:
            with torch.no_grad():
                forward_fn()
        finally:
            for h in handles:
                h.remove()

        # Consolidate each layer to at most `max_tokens_per_layer` rows
        summary: dict[str, int] = {}
        for name, chunks in list(self._calib_samples.items()):
            cat = torch.cat(chunks, dim=0)
            if cat.shape[0] > max_tokens_per_layer:
                idx = torch.linspace(0, cat.shape[0] - 1, steps=max_tokens_per_layer).long()
                cat = cat.index_select(0, idx)
            self._calib_samples[name] = [cat.contiguous()]
            summary[name] = int(cat.shape[0])
        return summary

    def _get_calib_tensor(self, layer_name: str) -> Optional[torch.Tensor]:
        chunks = self._calib_samples.get(layer_name)
        if not chunks:
            return None
        return chunks[0]

    @torch.no_grad()
    def profile(
        self,
        model: nn.Module,
        *,
        compute_device: Optional[Union[str, torch.device]] = None,
        mode: str = "auto",
        error_metric: str = "rel_l2_sq",
        flow_probe: Optional[CommFlowProbe] = None,
        structural_prior: bool = True,
        sensitive_name_substrings: tuple[str, ...] = (
            "adaln", "mod", "embed", "final", "norm_out", "proj_out", "time_",
        ),
        sensitive_weight: float = 4.0,
        verbose: bool = True,
    ) -> list[LayerProfile]:
        """Profile every targeted `nn.Linear` across all candidates, computing exact bytes & sensitivity.

        Args:
            model: FP `nn.Module` to analyze.
            compute_device: Device for single-layer quantization & output error evaluation.
            mode: `"auto"` (use activation samples when available, else weight error),
                `"activation"`, or `"weight"`.
            error_metric: `"rel_l2_sq"` (scale-invariant relative L2 squared), `"mse"`,
                `"sum_sq"` (energy-weighted squared Frobenius error), `"centered_energy"`
                (per-token DC-centered absolute output error energy), or `"centered_orth"`
                (per-token DC-centered orthogonal residual energy after parallel gain projection).
            flow_probe: Optional collected `CommFlowProbe` supplying data-driven architectural
                communication-flow weights (`attn_out` sink, deep-half `attn_kv`, `mod_io`).
        """
        if mode not in ("auto", "activation", "weight"):
            raise ValueError(f"Unsupported profile mode `{mode}`; expected 'auto', 'activation', or 'weight'.")
        if error_metric not in ("rel_l2_sq", "centered_rel_l2_sq", "mse", "sum_sq", "centered_energy", "centered_orth"):
            raise ValueError(
                f"Unsupported error_metric `{error_metric}`; expected 'rel_l2_sq', 'centered_rel_l2_sq', "
                "'mse', 'sum_sq', 'centered_energy', or 'centered_orth'."
            )

        target_layers = [
            (name, mod) for name, mod in model.named_modules() if self._is_targeted_linear(name, mod)
        ]
        target_name_set = {name for name, _ in target_layers}

        # Account for non-linear / excluded parameter + buffer bytes so total-model budget ratios are accurate
        non_linear_bytes = 0
        for key, tensor in model.state_dict().items():
            owner = key.rsplit(".", 1)[0] if "." in key else ""
            if owner not in target_name_set and isinstance(tensor, torch.Tensor):
                non_linear_bytes += int(tensor.numel() * tensor.element_size()) + _safetensors_entry_header_bytes(key, tensor)
        self.fixed_non_linear_bytes = non_linear_bytes

        profiles: list[LayerProfile] = []
        for name, mod in target_layers:
            dev = torch.device(compute_device) if compute_device is not None else mod.weight.device
            w_dtype = mod.weight.dtype
            # Single-layer clean clone on compute_device
            plain = nn.Linear(
                mod.in_features, mod.out_features, bias=mod.bias is not None, dtype=w_dtype, device=dev
            )
            plain.weight.data.copy_(mod.weight.detach().to(device=dev, dtype=w_dtype))
            if mod.bias is not None:
                plain.bias.data.copy_(mod.bias.detach().to(device=dev, dtype=w_dtype))
            plain.requires_grad_(False)

            x_calib = self._get_calib_tensor(name) if mode in ("auto", "activation") else None
            use_act = x_calib is not None
            if mode == "activation" and not use_act:
                raise RuntimeError(
                    f"Mode 'activation' requested, but no calibration samples were recorded for `{name}`. "
                    "Call `calibrate_activations(...)` first."
                )

            if use_act:
                x_dev = x_calib.to(device=dev, dtype=w_dtype)
                y_ref = F.linear(x_dev, plain.weight, plain.bias).to(torch.float32)
                ref_norm_sq = float(torch.sum(y_ref * y_ref).item())
            else:
                x_dev = None
                y_ref = None
                w_ref = plain.weight.detach().to(torch.float32)
                ref_norm_sq = float(torch.sum(w_ref * w_ref).item())

            lower_name = name.lower()
            if flow_probe is not None and name in flow_probe.layer_stats:
                layer_mult = flow_probe.weight_for(name, default=1.0)
            else:
                layer_mult = (
                    float(sensitive_weight)
                    if (structural_prior and any(tok in lower_name for tok in sensitive_name_substrings))
                    else 1.0
                )
            layer_opts: list[LayerOption] = []
            for spec in self.candidates:
                if spec.is_fp:
                    target_dt = spec.fp_dtype or w_dtype
                    fp_copy = plain if target_dt == w_dtype else plain.to(dtype=target_dt)
                    tot_b, ten_b, hdr_b = estimate_safetensors_layer_bytes(name, fp_copy, None)
                    p_frac = 0.0
                    s_gain = 1.0
                    if target_dt == w_dtype:
                        err = 0.0
                    elif use_act:
                        y_cand = F.linear(x_dev.to(target_dt), fp_copy.weight, fp_copy.bias).to(torch.float32)
                        err, p_frac, s_gain = _compute_option_error(y_cand, y_ref, ref_norm_sq, error_metric)
                        err *= layer_mult
                    else:
                        err, p_frac, s_gain = _compute_option_error(
                            fp_copy.weight.to(torch.float32), w_ref, ref_norm_sq, error_metric
                        )
                        err *= layer_mult
                    layer_opts.append(LayerOption(spec.candidate_id, tot_b, err, ten_b, hdr_b, p_frac, s_gain))
                    continue

                qcfg = spec.quant_config
                q_mod = qcfg.backend.create_quantized_linear(plain, compute_device=dev, model_device=dev)
                tot_b, ten_b, hdr_b = estimate_safetensors_layer_bytes(name, q_mod, qcfg)
                if use_act:
                    y_cand = q_mod(x_dev).to(torch.float32)
                    err, p_frac, s_gain = _compute_option_error(y_cand, y_ref, ref_norm_sq, error_metric)
                    err *= layer_mult
                else:
                    restored = qcfg.backend.dequantize_to_linear(
                        q_mod, compute_dtype=torch.float32, compute_device=dev, model_device=dev
                    )
                    err, p_frac, s_gain = _compute_option_error(
                        restored.weight.detach(), w_ref, ref_norm_sq, error_metric
                    )
                    err *= layer_mult
                    del restored
                layer_opts.append(LayerOption(spec.candidate_id, tot_b, err, ten_b, hdr_b, p_frac, s_gain))
                del q_mod

            profiles.append(
                LayerProfile(
                    name=name,
                    shape=(mod.out_features, mod.in_features),
                    has_bias=mod.bias is not None,
                    options=layer_opts,
                )
            )
            del plain, x_dev, y_ref

        self.layer_profiles = profiles
        if verbose:
            min_b = sum(min(o.cost_bytes for o in lp.options) for lp in profiles)
            max_b = sum(max(o.cost_bytes for o in lp.options) for lp in profiles)
            print(
                f"ParetoQuantPlanner profiled {len(profiles)} nn.Linear layers across "
                f"{len(self.candidates)} candidates (mode={mode}, metric={error_metric}). "
                f"Linear storage range: {min_b / 1024**2:.2f} MiB .. {max_b / 1024**2:.2f} MiB."
            )
        return profiles

    def storage_bounds(self, include_non_linear: bool = False) -> tuple[int, int]:
        """Return `(min_bytes, max_bytes)` achievable across profiled layers."""
        if not self.layer_profiles:
            raise RuntimeError("No profiled layers found. Call `profile(model)` first.")
        extra = self.fixed_non_linear_bytes if include_non_linear else 0
        min_b = extra + sum(min(o.cost_bytes for o in lp.options) for lp in self.layer_profiles)
        max_b = extra + sum(max(o.cost_bytes for o in lp.options) for lp in self.layer_profiles)
        return min_b, max_b

    def allocate(
        self,
        *,
        budget_bytes: Optional[int] = None,
        budget_gib: Optional[float] = None,
        budget_ratio: Optional[float] = None,
        include_non_linear: bool = False,
        mode: str = "dynamic",
        max_nodes: int = 200_000,
        rel_tol: float = 1e-4,
    ) -> tuple[Optional[Union[QuantizeConfig, MixedQuantizeConfig]], AllocationResult]:
        """Solve exact MCKP at the target budget and emit a standard DiffSynth-Studio quant config.

        Exactly one of `budget_bytes`, `budget_gib`, or `budget_ratio` (fraction of max FP
        linear storage, e.g. `0.5` for 50% of BF16) must be provided.
        """
        if not self.layer_profiles:
            raise RuntimeError("No profiled layers found. Call `profile(model)` first.")
        specified = sum(x is not None for x in (budget_bytes, budget_gib, budget_ratio))
        if specified != 1:
            raise ValueError("Provide exactly one of `budget_bytes`, `budget_gib`, or `budget_ratio`.")

        min_lin, max_lin = self.storage_bounds(include_non_linear=False)
        if budget_gib is not None:
            raw_budget = int(budget_gib * (1024**3))
        elif budget_ratio is not None:
            if not (0.0 < budget_ratio <= 1.0):
                raise ValueError(f"`budget_ratio` must be in (0, 1], got {budget_ratio}.")
            ref_total = max_lin + (self.fixed_non_linear_bytes if include_non_linear else 0)
            raw_budget = int(ref_total * budget_ratio)
        else:
            raw_budget = int(budget_bytes)

        linear_budget = raw_budget - (self.fixed_non_linear_bytes if include_non_linear else 0)
        result = solve_mckp_exact(self.layer_profiles, linear_budget, max_nodes=max_nodes, rel_tol=rel_tol)
        quant_config = self.build_quantize_config(result, mode=mode)
        return quant_config, result

    def build_quantize_config(
        self,
        result: AllocationResult,
        *,
        mode: str = "dynamic",
    ) -> Optional[Union[QuantizeConfig, MixedQuantizeConfig]]:
        """Convert an `AllocationResult` into a standard `QuantizeConfig` or `MixedQuantizeConfig`.

        Layers assigned to an FP candidate (`bf16` / `fp16` / `fp32`) are omitted from all
        `target_modules` so they remain native unquantized `nn.Linear` modules.
        """
        grouped: dict[str, list[str]] = {}
        for layer_name, cid in result.assignments.items():
            spec = self.candidate_map[cid]
            if spec.is_fp:
                continue
            grouped.setdefault(cid, []).append(layer_name)

        child_configs: list[QuantizeConfig] = []
        for spec in self.candidates:
            names = grouped.get(spec.candidate_id)
            if not names:
                continue
            base = spec.quant_config
            child_configs.append(
                QuantizeConfig(
                    method=base.method,
                    mode=mode,
                    target_modules=sorted(names),
                    backend_config_kwargs=dict(base.backend_config_kwargs),
                )
            )

        if not child_configs:
            return None
        if len(child_configs) == 1:
            return child_configs[0]
        return MixedQuantizeConfig(configs=child_configs)

    def sweep_pareto_frontier(
        self,
        *,
        num_points: int = 10,
        budgets_bytes: Optional[Sequence[int]] = None,
        max_nodes: int = 200_000,
    ) -> list[AllocationResult]:
        """Sweep the exact storage-vs-error Pareto frontier across multiple byte budgets."""
        if not self.layer_profiles:
            raise RuntimeError("No profiled layers found. Call `profile(model)` first.")
        if budgets_bytes is None:
            min_b, max_b = self.storage_bounds(include_non_linear=False)
            if num_points < 2 or min_b == max_b:
                grid = [min_b] if min_b == max_b else [min_b, max_b]
            else:
                step = (max_b - min_b) / (num_points - 1)
                grid = [int(round(min_b + k * step)) for k in range(num_points - 1)] + [max_b]
        else:
            grid = sorted(int(b) for b in budgets_bytes)

        results: list[AllocationResult] = []
        for b in grid:
            results.append(solve_mckp_exact(self.layer_profiles, b, max_nodes=max_nodes))
        return results

    def save_profile(self, path: str) -> None:
        """Persist profiled layer sensitivities & exact bytes as JSON for instant offline re-solving."""
        payload = {
            "fixed_non_linear_bytes": self.fixed_non_linear_bytes,
            "candidates": [
                {
                    "candidate_id": c.candidate_id,
                    "is_fp": c.is_fp,
                    "method": None if c.is_fp else c.quant_config.method,
                    "backend_config_kwargs": {} if c.is_fp else dict(c.quant_config.backend_config_kwargs),
                }
                for c in self.candidates
            ],
            "layers": [
                {
                    "name": lp.name,
                    "shape": list(lp.shape),
                    "has_bias": lp.has_bias,
                    "options": [asdict(o) for o in lp.options],
                }
                for lp in self.layer_profiles
            ],
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

    @classmethod
    def from_profile_json(cls, path: str) -> "ParetoQuantPlanner":
        """Reload a saved JSON profile to re-solve MCKP budgets without re-loading the model."""
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        cands = []
        for c in payload["candidates"]:
            if c["is_fp"]:
                cands.append(c["candidate_id"])
            else:
                cands.append(
                    (
                        c["candidate_id"],
                        QuantizeConfig(method=c["method"], backend_config_kwargs=c.get("backend_config_kwargs", {})),
                    )
                )
        planner = cls(cands)
        planner.fixed_non_linear_bytes = int(payload.get("fixed_non_linear_bytes", 0))
        planner.layer_profiles = [
            LayerProfile(
                name=lp["name"],
                shape=tuple(lp["shape"]),
                has_bias=bool(lp["has_bias"]),
                options=[LayerOption(**o) for o in lp["options"]],
            )
            for lp in payload["layers"]
        ]
        return planner


def _compute_error(diff: torch.Tensor, ref_norm_sq: float, error_metric: str) -> float:
    err_sq = float(torch.sum(diff * diff).item())
    if error_metric == "rel_l2_sq":
        return err_sq / max(ref_norm_sq, 1e-12)
    if error_metric == "mse":
        return err_sq / max(diff.numel(), 1)
    return err_sq


def _compute_option_error(
    cand: torch.Tensor,
    ref: torch.Tensor,
    ref_norm_sq: float,
    error_metric: str,
) -> tuple[float, float, float]:
    """Return `(error, parallel_frac, scalar_gain)` for one `(layer, candidate)` pair."""
    if error_metric in ("centered_energy", "centered_orth", "centered_rel_l2_sq"):
        decomp = decompose_parallel_orthogonal(cand, ref, centered=True)
        n_tok = max(decomp.num_tokens, 1)
        if error_metric == "centered_rel_l2_sq":
            return decomp.total_err_sq / max(decomp.ref_energy_sq, 1e-12), decomp.parallel_frac, decomp.scalar_gain
        raw_err = decomp.orthogonal_err_sq if error_metric == "centered_orth" else decomp.total_err_sq
        return raw_err / n_tok, decomp.parallel_frac, decomp.scalar_gain
    err = _compute_error(cand - ref, ref_norm_sq, error_metric)
    return err, 0.0, 1.0
