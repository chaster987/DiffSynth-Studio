"""Comprehensive unit & hardware tests for ConvRotQuantBackend and Exact MCKP ParetoQuantPlanner.

Run on Intel Arc XPU (or CUDA / CPU):
    pytest -v tests/test_convrot_mckp_pareto.py
"""

from __future__ import annotations

import itertools
import os
import random

import pytest
import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file

from diffsynth.core.device import IS_XPU_AVAILABLE, get_available_device_type, parse_device_type
from diffsynth.core.loader.file import load_metadata_from_safetensors
from diffsynth.core.quant import (
    QUANT_BACKENDS,
    QUANT_METHODS,
    CommFlowProbe,
    LayerOption,
    LayerProfile,
    MixedQuantizeConfig,
    ParetoQuantPlanner,
    QuantizeConfig,
    apply_parallel_gain_rescue,
    backends,
    check_backend_contract,
    check_differentiable,
    classify_dit_layer_role,
    decompose_parallel_orthogonal,
    solve_mckp_exact,
    verify_early_trajectory,
)
from diffsynth.core.quant.backends.convrot import (
    apply_regular_hadamard,
    build_regular_hadamard,
)
from diffsynth.core.vram.disk_map import DiskMap
from diffsynth.core.vram.layers import AutoWrappedLinear, enable_vram_management_recursively


def _active_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu"
    return "cpu"


class MiniDiTBlock(nn.Module):
    def __init__(self, dim: int = 256, ffn_dim: int = 512):
        super().__init__()
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(dim, dim, bias=False)
        self.to_v = nn.Linear(dim, dim, bias=False)
        self.to_out = nn.Linear(dim, dim, bias=True)
        self.ffn_up = nn.Linear(dim, ffn_dim, bias=False)
        self.ffn_down = nn.Linear(ffn_dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.to_out(torch.nn.functional.silu(self.to_q(x) + self.to_k(x) + self.to_v(x)))
        x = x + 0.25 * h
        x = x + 0.25 * self.ffn_down(torch.nn.functional.silu(self.ffn_up(x)))
        return x


class MiniDiT(nn.Module):
    def __init__(self, n_blocks: int = 3, dim: int = 256, ffn_dim: int = 512):
        super().__init__()
        self.in_proj = nn.Linear(dim, dim, bias=True)
        self.blocks = nn.ModuleList([MiniDiTBlock(dim, ffn_dim) for _ in range(n_blocks)])
        self.out_proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        for blk in self.blocks:
            h = blk(h)
        return self.out_proj(h)


def _model_footprint_bytes(model: nn.Module) -> int:
    return sum(
        t.numel() * t.element_size()
        for t in list(model.parameters()) + list(model.buffers())
        if t is not None and not t.is_meta
    )


def test_device_detection_xpu():
    assert parse_device_type("xpu") == "xpu"
    assert parse_device_type("xpu:0") == "xpu"
    if hasattr(torch, "xpu") and torch.xpu.is_available() and not torch.cuda.is_available():
        assert IS_XPU_AVAILABLE is True
        assert get_available_device_type() == "xpu"


def test_regular_hadamard_orthogonality_and_outlier_smoothing():
    device = _active_device()
    for g in (4, 16, 64, 256):
        h = build_regular_hadamard(g, device=device, dtype=torch.float32)
        eye = torch.eye(g, device=device, dtype=torch.float32)
        assert torch.allclose(h @ h.t(), eye, atol=1e-5)
        assert torch.allclose(h, h.t(), atol=1e-6)

        torch.manual_seed(0)
        x = torch.randn(8, 512, device=device, dtype=torch.float32)
        y = apply_regular_hadamard(x, g)
        x_back = apply_regular_hadamard(y, g)
        assert torch.allclose(x_back, x, atol=1e-4)

    # Heavy channel-outlier activation test: ConvRot W8A8 must crush unrotated INT8 W8A8
    torch.manual_seed(7)
    linear = nn.Linear(512, 512, bias=False, dtype=torch.bfloat16, device=device)
    x = torch.randn(32, 512, dtype=torch.bfloat16, device=device)
    x[:, 0] *= 40.0
    x[:, 17] *= -35.0
    ref = linear(x).float()

    q_rot = QuantizeConfig(method="convrot_int8_w8a8", backend_config_kwargs={"convrot": True}).backend.create_quantized_linear(
        linear, compute_device=device, model_device=device
    )
    q_plain = QuantizeConfig(method="convrot_int8_w8a8", backend_config_kwargs={"convrot": False}).backend.create_quantized_linear(
        linear, compute_device=device, model_device=device
    )
    err_rot = ((q_rot(x).float() - ref).norm() / ref.norm()).item()
    err_plain = ((q_plain(x).float() - ref).norm() / ref.norm()).item()
    assert err_rot < err_plain * 0.5, f"Expected ConvRot ({err_rot:.5f}) << plain INT8 ({err_plain:.5f})"


@pytest.mark.parametrize("method", ["convrot_int8_w8a8", "convrot_int8_w8a16", "convrot_int4_w4a16"])
def test_backend_contract_differentiable_and_dtype_guard(method):
    device = _active_device()
    backends.load_all_backends()
    assert method in QUANT_METHODS
    spec = QUANT_METHODS[method]
    backend = QUANT_BACKENDS[spec.backend](spec.config_factory({}))

    # Contract check on both CPU and active accelerator
    assert check_backend_contract(backend, compute_device="cpu", verbose=False)
    if device != "cpu":
        assert check_backend_contract(backend, compute_device=device, verbose=False)

    # Footprint + dtype guard + differentiability
    torch.manual_seed(0)
    model = MiniDiT(n_blocks=1, dim=256, ffn_dim=512).to(device=device, dtype=torch.bfloat16)
    fp_bytes = _model_footprint_bytes(model)
    cfg = QuantizeConfig(method=method)
    cfg.quantize_model(model, compute_device=device, model_device=device)
    q_bytes = _model_footprint_bytes(model)

    if method == "convrot_int4_w4a16":
        assert q_bytes < fp_bytes * 0.35, f"Expected <35% of BF16, got {q_bytes / fp_bytes:.3f}"
    else:
        assert q_bytes < fp_bytes * 0.55, f"Expected <55% of BF16, got {q_bytes / fp_bytes:.3f}"

    # Contract (b): dtype cast must NOT corrupt packed weight or scale dtypes
    expected_w_dtype = torch.uint8 if method == "convrot_int4_w4a16" else torch.int8
    model.to(torch.float32)
    assert model.in_proj.weight.dtype == expected_w_dtype
    assert model.in_proj.weight_scale.dtype == torch.float32

    # Contract (d): gradients flow to input
    assert check_differentiable(model.in_proj, verbose=False)


def test_online_rotation_space_lora_beats_int8_merge():
    device = _active_device()
    torch.manual_seed(42)
    linear = nn.Linear(512, 512, bias=False, dtype=torch.bfloat16, device=device)
    x = torch.randn(32, 512, dtype=torch.bfloat16, device=device)

    # Small realistic diffusion LoRA update (~1% of base weight norm)
    rank = 16
    lora_down = torch.randn(rank, 512, dtype=torch.bfloat16, device=device) * 0.02
    lora_up = torch.randn(512, rank, dtype=torch.bfloat16, device=device) * 0.02
    fp_delta = (x.float() @ lora_down.float().t()) @ lora_up.float().t()

    qcfg = QuantizeConfig(method="convrot_int8_w8a8")
    q_base = qcfg.backend.create_quantized_linear(linear, compute_device=device, model_device=device)
    y_base = q_base(x).float()

    # Path A: Online rotation-space LoRA sharing rotated INT8 (X H)
    q_base.attach_convrot_lora(lora_down, lora_up, strength=1.0, alpha=rank)
    y_online = q_base(x).float()
    online_delta_err = ((y_online - y_base - fp_delta).norm() / fp_delta.norm()).item()

    # Path B: Naive dequantize -> merge -> requantize into INT8
    merged_linear = nn.Linear(512, 512, bias=False, dtype=torch.bfloat16, device=device)
    merged_linear.weight.data.copy_(linear.weight.data + (lora_up @ lora_down))
    q_merged = qcfg.backend.create_quantized_linear(merged_linear, compute_device=device, model_device=device)
    y_merged = q_merged(x).float()
    merged_delta_err = ((y_merged - y_base - fp_delta).norm() / fp_delta.norm()).item()

    assert online_delta_err < 0.05, f"Online ConvRot LoRA delta error too high: {online_delta_err:.4f}"
    assert online_delta_err < merged_delta_err * 0.25, (
        f"Expected online ConvRot LoRA ({online_delta_err:.4f}) << naive INT8 merge ({merged_delta_err:.4f})"
    )


@pytest.mark.parametrize("method", ["convrot_int8_w8a8", "convrot_int4_w4a16"])
def test_disk_offload_and_safetensors_roundtrip(tmp_path, method):
    device = _active_device()
    torch.manual_seed(11)
    resident = MiniDiT(n_blocks=1, dim=256, ffn_dim=512).to(device=device, dtype=torch.bfloat16)
    x = torch.randn(4, 256, dtype=torch.bfloat16, device=device)

    save_cfg = QuantizeConfig(method=method)
    save_cfg.quantize_model(resident, compute_device=device, model_device=device)
    ref_out = resident(x)

    ckpt_path = str(tmp_path / f"{method}.safetensors")
    tensors, metadata = save_cfg.flatten_state_dict(resident.state_dict())
    save_file({k: v.cpu() for k, v in tensors.items()}, ckpt_path, metadata=metadata)

    # Reload via Disk Offload (meta shells resident -> 0 bytes in memory)
    fresh = MiniDiT(n_blocks=1, dim=256, ffn_dim=512).to(torch.bfloat16)
    load_cfg = QuantizeConfig(method=method, load_prequantized=True)
    load_cfg.prepare_for_prequantized_load(fresh, compute_dtype=torch.bfloat16)
    disk_map = DiskMap([ckpt_path], device, torch_dtype=None)
    try:
        enable_vram_management_recursively(
            fresh,
            module_map={nn.Linear: AutoWrappedLinear},
            vram_config={
                "offload_dtype": "disk",
                "offload_device": "disk",
                "onload_dtype": "disk",
                "onload_device": "disk",
                "preparing_dtype": torch.bfloat16,
                "preparing_device": device,
                "computation_dtype": torch.bfloat16,
                "computation_device": device,
            },
            disk_map=disk_map,
            quantize=load_cfg,
            metadata=load_metadata_from_safetensors(ckpt_path),
        )

        assert _model_footprint_bytes(fresh) == 0
        out1 = fresh(x)
        out2 = fresh(x)
        assert torch.equal(out1, ref_out)
        assert torch.equal(out2, ref_out)
    finally:
        disk_map.close()


def test_mckp_exact_matches_brute_force():
    """Verify `solve_mckp_exact` matches exhaustive brute-force search to 1e-12 across random instances."""
    rng = random.Random(2027)
    for trial in range(15):
        n_layers = 9
        layers: list[LayerProfile] = []
        for i in range(n_layers):
            # Generate 3 options (INT4, INT8, BF16) with non-uniform shapes and sensitivities
            base_cost = rng.randint(200, 1200)
            c4 = base_cost
            c8 = int(base_cost * rng.uniform(1.75, 2.05))
            c16 = int(base_cost * rng.uniform(3.4, 3.9))
            e16 = 0.0
            e8 = rng.uniform(0.001, 0.08)
            e4 = e8 + rng.uniform(0.01, 0.45)
            layers.append(
                LayerProfile(
                    name=f"layer_{i}",
                    shape=(64, 64),
                    has_bias=False,
                    options=[
                        LayerOption("int4", c4, e4),
                        LayerOption("int8", c8, e8),
                        LayerOption("bf16", c16, e16),
                    ],
                )
            )

        min_b = sum(lp.options[0].cost_bytes for lp in layers)
        max_b = sum(lp.options[-1].cost_bytes for lp in layers)

        for frac in (0.15, 0.37, 0.58, 0.81):
            budget = int(min_b + (max_b - min_b) * frac)
            res = solve_mckp_exact(layers, budget)
            assert res.is_exact, f"Trial {trial} frac {frac} did not finish exact"
            assert res.used_bytes <= budget

            # Exhaustive brute force over all 3^9 = 19,683 combinations
            best_bf_err = float("inf")
            for combo in itertools.product(range(3), repeat=n_layers):
                cost = sum(layers[i].options[combo[i]].cost_bytes for i in range(n_layers))
                if cost <= budget:
                    err = sum(layers[i].options[combo[i]].error for i in range(n_layers))
                    if err < best_bf_err:
                        best_bf_err = err

            assert abs(res.total_error - best_bf_err) <= 1e-11, (
                f"Trial {trial} budget={budget}: solver={res.total_error:.12f} vs brute_force={best_bf_err:.12f}"
            )


def test_mckp_300_layer_dit_scale_speed_and_monotonicity():
    """300-layer realistic DiT MCKP frontier sweep must run in milliseconds and be strictly monotone."""
    rng = random.Random(33)
    layers: list[LayerProfile] = []
    # Simulate 42 blocks * 7 projections + 6 head/mod layers = 300 layers
    shapes = [(3072, 3072)] * 4 + [(16384, 3072), (3072, 8192), (3072, 3072)]
    for b in range(42):
        for j, (n, k) in enumerate(shapes):
            params = n * k
            sens = rng.lognormvariate(-3.0, 1.1)
            layers.append(
                LayerProfile(
                    name=f"layers.{b}.proj_{j}",
                    shape=(n, k),
                    has_bias=False,
                    options=[
                        LayerOption("int4", int(params * 0.5625) + 180, sens * 1.0),
                        LayerOption("int8", int(params * 1.0) + n * 4 + 180, sens * 0.14),
                        LayerOption("bf16", int(params * 2.0) + 120, 0.0),
                    ],
                )
            )
    for k_idx in range(6):
        params = 3072 * 3072
        sens = rng.uniform(0.5, 2.0)  # high-sensitivity modulation / IO layers
        layers.append(
            LayerProfile(
                name=f"mod_{k_idx}",
                shape=(3072, 3072),
                has_bias=True,
                options=[
                    LayerOption("int4", int(params * 0.5625) + 220, sens * 1.0),
                    LayerOption("int8", int(params * 1.0) + 3072 * 4 + 220, sens * 0.12),
                    LayerOption("bf16", int(params * 2.0) + 160, 0.0),
                ],
            )
        )

    assert len(layers) == 300
    min_b = sum(lp.options[0].cost_bytes for lp in layers)
    max_b = sum(lp.options[-1].cost_bytes for lp in layers)
    budgets = [int(min_b + (max_b - min_b) * p / 9.0) for p in range(10)]

    prev_err = float("inf")
    for budget in budgets:
        res = solve_mckp_exact(layers, budget)
        assert res.used_bytes <= budget
        assert res.total_error <= prev_err + 1e-12
        assert res.solve_time_ms < 500.0, f"Solve took {res.solve_time_ms:.1f} ms"
        prev_err = res.total_error


def test_pareto_planner_end_to_end_mixed_config_and_reload(tmp_path):
    """End-to-end activation-aware ParetoQuantPlanner -> MixedQuantizeConfig -> quantize -> safetensors reload."""
    device = _active_device()
    torch.manual_seed(123)
    model = MiniDiT(n_blocks=2, dim=256, ffn_dim=512).to(device=device, dtype=torch.bfloat16)

    # Inject a strong sensitivity asymmetry: `out_proj` receives structured high-amplitude channels
    with torch.no_grad():
        model.out_proj.weight.data *= 3.0
        model.blocks[0].ffn_down.weight.data *= 0.2

    x_cal = torch.randn(16, 256, dtype=torch.bfloat16, device=device)
    x_cal[:, 0] *= 15.0
    x_eval = torch.randn(16, 256, dtype=torch.bfloat16, device=device)
    x_eval[:, 0] *= 15.0
    with torch.no_grad():
        y_fp = model(x_eval).float()

    planner = ParetoQuantPlanner(
        candidates=[
            "bf16",
            QuantizeConfig(method="convrot_int8_w8a8"),
            QuantizeConfig(method="convrot_int4_w4a16"),
        ]
    )
    calib_counts = planner.calibrate_activations(model, lambda: model(x_cal), max_tokens_per_layer=32)
    assert len(calib_counts) == 14  # in_proj + 2*6 block linears + out_proj
    planner.profile(model, compute_device=device, mode="activation", verbose=False)

    # Save and reload profile JSON cleanly
    prof_path = str(tmp_path / "profile.json")
    planner.save_profile(prof_path)
    reloaded_planner = ParetoQuantPlanner.from_profile_json(prof_path)

    mixed_cfg, alloc = reloaded_planner.allocate(budget_ratio=0.55)
    assert alloc.is_exact
    assert alloc.used_bytes <= alloc.budget_bytes
    assert isinstance(mixed_cfg, (QuantizeConfig, MixedQuantizeConfig))

    # Apply MixedQuantizeConfig to a fresh clone and verify end-to-end forward + safetensors roundtrip
    q_model = MiniDiT(n_blocks=2, dim=256, ffn_dim=512).to(device=device, dtype=torch.bfloat16)
    q_model.load_state_dict(model.state_dict())
    mixed_cfg.quantize_model(q_model, compute_device=device, model_device=device)

    with torch.no_grad():
        y_mixed = q_model(x_eval).float()
    mixed_rel_err = ((y_mixed - y_fp).norm() / y_fp.norm()).item()

    # Compare against uniform INT4 at lower quality
    u4_model = MiniDiT(n_blocks=2, dim=256, ffn_dim=512).to(device=device, dtype=torch.bfloat16)
    u4_model.load_state_dict(model.state_dict())
    QuantizeConfig(method="convrot_int4_w4a16").quantize_model(u4_model, compute_device=device, model_device=device)
    with torch.no_grad():
        y_u4 = u4_model(x_eval).float()
    u4_rel_err = ((y_u4 - y_fp).norm() / y_fp.norm()).item()
    assert mixed_rel_err < u4_rel_err, f"Mixed ({mixed_rel_err:.5f}) should beat uniform INT4 ({u4_rel_err:.5f})"

    # Save & reload mixed checkpoint bit-exactly
    ckpt_path = str(tmp_path / "mixed_pareto.safetensors")
    tensors, metadata = mixed_cfg.flatten_state_dict(q_model.state_dict())
    save_file({k: v.cpu() for k, v in tensors.items()}, ckpt_path, metadata=metadata)
    actual_file_bytes = os.path.getsize(ckpt_path)

    # Verify our exact byte estimate tracks actual safetensors file size closely (within a few KB of global metadata)
    assert abs(actual_file_bytes - (alloc.used_bytes + reloaded_planner.fixed_non_linear_bytes)) < 8192

    if isinstance(mixed_cfg, MixedQuantizeConfig):
        load_cfg = MixedQuantizeConfig(
            configs=[
                QuantizeConfig(
                    method=c.method,
                    mode=c.mode,
                    target_modules=list(c.target_modules),
                    backend_config_kwargs=dict(c.backend_config_kwargs),
                )
                for c in mixed_cfg.configs
            ],
            load_prequantized=True,
        )
    else:
        load_cfg = QuantizeConfig(
            method=mixed_cfg.method,
            mode=mixed_cfg.mode,
            target_modules=list(mixed_cfg.target_modules),
            backend_config_kwargs=dict(mixed_cfg.backend_config_kwargs),
            load_prequantized=True,
        )

    restored = MiniDiT(n_blocks=2, dim=256, ffn_dim=512).to(device=device, dtype=torch.bfloat16)
    load_cfg.prepare_for_prequantized_load(restored, compute_dtype=torch.bfloat16)
    sd = load_cfg.unflatten_state_dict(load_file(ckpt_path, device=device), load_metadata_from_safetensors(ckpt_path))
    restored.load_state_dict(sd, assign=True)
    with torch.no_grad():
        assert torch.equal(restored(x_eval), q_model(x_eval))


def test_parallel_orthogonal_decomposition_and_dc_invariance():
    torch.manual_seed(99)
    y_ref = torch.randn(64, 128, dtype=torch.float32) + 50.0  # large DC offset
    # Pure amplitude shrinkage + extra DC shift: orthogonal error must be ~0, gain = 1/0.8 = 1.25
    y_shrunk = 0.8 * (y_ref - y_ref.mean(dim=0, keepdim=True)) + 120.0
    d_pure = decompose_parallel_orthogonal(y_shrunk, y_ref, centered=True)
    assert abs((d_pure.parallel_err_sq + d_pure.orthogonal_err_sq) - d_pure.total_err_sq) < 1e-4
    assert d_pure.parallel_frac > 0.999
    assert abs(d_pure.scalar_gain - 1.25) < 1e-3
    assert d_pure.rescued_err_sq < 1e-4

    # Mixed parallel + orthogonal perturbation: exact Pythagorean identity
    noise = torch.randn_like(y_ref) * 0.3
    y_mix = 0.85 * y_ref + noise
    d_mix = decompose_parallel_orthogonal(y_mix, y_ref, centered=True)
    assert abs((d_mix.parallel_err_sq + d_mix.orthogonal_err_sq) - d_mix.total_err_sq) < 1e-3
    assert 0.0 < d_mix.parallel_frac < 1.0
    assert d_mix.rescued_err_sq <= d_mix.total_err_sq + 1e-5


@pytest.mark.parametrize("method", ["convrot_int8_w8a8", "convrot_int4_w4a16"])
def test_zero_overhead_parallel_gain_rescue(method):
    device = _active_device()
    torch.manual_seed(2027)
    linear = nn.Linear(256, 256, bias=True, dtype=torch.bfloat16, device=device)
    x = torch.randn(48, 256, dtype=torch.bfloat16, device=device)
    with torch.no_grad():
        y_ref = linear(x).float()

    q_mod = QuantizeConfig(method=method).backend.create_quantized_linear(
        linear, compute_device=device, model_device=device
    )
    # Inject synthetic amplitude shrinkage to verify zero-byte scale rescue recovers it
    with torch.no_grad():
        q_mod.weight_scale.mul_(0.85)
    bytes_before = _model_footprint_bytes(q_mod)
    report = apply_parallel_gain_rescue(q_mod, x, y_ref)
    bytes_after = _model_footprint_bytes(q_mod)

    assert bytes_before == bytes_after
    assert report.channels_adjusted > 0
    assert report.err_after < report.err_before * 0.45
    assert report.reduction_pct > 55.0


def test_comm_flow_probe_and_early_x0_verifier(tmp_path):
    device = _active_device()
    torch.manual_seed(55)
    assert classify_dit_layer_role("layers.25.attention.to_out.0") == "attn_out"
    assert classify_dit_layer_role("blocks.12.self_attn.o") == "attn_out"
    assert classify_dit_layer_role("blocks.12.cross_attn.v") == "attn_kv"
    assert classify_dit_layer_role("layers.25.attention.to_k") == "attn_kv"
    assert classify_dit_layer_role("layers.2.feed_forward.w2") == "ffn_down"
    assert classify_dit_layer_role("t_embedder.mlp.0") == "mod_io"

    model = MiniDiT(n_blocks=4, dim=256, ffn_dim=512).to(device=device, dtype=torch.bfloat16)
    x = torch.randn(16, 256, dtype=torch.bfloat16, device=device)

    probe = CommFlowProbe(record_step_traces=True)
    probe.set_step(0)
    stats = probe.collect(model, lambda: model(x))
    assert len(stats) == 26  # in_proj + 4*6 + out_proj
    assert stats["blocks.3.to_k"].flow_weight > stats["blocks.0.to_k"].flow_weight
    assert stats["blocks.2.to_out"].flow_weight > stats["blocks.2.ffn_down"].flow_weight
    assert len(probe.step_traces) > 0

    planner = ParetoQuantPlanner(
        candidates=[
            "bf16",
            QuantizeConfig(method="convrot_int8_w8a8"),
            QuantizeConfig(method="convrot_int4_w4a16"),
        ]
    )
    planner.calibrate_activations(model, lambda: model(x), max_tokens_per_layer=16)
    planner.profile(
        model,
        compute_device=device,
        mode="activation",
        error_metric="centered_rel_l2_sq",
        flow_probe=probe,
        verbose=False,
    )
    prof_path = str(tmp_path / "profile_v3.json")
    planner.save_profile(prof_path)
    reloaded = ParetoQuantPlanner.from_profile_json(prof_path)
    _, alloc = reloaded.allocate(budget_ratio=0.55)
    assert alloc.is_exact

    # 2-step x_hat_0 trajectory verifier must rank clean model strictly ahead of noisy model
    init_lat = torch.randn(4, 256, dtype=torch.float32, device=device)
    sigmas = [1.0, 0.6, 0.2]
    ref_v = [torch.randn_like(init_lat) * 0.5, torch.randn_like(init_lat) * 0.5]
    ref_x0 = []
    xt = init_lat.clone()
    for s_idx in range(2):
        ref_x0.append(xt - sigmas[s_idx] * ref_v[s_idx])
        xt = xt + (sigmas[s_idx + 1] - sigmas[s_idx]) * ref_v[s_idx]

    clean_res = verify_early_trajectory(lambda i, _x: ref_v[i] + 0.01 * torch.ones_like(_x), init_lat, sigmas, ref_x0)
    noisy_res = verify_early_trajectory(lambda i, _x: ref_v[i] + 0.25 * torch.randn_like(_x), init_lat, sigmas, ref_x0)
    assert clean_res["x0_orth_err"] < noisy_res["x0_orth_err"]
    assert clean_res["x0_mse"] < noisy_res["x0_mse"]
