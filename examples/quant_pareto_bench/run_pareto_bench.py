"""Unified dual-hardware Pareto quantization benchmark for DiffSynth-Studio (CUDA & Intel XPU).

Runs end-to-end calibration, layer sensitivity profiling (activation-aware vs weight-only),
exact MCKP mixed-quantization allocation, same-seed generation, quality evaluation
(PSNR / SSIM), and separated latency + memory reporting on Tongyi-MAI/Z-Image-Turbo.

Example (Intel Arc B390 or NVIDIA RTX 4070 12GB):
    python examples/quant_pareto_bench/run_pareto_bench.py \
        --suite examples/quant_pareto_bench/eval_suite_v1.json \
        --out_dir outputs/pareto_z_image_turbo \
        --budgets_ratio 0.38,0.48,0.58,0.72 \
        --num_prompts 5
"""

from __future__ import annotations

import argparse, gc, glob, json, math, os, platform, time
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image
import torch

from diffsynth.core.device import get_available_device_type
from diffsynth.core.loader.model import load_model
from diffsynth.core.quant import ParetoQuantPlanner, QuantizeConfig
from diffsynth.models.z_image_dit import ZImageDiT
from diffsynth.pipelines.z_image import ModelConfig, ZImagePipeline


def _sync_device(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif device.startswith("xpu") and hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.synchronize()


def _empty_cache(device: str) -> None:
    gc.collect()
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif device.startswith("xpu") and hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.empty_cache()


def _reset_peak_memory(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    elif device.startswith("xpu") and hasattr(torch, "xpu") and torch.xpu.is_available():
        if hasattr(torch.xpu, "reset_peak_memory_stats"):
            torch.xpu.reset_peak_memory_stats()


def _collect_memory_metrics(device: str) -> dict[str, Optional[float]]:
    metrics: dict[str, Optional[float]] = {}
    if device.startswith("cuda") and torch.cuda.is_available():
        metrics["max_memory_allocated_gib"] = round(torch.cuda.max_memory_allocated() / 1024**3, 4)
        metrics["max_memory_reserved_gib"] = round(torch.cuda.max_memory_reserved() / 1024**3, 4)
    elif device.startswith("xpu") and hasattr(torch, "xpu") and torch.xpu.is_available():
        if hasattr(torch.xpu, "max_memory_allocated"):
            metrics["xpu_max_allocated_gib"] = round(torch.xpu.max_memory_allocated() / 1024**3, 4)
        if hasattr(torch.xpu, "max_memory_reserved"):
            metrics["xpu_max_reserved_gib"] = round(torch.xpu.max_memory_reserved() / 1024**3, 4)
    try:
        import psutil
        mem = psutil.Process(os.getpid()).memory_info()
        rss = getattr(mem, "peak_wset", mem.rss)
        metrics["process_peak_ram_gib"] = round(rss / 1024**3, 4)
    except Exception:
        pass
    return metrics


def _hardware_info(device: str) -> dict[str, Any]:
    info: dict[str, Any] = {
        "device": device,
        "torch_version": torch.__version__,
        "platform": platform.platform(),
    }
    if device.startswith("cuda") and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu_name"] = props.name
        info["compute_capability"] = f"sm_{props.major}{props.minor}"
        info["total_vram_gib"] = round(props.total_memory / 1024**3, 2)
    elif device.startswith("xpu") and hasattr(torch, "xpu") and torch.xpu.is_available():
        info["gpu_name"] = torch.xpu.get_device_name(0)
        if hasattr(torch.xpu, "get_device_properties"):
            info["total_vram_gib"] = round(torch.xpu.get_device_properties(0).total_memory / 1024**3, 2)
    return info


def _compute_psnr(img_a: Image.Image, img_b: Image.Image) -> float:
    a = np.asarray(img_a.convert("RGB"), dtype=np.float64)
    b = np.asarray(img_b.convert("RGB"), dtype=np.float64)
    mse = float(np.mean((a - b) ** 2))
    if mse <= 1e-12:
        return 100.0
    return 10.0 * math.log10((255.0 * 255.0) / mse)


def _compute_ssim(img_a: Image.Image, img_b: Image.Image) -> float:
    a = np.asarray(img_a.convert("RGB"), dtype=np.float64) / 255.0
    b = np.asarray(img_b.convert("RGB"), dtype=np.float64) / 255.0
    try:
        from skimage.metrics import structural_similarity
        return float(structural_similarity(a, b, channel_axis=2, data_range=1.0))
    except Exception:
        ya = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
        yb = 0.299 * b[..., 0] + 0.587 * b[..., 1] + 0.114 * b[..., 2]
        c1, c2 = 0.01**2, 0.03**2
        mu_a, mu_b = ya.mean(), yb.mean()
        var_a, var_b = ya.var(), yb.var()
        cov = float(np.mean((ya - mu_a) * (yb - mu_b)))
        return float(((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2)))


def _parse_candidate(spec_str: str):
    spec_str = spec_str.strip()
    if spec_str.lower() in ("bf16", "fp16", "fp32"):
        return spec_str.lower()
    if ":" not in spec_str:
        return QuantizeConfig(method=spec_str)
    method, raw_kv = spec_str.split(":", 1)
    kwargs: dict[str, Any] = {}
    for pair in raw_kv.split(";"):
        if not pair.strip():
            continue
        k, v = pair.split("=", 1)
        k, v = k.strip(), v.strip()
        if v.lower() in ("true", "false"):
            kwargs[k] = v.lower() == "true"
        else:
            try:
                kwargs[k] = int(v)
            except ValueError:
                try:
                    kwargs[k] = float(v)
                except ValueError:
                    kwargs[k] = v
    return QuantizeConfig(method=method.strip(), backend_config_kwargs=kwargs)


def _load_z_image_pipeline(device: str, bf16_offload: bool = False) -> tuple[ZImagePipeline, list[str]]:
    offload_cfg = {
        "offload_dtype": torch.bfloat16, "offload_device": "cpu",
        "onload_dtype": torch.bfloat16, "onload_device": "cpu",
        "preparing_dtype": torch.bfloat16, "preparing_device": device,
        "computation_dtype": torch.bfloat16, "computation_device": device,
    }
    dit_extra = offload_cfg if bf16_offload else {}
    dit_cfg = ModelConfig(model_id="Tongyi-MAI/Z-Image-Turbo", origin_file_pattern="transformer/*.safetensors", **dit_extra)
    te_cfg = ModelConfig(model_id="Tongyi-MAI/Z-Image-Turbo", origin_file_pattern="text_encoder/*.safetensors", **offload_cfg)
    vae_cfg = ModelConfig(model_id="Tongyi-MAI/Z-Image-Turbo", origin_file_pattern="vae/diffusion_pytorch_model.safetensors", **offload_cfg)
    tok_cfg = ModelConfig(model_id="Tongyi-MAI/Z-Image-Turbo", origin_file_pattern="tokenizer/")
    vram_limit = None
    if bf16_offload and device.startswith("cuda") and torch.cuda.is_available():
        vram_limit = torch.cuda.mem_get_info(device)[1] / (1024**3) - 1.0
    pipe = ZImagePipeline.from_pretrained(torch_dtype=torch.bfloat16, device=device, model_configs=[dit_cfg, te_cfg, vae_cfg], tokenizer_config=tok_cfg, vram_limit=vram_limit)
    dit_paths = dit_cfg.path if isinstance(dit_cfg.path, list) else sorted(glob.glob(dit_cfg.path))
    return pipe, dit_paths


def _eval_config(
    label: str,
    pipe: ZImagePipeline,
    prompts: list[dict[str, Any]],
    device: str,
    height: int,
    width: int,
    steps: int,
    out_dir: Path,
    golden_images: Optional[dict[str, Image.Image]],
    extra_meta: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Image.Image]]:
    img_dir = out_dir / "images" / label
    img_dir.mkdir(parents=True, exist_ok=True)
    generated: dict[str, Image.Image] = {}
    e2e_latencies: list[float] = []
    dit_latencies: list[float] = []
    te_latencies: list[float] = []
    vae_latencies: list[float] = []
    psnrs: list[float] = []
    ssims: list[float] = []

    stage_acc = {"dit": 0.0, "te": 0.0, "vae": 0.0}
    orig_dit_fwd = pipe.dit.forward
    orig_te_fwd = pipe.text_encoder.forward if pipe.text_encoder is not None else None
    orig_vae_fwd = pipe.vae_decoder.forward if pipe.vae_decoder is not None else None

    def _timed_wrap(fn, key: str):
        def wrapped(*a, **kw):
            _sync_device(device)
            t0 = time.perf_counter()
            out = fn(*a, **kw)
            _sync_device(device)
            stage_acc[key] += time.perf_counter() - t0
            return out
        return wrapped

    _ = pipe(prompt=prompts[0]["prompt"], seed=prompts[0]["seed"], height=height, width=width, num_inference_steps=steps, rand_device="cpu")
    _sync_device(device)
    _reset_peak_memory(device)

    pipe.dit.forward = _timed_wrap(orig_dit_fwd, "dit")
    if orig_te_fwd is not None:
        pipe.text_encoder.forward = _timed_wrap(orig_te_fwd, "te")
    if orig_vae_fwd is not None:
        pipe.vae_decoder.forward = _timed_wrap(orig_vae_fwd, "vae")

    try:
        for item in prompts:
            pid = item["id"]
            stage_acc["dit"] = stage_acc["te"] = stage_acc["vae"] = 0.0
            _sync_device(device)
            t0 = time.perf_counter()
            image = pipe(prompt=item["prompt"], seed=item["seed"], height=height, width=width, num_inference_steps=steps, rand_device="cpu")
            _sync_device(device)
            dt = time.perf_counter() - t0
            e2e_latencies.append(dt)
            dit_latencies.append(stage_acc["dit"])
            te_latencies.append(stage_acc["te"])
            vae_latencies.append(stage_acc["vae"])
            generated[pid] = image
            image.save(img_dir / f"{pid}.png")
            if golden_images is not None and pid in golden_images:
                psnrs.append(_compute_psnr(image, golden_images[pid]))
                ssims.append(_compute_ssim(image, golden_images[pid]))
    finally:
        pipe.dit.forward = orig_dit_fwd
        if orig_te_fwd is not None:
            pipe.text_encoder.forward = orig_te_fwd
        if orig_vae_fwd is not None:
            pipe.vae_decoder.forward = orig_vae_fwd

    def _med_p90(vals: list[float]) -> tuple[float, float]:
        s = sorted(vals)
        return s[len(s) // 2], s[min(len(s) - 1, int(math.ceil(0.9 * len(s))) - 1)]

    median_s, p90_s = _med_p90(e2e_latencies)
    dit_med, dit_p90 = _med_p90(dit_latencies)
    te_med, _ = _med_p90(te_latencies)
    vae_med, _ = _med_p90(vae_latencies)
    record = {
        "label": label,
        "median_s": round(median_s, 3),
        "p90_s": round(p90_s, 3),
        "dit_denoise_median_s": round(dit_med, 3),
        "dit_denoise_p90_s": round(dit_p90, 3),
        "text_encode_median_s": round(te_med, 3),
        "vae_decode_median_s": round(vae_med, 3),
        "per_prompt_s": [round(x, 3) for x in e2e_latencies],
        "per_prompt_dit_s": [round(x, 3) for x in dit_latencies],
        "mean_psnr_db": round(float(np.mean(psnrs)), 3) if psnrs else None,
        "mean_ssim": round(float(np.mean(ssims)), 4) if ssims else None,
        "per_prompt_psnr_db": [round(x, 3) for x in psnrs],
        "per_prompt_ssim": [round(x, 4) for x in ssims],
        "memory": _collect_memory_metrics(device),
        **extra_meta,
    }
    return record, generated


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Z-Image-Turbo Pareto quantization benchmark")
    parser.add_argument("--suite", default="examples/quant_pareto_bench/eval_suite_v1.json")
    parser.add_argument("--out_dir", default="outputs/pareto_z_image_turbo")
    parser.add_argument("--device", default=None)
    parser.add_argument("--candidates", default="bf16,convrot_int8_w8a8,convrot_int4_w4a16")
    parser.add_argument("--budgets_ratio", default="0.38,0.48,0.58,0.72")
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--num_prompts", type=int, default=5)
    parser.add_argument("--calib_tokens", type=int, default=64)
    parser.add_argument("--bf16_offload", action="store_true")
    parser.add_argument("--skip_weight_ablation", action="store_true")
    args = parser.parse_args()

    device = args.device or get_available_device_type()
    hw = _hardware_info(device)
    bf16_offload = args.bf16_offload or (device.startswith("cuda") and hw.get("total_vram_gib", 99) < 15.0)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(args.suite, "r", encoding="utf-8") as f:
        suite = json.load(f)
    prompts = suite["prompts"][: args.num_prompts]
    cand_specs = [_parse_candidate(s) for s in args.candidates.split(",") if s.strip()]
    ratios = [float(x.strip()) for x in args.budgets_ratio.split(",") if x.strip()]

    print(f"[INFO] Hardware: {hw} | bf16_offload={bf16_offload}")
    print(f"[INFO] Candidates: {[c if isinstance(c, str) else c.method for c in cand_specs]}")

    t_load0 = time.perf_counter()
    pipe, dit_paths = _load_z_image_pipeline(device=device, bf16_offload=bf16_offload)
    cold_load_s = time.perf_counter() - t_load0

    planner_act = ParetoQuantPlanner(candidates=cand_specs)
    calib_prompts = prompts[: min(2, len(prompts))]
    planner_act.calibrate_activations(
        pipe.dit,
        lambda: [
            pipe(prompt=p["prompt"], seed=p["seed"], height=args.height, width=args.width, num_inference_steps=args.steps, rand_device="cpu")
            for p in calib_prompts
        ],
        max_tokens_per_layer=args.calib_tokens,
    )

    bf16_rec, golden_imgs = _eval_config(
        "bf16_golden", pipe, prompts, device, args.height, args.width, args.steps, out_dir, None,
        {"cold_load_s": round(cold_load_s, 3), "bf16_offload": bf16_offload},
    )
    results = [bf16_rec]

    # Reload a clean CPU FP DiT for streaming 1-layer-at-a-time sensitivity profiling
    pipe.dit = None
    _empty_cache(device)
    cpu_dit = load_model(ZImageDiT, dit_paths, torch_dtype=torch.bfloat16, device="cpu", use_disk_map=True)

    t_prof0 = time.perf_counter()
    planner_act.profile(cpu_dit, compute_device=device, mode="activation", verbose=True)
    act_profile_s = time.perf_counter() - t_prof0
    planner_act.save_profile(str(out_dir / "profile_activation.json"))

    planner_wt = None
    if not args.skip_weight_ablation:
        planner_wt = ParetoQuantPlanner(candidates=cand_specs)
        planner_wt.profile(cpu_dit, compute_device=device, mode="weight", verbose=True)
        planner_wt.save_profile(str(out_dir / "profile_weight.json"))

    del cpu_dit
    _empty_cache(device)

    def _reload_dit_and_eval(label: str, qcfg: Optional[Any], meta: dict[str, Any]) -> None:
        pipe.dit = None
        _empty_cache(device)
        t_q0 = time.perf_counter()
        pipe.dit = load_model(ZImageDiT, dit_paths, torch_dtype=torch.bfloat16, device=device, use_disk_map=True, quantize=qcfg)
        quant_load_s = time.perf_counter() - t_q0
        meta = {**meta, "quant_load_s": round(quant_load_s, 3)}
        rec, _ = _eval_config(label, pipe, prompts, device, args.height, args.width, args.steps, out_dir, golden_imgs, meta)
        results.append(rec)
        print(
            f"[RESULT] {label:<24} | dit={meta.get('dit_gib', 0):.3f} GiB | "
            f"dit_s={rec['dit_denoise_median_s']:.2f}s | e2e={rec['median_s']:.2f}s | "
            f"PSNR={rec['mean_psnr_db']} dB | SSIM={rec['mean_ssim']}"
        )

    _, max_lin = planner_act.storage_bounds(include_non_linear=False)
    bf16_rec["dit_gib"] = round((max_lin + planner_act.fixed_non_linear_bytes) / 1024**3, 4)

    for spec in planner_act.candidates:
        if spec.is_fp:
            continue
        est_bytes = planner_act.fixed_non_linear_bytes + sum(
            next(o.cost_bytes for o in lp.options if o.candidate_id == spec.candidate_id)
            for lp in planner_act.layer_profiles
        )
        _reload_dit_and_eval(
            f"uniform_{spec.candidate_id}",
            spec.quant_config,
            {"kind": "uniform", "dit_bytes": est_bytes, "dit_gib": round(est_bytes / 1024**3, 4)},
        )

    for ratio in ratios:
        qcfg, alloc = planner_act.allocate(budget_ratio=ratio, include_non_linear=True)
        tot_b = alloc.used_bytes + planner_act.fixed_non_linear_bytes
        _reload_dit_and_eval(
            f"mckp_act_{int(round(ratio * 100))}pct",
            qcfg,
            {
                "kind": "mckp_activation",
                "budget_ratio": ratio,
                "dit_bytes": tot_b,
                "dit_gib": round(tot_b / 1024**3, 4),
                "solve_time_ms": round(alloc.solve_time_ms, 3),
                "is_exact": alloc.is_exact,
                "counts_by_candidate": alloc.counts_by_candidate,
                "predicted_error": alloc.total_error,
            },
        )
        if planner_wt is not None:
            qcfg_w, alloc_w = planner_wt.allocate(budget_ratio=ratio, include_non_linear=True)
            tot_bw = alloc_w.used_bytes + planner_wt.fixed_non_linear_bytes
            _reload_dit_and_eval(
                f"mckp_wt_{int(round(ratio * 100))}pct",
                qcfg_w,
                {
                    "kind": "mckp_weight_only",
                    "budget_ratio": ratio,
                    "dit_bytes": tot_bw,
                    "dit_gib": round(tot_bw / 1024**3, 4),
                    "solve_time_ms": round(alloc_w.solve_time_ms, 3),
                    "is_exact": alloc_w.is_exact,
                    "counts_by_candidate": alloc_w.counts_by_candidate,
                    "predicted_error": alloc_w.total_error,
                },
            )

    summary = {
        "hardware": hw,
        "model": "Tongyi-MAI/Z-Image-Turbo",
        "resolution": [args.height, args.width],
        "steps": args.steps,
        "num_prompts": len(prompts),
        "activation_profile_s": round(act_profile_s, 3),
        "results": results,
    }
    report_path = out_dir / f"pareto_results_{device}.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[DONE] Saved Pareto benchmark report to {report_path}")


if __name__ == "__main__":
    main()
