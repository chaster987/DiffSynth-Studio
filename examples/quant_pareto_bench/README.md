# Quantization Pareto Benchmark (`examples/quant_pareto_bench`)

Reproducible end-to-end benchmark harness for **Cross-Hardware ConvRot (`diffsynth/core/quant/backends/convrot.py`)** and **Exact MCKP Pareto Mixed Quantization (`diffsynth/core/quant/pareto.py`)** on `Tongyi-MAI/Z-Image-Turbo`.

## Quick Start

### 1. Intel Arc XPU (e.g., Arc B390 UMA)
```bash
export DIFFSYNTH_MODEL_BASE_PATH="/path/to/models"
python examples/quant_pareto_bench/run_pareto_bench.py \
  --suite examples/quant_pareto_bench/eval_suite_v1.json \
  --out_dir outputs/pareto_z_image_turbo_xpu \
  --candidates bf16,convrot_int8_w8a8,convrot_int4_w4a16 \
  --budgets_ratio 0.38,0.48,0.58,0.72 \
  --num_prompts 5
```

### 2. NVIDIA CUDA (e.g., RTX 4070 Laptop 8GB `sm_89`, `~5.4 GiB` DiT resident red line)

**Cross-hardware ConvRot + MCKP (8GB VRAM-wall sweep):**
```bash
export DIFFSYNTH_MODEL_BASE_PATH="/path/to/models"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
python examples/quant_pareto_bench/run_pareto_bench.py \
  --suite examples/quant_pareto_bench/eval_suite_v1.json \
  --out_dir outputs/pareto_z_image_turbo_4070_8gb_convrot \
  --candidates bf16,convrot_int8_w8a8,convrot_int4_w4a16 \
  --budgets_ratio 0.30,0.36,0.42,0.46 \
  --bf16_offload \
  --num_prompts 5
```

**MCKP Non-Uniform Per-Layer `target_bpp` on Upstream EntroPack (8GB golden zone):**
```bash
python examples/quant_pareto_bench/run_pareto_bench.py \
  --suite examples/quant_pareto_bench/eval_suite_v1.json \
  --out_dir outputs/pareto_z_image_turbo_4070_8gb_entropack \
  --candidates "bf16,entropack_lossy_quant:target_bpp=6.0,entropack_lossy_quant:target_bpp=4.0,entropack_lossy_quant:target_bpp=3.0" \
  --budgets_ratio 0.26,0.32,0.38,0.44 \
  --bf16_offload \
  --num_prompts 5
```

## Metrics & Protocol

- **Fixed prompts & seeds**: `eval_suite_v1.json` (`rand_device="cpu"` guarantees identical initial noise across CUDA and XPU).
- **Quality**: Same-seed `PSNR (dB)` and `SSIM` against the BF16 golden render, plus saved PNGs for local detail crops.
- **Timing & Memory**: Warmup pass excluded; median & P90 with device synchronization; separated device allocated/reserved and process peak RAM columns.
