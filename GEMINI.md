# Team Collaboration & Agent Rules (`AIHT2027 · Topic 3.3`)

This guide applies to all human contributors and AI coding agents (Gemini / Antigravity / Codex) working on `chaster987/DiffSynth-Studio` (`feat/convrot-xpu-mckp-pareto`).

> **Upstream PR note**: `GEMINI.md` and `experiments/` are for team collaboration on our competition branch only. Remove them before opening any pull request to `modelscope/DiffSynth-Studio`.

## 1. Mission & Single-Line Scope

- **Event**: ModelScope AIHT2027 Topic 3.3 — *Diffusion Model Compute Resource Optimization* (Apache-2.0).
- **Unified Mainline**: **Parameter Quantization** — white-box DiT communication-flow sensitivity probing (`CommFlowProbe`) + exact MCKP Pareto mixed-precision planning (`ParetoQuantPlanner`) + cross-hardware `ConvRot` backend (NVIDIA CUDA + Intel Arc XPU) + lossless online rotation/FP8 LoRA contract.
- **Orthogonal Synergy**: **VRAM Management** (`diffsynth/core/vram/` residency, Disk Offload, prefetch) is evaluated **strictly under fixed precision** so scheduling gains and quantization gains never contaminate each other.

## 2. Team & Dual-Hardware Matrix

| Member | Hardware | Primary Focus |
| :--- | :--- | :--- |
| `chaster987` (Captain) | **Intel Arc B390 (32GB UMA, `Xe3`)** + Colab CUDA | `CommFlowProbe` & `ParetoQuantPlanner` (`pareto.py`), `ConvRotQuantBackend` XPU/CUDA, ModelScope Studios & pre-quantized checkpoints |
| `Qi714` | **RTX 4070 Laptop 8GB (`sm_89`, `~5.4 GiB` DiT resident red line)** | 8GB CUDA VRAM-wall benchmarks (`0.30/0.36/0.42/0.46`), `sm_89` baselines (`EntroPack-INT8` / `FP8` / `ConvRot`), lossless online LoRA contract in `diffsynth/core/quant/`, fixed-precision VRAM scheduling ablation |

## 3. Two-Zone Isolation & Git Hygiene (Zero Cross-Pollution)

We use **strict personal sandbox zones + one shared stable integration branch** so both members (and their Gemini agents) can experiment freely without breaking each other's work:

### Branch Tiers
1. **`main`** — Read-only mirror of `upstream/main` (`modelscope/DiffSynth-Studio`). Never commit directly.
2. **`feat/convrot-xpu-mckp-pareto`** — **Shared Stable Integration Trunk**. Only merge verified, warning-free (`pytest -q -W error`) changes here; **never force-push** or push half-baked experiments directly to this branch.
3. **Personal Sandbox Branches (experiment freely here!)**:
   - `dev/chaster987/<topic>` (e.g. `dev/chaster987/commflow-probe-v3`) — `chaster987`'s zone.
   - `dev/qi714/<topic>` (e.g. `dev/qi714/4070-8gb-bench`) — `Qi714`'s zone.
   - Sync from `feat/convrot-xpu-mckp-pareto` whenever you want the other side's stable updates; promote your finished work back to `feat/convrot-xpu-mckp-pareto` via PR or clean merge.

### Directory Zones
- `experiments/chaster987/` — `chaster987`'s private scratch/experiment scripts, lightweight JSON summaries, and notes.
- `experiments/qi714/` — `Qi714`'s private scratch/experiment scripts, 8GB 4070 summaries, and notes.
- `experiments/shared/` — Cross-team alignment notes and merged dual-hardware comparison tables.
- **Zone Rule**: **Read each other's zone freely for inspiration & alignment, but NEVER edit or delete files inside the other member's `dev/<name>/*` branch or `experiments/<name>/` directory.**
- **No large binaries in git**: Never commit model weights (`.safetensors`, `.bin`, `.pt`), raw `outputs/` folders, or full-res PNG dumps in any branch or zone. Use Conventional Commits (`feat(quant): ...`, `exp(qi714): ...`, `exp(chaster987): ...`).

## 4. Core File Ownership & Upstream Collision Boundaries

- **Do NOT modify upstream-contested files** unless explicitly agreed by both members:
  - `diffsynth/core/quant/backends/entropack.py` (active upstream PR `#1841`)
  - `AutoWrappedLinear.fp8_linear` in `diffsynth/core/vram/` (active upstream PR `#1917`)
- **When promoting code into `feat/convrot-xpu-mckp-pareto`** (coordinate before touching shared core files):
  - `chaster987` primary: `diffsynth/core/quant/pareto.py`, `diffsynth/core/device/`
  - `Qi714` primary: 8GB CUDA / `MOSS-Image-SFT` benchmark extensions, fixed-precision VRAM scheduling experiments
  - **Shared (sync via PR/note before merging to trunk)**: `diffsynth/core/quant/backends/convrot.py`, `examples/quant_pareto_bench/`, `tests/test_convrot_mckp_pareto.py`

## 5. Clean-Room Apache-2.0 & Code Style Red Lines

1. **100% Apache-2.0 clean-room**: NEVER copy pre-competition private repos, ComfyUI plugin code, or private local paths (`C:\Users\...`, `D:\...`) into this repository. Re-implement every transferred idea cleanly against native `diffsynth.core.quant` / `diffsynth.core.vram` contracts.
2. **Follow `.agents/skills/diffsynth-style/SKILL.md`** for all `.py` files:
   - **English-only comments and docstrings** (no Chinese characters in `.py` files).
   - No unused imports, no absolute paths, no decorative `# ===` / `# ---` comment banners.
   - Single-line `ModelConfig(...)` calls in scripts; single trailing newline at EOF.
   - Never rely on `weight.dtype` / `weight.device` inside forward logic (derive compute dtype/device from input activations so Disk/CPU Offload and quantized storage stay compatible).
3. **Mandatory verification before push**:
   ```bash
   pytest -q -W error tests/test_convrot_mckp_pareto.py
   ```
   All tests must pass with zero warnings (`-W error`). If adding new features, add matching unit tests in `tests/test_convrot_mckp_pareto.py` (or a new `tests/test_*.py`).

## 6. Honest Benchmark & Attribution Protocol

Every reported result in PRs, tables, or reports must follow these rules:

- **Fixed seed & suite**: Use `examples/quant_pareto_bench/eval_suite_v1.json` with `rand_device="cpu"` so CUDA and XPU share identical initial noise.
- **Separated timing**: Report `cold_load_s`, `text_encode_s`, `dit_denoise_s`, `vae_decode_s`, and `e2e_s` separately. On laptops (`RTX 4070 8GB`, `Arc B390`), use warmup + ABBA interleaved timing and log GPU temperature/power when possible.
- **Separated memory**: Report `max_memory_allocated`, `max_memory_reserved`, `host_rss`, and `checkpoint_bytes` separately — **never sum overlapping counters**, and **never convert OOM failures into speedup multiples**.
- **Full-image + local ROI quality**: Report full-image `PSNR / SSIM` (and `LPIPS` when installed) alongside high-frequency local ROI checks (text, eyes/hands, fine edges) and disclose any regression cases honestly.
- **Single-variable attribution**: Never attribute UMA pagefile escape or CPU-offload avoidance to pure matrix-multiply speedup; separate compute speedup (`dit_denoise_s`) from system residency speedup (`e2e_s`).

## 7. Environment Hygiene

- Always use an **isolated Python virtual environment** for `DiffSynth-Studio` (`pip install -e . --no-deps` + required deps). Never mutate an existing ComfyUI or system environment.
- On 8GB Windows CUDA laptops: set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, keep calibration activations on CPU, release Text Encoder before DiT profiling/quantization, and target `0.30,0.36,0.42,0.46` budget ratios around the `~5.4 GiB` resident red line.
