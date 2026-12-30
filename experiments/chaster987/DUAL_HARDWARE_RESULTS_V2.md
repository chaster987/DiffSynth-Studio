# Dual-Hardware Pareto Quantization Results (`Z-Image-Turbo` 6B · v1/v2)

Reproducible end-to-end results on `Tongyi-MAI/Z-Image-Turbo` (6B DiT, 276 targeted `nn.Linear` layers, `1024×1024`, 8 steps, fixed `eval_suite_v1.json` prompts `p01_bilingual_poster` & `p02_portrait_detail`, `rand_device="cpu"`).

- **Branch**: `chaster987/DiffSynth-Studio` @ `feat/convrot-xpu-mckp-pareto`
- **Unit tests**: `pytest -q -W error tests/test_convrot_mckp_pareto.py` — **11/11 PASSED** on both **Intel Arc B390 (`Xe3` XPU)** and **NVIDIA Tesla T4 (`sm_75` CUDA)**.
- **Raw JSON summaries**:
  - `experiments/chaster987/results/pareto_results_t4_v2.json`
  - `experiments/chaster987/results/pareto_results_b390_v1.json`

---

## 1. NVIDIA Tesla T4 (`sm_75`, 14.56 GiB VRAM, PyTorch `2.14.1+cu130`)

*Protocol notes: Text Encoder embeddings pre-cached (eliminates redundant TE passes across configs); Turing `sm_75` O(N) FP16-SDPA patch enabled for BF16 attention (QK-Norm precedes SDPA in `ZImageDiT`); `FluxVAEDecoder.tiled_forward` enabled; pure `dit_denoise_median_s` strictly separated from `vae_decode_median_s`.*

| Config | DiT Size | Peak VRAM (Alloc) | Pure DiT Time | E2E Time | Poster PSNR / SSIM | Portrait PSNR / SSIM | Mean PSNR / SSIM | MCKP Solve |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bf16_golden` | `11.464 GiB` | `13.74 GiB` | `187.53s` | `201.73s` | — | — | Ref | — |
| `uniform_ep_bpp4p0` (Upstream 4-bpp) | `2.885 GiB` | `4.47 GiB` | `189.47s` | `203.70s` | `12.64 / 0.6787` | `17.36 / 0.8076` | `15.00 dB / 0.7432` | — |
| `mckp_ep_act_match_bpp4` (v2 uncentered) | `2.885 GiB` | `4.47 GiB` | `189.97s` | `204.26s` | `11.11 / 0.6418` | `22.55 / 0.8799` | `16.83 dB / 0.7608` | `exact` (`4.54 ms`) |
| `mckp_ep_wt_match_bpp4` (Weight-only) | `2.885 GiB` | `4.47 GiB` | `190.13s` | `204.41s` | `12.56 / 0.6790` | `21.60 / 0.8506` | `17.08 dB / 0.7648` | `gap` (`199.31 ms`) |
| `uniform_ep_bpp6p0` (Upstream 6-bpp) | `4.340 GiB` | `5.93 GiB` | `189.95s` | `204.27s` | `13.43 / 0.7137` | `28.77 / 0.9473` | `21.10 dB / 0.8305` | — |
| **`mckp_ep_act_match_bpp6`** (Exact byte-match) | **`4.340 GiB`** | **`5.93 GiB`** | `189.94s` | `204.26s` | **`23.79 / 0.9280`** | `27.13 / 0.9330` | **`25.46 dB / 0.9305`** | **`exact` (`164.43 ms`)** |
| **`uniform_convrot_int8_w8a8`** (Our backend) | **`5.740 GiB`** | `7.29 GiB` | **`67.34s` (2.78×)** | **`82.72s` (2.44×)** | `19.57 / 0.8364` | **`31.36 / 0.9736`** | **`25.47 dB / 0.9050`** | — |
| **`mckp_cross_38pct`** (`BF16+ConvRot+NF4`) | **`4.354 GiB`** | **`5.91 GiB`** | **`126.34s` (1.48×)** | `140.66s` | `13.80 / 0.7076` | `24.97 / 0.9109` | `19.38 dB / 0.8092` | `239.73 ms` |

### Key Verified Takeaways (CUDA T4)
1. **Byte-matched `+4.36 dB / +0.100 SSIM` over upstream `EntroPack 6-bpp` (`+10.36 dB` on bilingual text poster)**: At identical `4.340 GiB` (308 KB smaller than uniform!) and `5.93 GiB` peak VRAM (fits comfortably inside RTX 4070 Laptop 8GB's `~5.4 GiB` DiT resident red line), `mckp_ep_act_match_bpp6` rescues the bilingual text poster from `13.43 dB` to `23.79 dB` with zero latency overhead (`189.94s` vs `189.95s`).
2. **`2.78×` pure-DiT speedup & `sm_75` compatibility**: Upstream `entropack_lossy_quant_int8(_raw)` raises `RuntimeError` on `sm_75` (requires `sm_80+`), and weight-only `entropack_lossy_quant` gives `0.99×` speed (`189.95s`). Our `convrot_int8_w8a8` runs natively on Turing INT8 Tensor Cores at **`67.34s` (`2.78×` pure DiT speedup)** and `25.47 dB` mean PSNR (`31.36 dB` portrait).
3. **3D Pareto Frontier (`VRAM × Latency × Quality`)**: At `~4.35 GiB` DiT (`~5.9 GiB` peak VRAM), `mckp_ep_act_match_bpp6` achieves highest quality (`25.46 dB`, `189.9s`), while `mckp_cross_38pct` trades quality (`19.38 dB`) for **`1.48×` pure DiT speedup** (`126.3s`).
4. **Honest low-budget regression motivating `CommFlowProbe` v3**: At `2.885 GiB`, v2's uncentered `rel_l2_sq` boosted portrait by `+5.19 dB` (`17.36 → 22.55 dB`) yet regressed the text poster by `-1.53 dB` (`12.64 → 11.11 dB`), confirming that uncentered single-layer relative L2 under-protects `attn.wo` error sinks and cross-modal/deep K/V communication pathways.

---

## 2. Intel Arc B390 (`Xe3`, 32GB UMA / 25.36 GiB Available, PyTorch `2.16.0+xpu`)

*Protocol notes: v1 run (`num_prompts=2`); pure DiT time (`2.85–2.92 s/it` BF16 vs `2.25 s/it` INT8) strictly separated from UMA pagefile swap at `19.20 GiB` XPU alloc (`105.18s` e2e BF16 vs `33.47s` e2e MCKP 58%).*

| Config | DiT Size | XPU Peak Alloc | Pure DiT Time | E2E Time | Mean PSNR | Mean SSIM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `bf16_golden` | `11.464 GiB` | `19.20 GiB` (UMA swap) | `~22–23s` | `105.18s` | Ref | Ref |
| `uniform_convrot_int8_w8a8` | `5.740 GiB` | `<14 GiB` | **`~18s` (`1.25×` pure XPU)** | `~34s` | `24.81 dB` | `0.9557` |
| `uniform_convrot_int4_w4a16` | `3.226 GiB` | `<11 GiB` | — | — | `15.41 dB` | `0.7454` |
| `mckp_act_48pct` (v1) | `5.502 GiB` | `<14 GiB` | — | — | `20.99 dB` | `0.9189` |
| **`mckp_act_58pct`** (`79 BF16 + 197 INT8`) | **`6.649 GiB`** | **`14.39 GiB`** | **`~17.5s`** | **`33.47s` (`3.14×` e2e)** | **`26.29 dB`** | **`0.9826`** |
| **`mckp_act_72pct`** (exact `10.65 ms`) | **`8.254 GiB`** | `<16 GiB` | — | — | **`26.98 dB`** (`34.05` portrait) | **`0.9976`** (portrait) |

### Key Verified Finding (276-Layer Profile Analysis)
- Weight-only INT4 relative L2 across all 276 layers is nearly flat (`max / median = 1.02×`: `0.01187` vs `0.01156`), causing Branch-and-Bound tie degeneracy (`44×` slower solve on T4).
- Activation output distortion spans **`21.1×`** (`layers.0.feed_forward.w2 = 0.05449` vs median `0.00258`), allowing exact MCKP to isolate high-leverage layers in `<11 ms`.

---

## 3. Next Milestone (`dev/chaster987/commflow-probe-v3`)

1. Implement clean-room **`CommFlowProbe` v3**: centered absolute output energy + parallel/orthogonal residual decomposition (`v_∥` vs `v_⊥`) + Q/K/V communication-flow & `attn.wo` sink weighting + 2-step `x̂_0` early-stop trajectory verifier.
2. Add full-image + high-frequency local ROI evaluation + ABBA laptop timing + 8GB streaming loader to `examples/quant_pareto_bench/`.
3. Coordinate with `Qi714` (`dev/qi714/*`) on RTX 4070 Laptop 8GB (`sm_89`) `0.30/0.36/0.42/0.46` VRAM-wall curves and online lossless LoRA contract.
