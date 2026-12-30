# AIHT2027 Topic 3.3 — 3-Hour Cloud GPU Breakthrough Campaign Report (v3)

- **Branch**: `dev/chaster987/commflow-probe-v3` (Commit `f1c42e8` + results)
- **Cloud Hardware**: NVIDIA Tesla T4 High-RAM (`sm_75`, `14.56 GiB VRAM`, `51 GiB RAM`, PyTorch `2.14.1+cu130`, `entropack[cuda13]`)
  - *Note*: Colab L4 and A100 pools returned HTTP 503 during allocation; pivoted immediately to T4 High-RAM with Turing `sm_75` FP16-SDPA + tiled VAE patches.
- **Session Hygiene**: `colab stop -s aiht2027-t4` verified (`No active sessions found on server`). All local traffic restricted to `<5 MB` JSON/JPEG bundles (0 multi-GB transfers through local proxy).

---

## Milestone A: `Z-Image-Turbo` (6B, 276 Layers) 5-Prompt Full-Image + Local-ROI + LPIPS Grand Ablation

Setup: `1024×1024`, 8 steps, 5 diverse prompts (`p01_bilingual_poster`, `p02_portrait_detail`, `p03_architecture_geometry`, `p04_chinese_street`, `p05_still_life_material`), `rand_device="cpu"`, pure DiT timing via `pipe.model_fn` wrapper, AlexNet LPIPS, and normalized high-frequency local ROI boxes.

| Configuration | Effective DiT Storage | Peak VRAM | Mean DiT Time (Speedup) | Full PSNR ↑ | Full SSIM ↑ | Full LPIPS ↓ | Local-ROI PSNR ↑ | Local-ROI LPIPS ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bf16_golden` | `11.464 GiB` | `13.11 GiB` | `172.76 s` (`1.00×`) | Ref | Ref | Ref | Ref | Ref |
| `uniform_ep_bpp4p0` (Upstream 4-bpp) | `2.885 GiB` | `5.07 GiB` | `174.86 s` (`0.99×`) | `16.45 dB` | `0.6765` | `0.2769` | `16.12 dB` | `0.2583` |
| **`mckp_ep_v2_bpp4` (Activation `rel_l2_sq`, exact byte-match)** | **`2.884 GiB`** | **`5.06 GiB`** | `174.76 s` (`0.99×`) | **`17.82 dB` (`+1.37`)** | **`0.7205` (`+0.044`)** | **`0.2387` (`-0.038`)** | **`16.71 dB` (`+0.59`)** | **`0.2414` (`-0.017`)** |
| `mckp_ep_v3_bpp4` (*Ablation: unnormalized `centered_energy`*) | `2.884 GiB` | `5.07 GiB` | `174.77 s` (`0.99×`) | `14.42 dB` | `0.5861` | `0.3888` | `13.98 dB` | `0.3721` |
| `uniform_ep_bpp6p0` (Upstream 6-bpp) | `4.340 GiB` | `6.52 GiB` | `175.01 s` (`0.99×`) | `22.72 dB` | `0.8338` | `0.1298` | `21.47 dB` | `0.1264` |
| `mckp_ep_v3_bpp6` (*Ablation: unnormalized `centered_energy`*) | `4.339 GiB` | `6.52 GiB` | `174.50 s` (`0.99×`) | `15.19 dB` | `0.6262` | `0.3488` | `15.10 dB` | `0.3207` |
| **`uniform_convrot_int8_w8a8` (Ours, W8A8)** | **`5.740 GiB`** | `7.90 GiB` | **`66.90 s` (`2.58×`)** | **`25.59 dB`** | **`0.8896`** | **`0.0786`** | **`24.92 dB`** | **`0.0671`** |
| `uniform_convrot_int8_vpar` (*Ablation: 96-tok per-channel `alpha`*) | `5.740 GiB` | `7.90 GiB` | `66.91 s` (`2.58×`) | `20.03 dB` | `0.7613` | `0.2038` | `19.71 dB` | `0.1672` |

### Key Scientific & Ablation Discoveries from Milestone A
1. **5-Prompt Generalization Confirmed**: At `2.88 GiB` (4-bpp), activation-aware `mckp_ep_v2_bpp4` beats upstream uniform 4-bpp across **every single full-image and local-ROI metric** (`+1.37 dB` Full PSNR, `+0.044` SSIM, `-0.038` LPIPS, portrait `17.58 → 23.80 dB`, Chinese street `16.04 → 18.44 dB`).
2. **`ConvRot INT8 W8A8` Dominates Both Speed & Quality**: `2.58×` pure DiT speedup (`172.76s → 66.90s`), `25.59 dB` Full PSNR / `0.0786` LPIPS / `0.0671` Local-ROI LPIPS (portrait `32.38 dB / 0.0230 LPIPS`) while running natively on `sm_75` where upstream `entropack_lossy_quant_int8` crashes.
3. **Critical Negative-Result Ablation #1 (RMSNorm Scale-Invariance)**: Raw unnormalized `centered_energy` severely regressed (`17.82 → 14.42 dB` at 4bpp; `22.72 → 15.19 dB` at 6bpp) because `ZImageDiT` applies **RMSNorm** across layers — unnormalized variance energy over-allocated bits to high-magnitude wide FFN layers while starving `to_q/to_k/to_v/to_out` down to 3-bpp (187 layers at 3-bpp!). Under RMSNorm, **scale-normalized centered relative error** (`||v_c||² / ||d_c||²`) is mathematically required.
4. **Critical Negative-Result Ablation #2 (Per-Channel Gain Overfitting)**: Fitting 3,840–10,240 independent per-channel `alpha_j` scalars + bias shifts on only `T=96` early-step calibration tokens reduced calibration error by `15.05%` yet degraded full 8-step inference by `-5.56 dB` (`25.59 → 20.03 dB`), proving that per-channel post-hoc gain fitting overfits small early-step calibration sets.

---

## Milestone B: Online Rotation-Space LoRA Contract + Pre-Quantized 8GB Checkpoint

Setup: Deterministic rank-16 diffusion LoRA targeting 136 attention projections on `Z-Image-Turbo`, evaluated on `p01`–`p03` (`1024×1024`, 8 steps) against `BF16 + LoRA` golden.

| Method | Peak VRAM | LoRA Switch Overhead | Mean DiT Time | Mean PSNR ↑ | Mean SSIM ↑ | Mean LPIPS ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `bf16_plus_lora` (Golden) | `13.11 GiB` | — | `172.54 s` | Ref | Ref | Ref |
| `convrot_int8_merge_requant` (Dequant → Merge → Requant) | `7.40 GiB` (+11.5 GiB spike) | `11.314 s` | `66.86 s` | `24.33 dB` | `0.9030` | `0.0710` |
| **`convrot_int8_online_lora` (Ours, Zero Base Dequant)** | **`7.43 GiB` (no BF16 spike)** | **`0.159 s` (`71.1×` faster!)** | **`67.90 s` (`2.54×` vs BF16)** | **`23.28 dB`** | **`0.8908`** | **`0.0774`** |

- **Pre-Quantized 8GB-Friendly Checkpoint Verified**: Exported `z_image_turbo_mckp_6bpp.safetensors` (`4.3402 GiB`, `3 BF16 + 62 ep_bpp8p0 + 188 ep_bpp6p0 + 23 ep_bpp4p0`, fits inside 8GB RTX 4070 `5.4 GiB` resident red line) and verified full reload + inference round-trip on `p01`.

---

## Milestone C: Cross-Modal Video DiT Generalization (`Wan2.1-T2V-1.3B`)

Setup: `480×832`, 17 frames, 20 steps, 2 motion prompts (`v01_cat_garden`, `v02_ocean_lighthouse`), UMT5-XXL embeddings pre-cached on CPU.

| Configuration | DiT Storage | Mean DiT Time (Speedup) | Mean Frame PSNR ↑ | Mean Frame SSIM ↑ | Temporal Diff MAE ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `wan_bf16_golden` | `2.643 GiB` | `409.65 s` (`1.00×`) | Ref | Ref | Ref |
| **`wan_convrot_int8_w8a8` (Ours, W8A8)** | **`1.325 GiB` (`50.1%`)** | **`325.68 s` (`1.26×`)** | **`28.47 dB`** (`cat 30.15 / ocean 26.78`) | **`0.8837`** (`cat 0.9551`) | **`0.340`** |
| `wan_mckp_v3_60pct` (`120 BF16 + 186 ConvRot INT8`) | `1.585 GiB` (`60.0%`) | **`310.75 s` (`1.32×`)** | `24.94 dB` | `0.8235` | `0.410` |

- **Cross-Modal Proof**: `ConvRot INT8 W8A8` transfers out-of-the-box to 3D spatiotemporal Video DiT (`Wan2.1-T2V-1.3B`), cutting model footprint in half (`2.64 → 1.33 GiB`), speeding up pure DiT denoising by **`1.26×`**, and achieving **`28.47 dB` mean frame PSNR (`30.15 dB / 0.9551 SSIM` on `v01_cat_garden`)**!
- **Next Code Fix Identified**: `WanModel` names attention output projections `.self_attn.o` (and `.cross_attn.o`), which needs adding to `classify_dit_layer_role` in `comm_flow_probe.py` to unlock the dynamic communication-quiet block skip telemetry on `Wan2.1`.
