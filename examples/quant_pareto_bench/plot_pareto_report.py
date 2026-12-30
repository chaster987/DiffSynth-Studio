"""Generate publication-grade Pareto frontier SVGs, Markdown tables, and visual crop comparisons.

Consumes one or more `pareto_results_<device>.json` files produced by `run_pareto_bench.py`
and outputs:
  1. `pareto_frontier.svg` (zero-dependency vector plot with RTX 4070 12GB VRAM cliff marker)
  2. `pareto_table.md` (four-element summary table ready for GitHub README & ModelScope report)
  3. `visual_compare_<prompt_id>.png` (same-seed side-by-side comparison strip when images exist)

Example:
    python examples/quant_pareto_bench/plot_pareto_report.py \
        --inputs outputs/pareto_z_image_turbo/pareto_results_xpu.json \
        --out_dir outputs/pareto_z_image_turbo/report
"""

from __future__ import annotations

import argparse, json
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw


_SERIES_STYLE: dict[str, tuple[str, str, str]] = {
    "mckp_activation": ("#086155", "Exact MCKP (Activation-Aware)", ""),
    "mckp_weight_only": ("#3c6184", "Exact MCKP (Weight-Only)", "5 3"),
    "uniform": ("#aa431d", "Uniform Quantization", "2 2"),
}


def _load_reports(paths: list[str]) -> list[tuple[Path, dict[str, Any]]]:
    loaded = []
    for p in paths:
        path = Path(p)
        with open(path, "r", encoding="utf-8") as f:
            loaded.append((path, json.load(f)))
    return loaded


def _render_pareto_svg(report: dict[str, Any], out_svg: Path) -> None:
    rows = [r for r in report.get("results", []) if r.get("mean_psnr_db") is not None and r.get("dit_gib") is not None]
    if not rows:
        return

    w, h = 760, 400
    pad_l, pad_r, pad_t, pad_b = 72, 28, 44, 62
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    xs = [r["dit_gib"] for r in rows]
    ys = [r["mean_psnr_db"] for r in rows]
    x_min = max(0.0, min(xs) - 0.8)
    x_max = max(max(xs) + 0.8, 12.4)
    y_min = max(0.0, min(ys) - 2.0)
    y_max = max(ys) + 2.0

    def sx(v: float) -> float:
        return pad_l + (v - x_min) / max(x_max - x_min, 1e-6) * plot_w

    def sy(v: float) -> float:
        return pad_t + plot_h - (v - y_min) / max(y_max - y_min, 1e-6) * plot_h

    hw = report.get("hardware", {})
    gpu_name = hw.get("gpu_name", hw.get("device", "Unknown"))
    model_name = report.get("model", "Z-Image-Turbo")

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{pad_l}" y="26" font-family="Segoe UI, sans-serif" font-size="15" font-weight="700" fill="#132841">'
        f'Pareto Frontier: {model_name} on {gpu_name}</text>',
    ]

    # Grid lines
    for k in range(5):
        yv = y_min + (y_max - y_min) * k / 4.0
        yy = sy(yv)
        parts.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{w - pad_r}" y2="{yy:.1f}" stroke="#e3ecef" stroke-width="1"/>')
        parts.append(f'<text x="{pad_l - 8}" y="{yy + 4:.1f}" text-anchor="end" font-family="Consolas, monospace" font-size="11" fill="#59697b">{yv:.1f}</text>')

    for k in range(6):
        xv = x_min + (x_max - x_min) * k / 5.0
        xx = sx(xv)
        parts.append(f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{pad_t + plot_h}" stroke="#edf3f5" stroke-width="1"/>')
        parts.append(f'<text x="{xx:.1f}" y="{pad_t + plot_h + 18}" text-anchor="middle" font-family="Consolas, monospace" font-size="11" fill="#59697b">{xv:.1f}</text>')

    # RTX 4070 12GB VRAM cliff marker
    if x_min <= 12.0 <= x_max:
        x12 = sx(12.0)
        parts.append(f'<line x1="{x12:.1f}" y1="{pad_t}" x2="{x12:.1f}" y2="{pad_t + plot_h}" stroke="#aa431d" stroke-width="1.5" stroke-dasharray="5 4"/>')
        parts.append(f'<text x="{x12 - 6:.1f}" y="{pad_t + 16}" text-anchor="end" font-family="Segoe UI, sans-serif" font-size="11" font-weight="600" fill="#aa431d">RTX 4070 12 GiB Wall</text>')

    # Plot series
    by_kind: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_kind.setdefault(r.get("kind", "uniform"), []).append(r)

    for kind, items in by_kind.items():
        color, _label, dash = _SERIES_STYLE.get(kind, ("#59697b", kind, ""))
        items_sorted = sorted(items, key=lambda r: r["dit_gib"])
        if len(items_sorted) >= 2 and kind != "uniform":
            pts = " ".join(f"{sx(r['dit_gib']):.1f},{sy(r['mean_psnr_db']):.1f}" for r in items_sorted)
            dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
            sw = "2.6" if kind == "mckp_activation" else "1.9"
            parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="{sw}"{dash_attr} points="{pts}"/>')
        for r in items_sorted:
            cx, cy = sx(r["dit_gib"]), sy(r["mean_psnr_db"])
            rad = "5.2" if kind == "mckp_activation" else "4.4"
            parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{rad}" fill="{color}" stroke="#ffffff" stroke-width="1.4"/>')
            parts.append(
                f'<text x="{cx + 7:.1f}" y="{cy - 6:.1f}" font-family="Consolas, monospace" font-size="10" fill="{color}">'
                f'{r["label"]} ({r["mean_psnr_db"]:.1f}dB)</text>'
            )

    # Axes labels and legend
    parts.append(f'<text x="{pad_l + plot_w / 2:.1f}" y="{h - 14}" text-anchor="middle" font-family="Segoe UI, sans-serif" font-size="12" fill="#132841">DiT Storage Footprint (GiB, exact safetensors bytes)</text>')
    parts.append(f'<text x="20" y="{pad_t + plot_h / 2:.1f}" text-anchor="middle" font-family="Segoe UI, sans-serif" font-size="12" fill="#132841" transform="rotate(-90 20 {pad_t + plot_h / 2:.1f})">Same-Seed PSNR vs BF16 (dB) ↑</text>')

    lx = pad_l
    for kind, (color, label, _dash) in _SERIES_STYLE.items():
        if kind in by_kind:
            parts.append(f'<circle cx="{lx + 5}" cy="{h - 36}" r="4.5" fill="{color}"/>')
            parts.append(f'<text x="{lx + 14}" y="{h - 32}" font-family="Segoe UI, sans-serif" font-size="11.5" fill="#354e66">{label}</text>')
            lx += 205

    parts.append("</svg>")
    out_svg.write_text("\n".join(parts) + "\n", encoding="utf-8")


def _write_markdown_table(reports: list[tuple[Path, dict[str, Any]]], out_md: Path) -> None:
    lines = ["# Pareto Quantization Benchmark Summary", ""]
    for _path, rep in reports:
        hw = rep.get("hardware", {})
        gpu = hw.get("gpu_name", hw.get("device", "unknown"))
        lines.append(f"## {rep.get('model', 'Model')} on `{gpu}` (`{hw.get('torch_version', '')}`)")
        lines.append("")
        lines.append("| Config | Kind | DiT Size (GiB) | Median Latency (s) | P90 (s) | PSNR vs BF16 (dB) | SSIM | Peak Device Mem (GiB) | MCKP Solve (ms) |")
        lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for r in rep.get("results", []):
            mem = r.get("memory", {})
            peak_dev = mem.get("max_memory_allocated_gib", mem.get("xpu_max_allocated_gib", "-"))
            psnr = f"{r['mean_psnr_db']:.2f}" if r.get("mean_psnr_db") is not None else "ref"
            ssim = f"{r['mean_ssim']:.4f}" if r.get("mean_ssim") is not None else "ref"
            solve = f"{r['solve_time_ms']:.2f}" if r.get("solve_time_ms") is not None else "-"
            lines.append(
                f"| `{r['label']}` | {r.get('kind', 'golden')} | {r.get('dit_gib', 0):.3f} | "
                f"{r['median_s']:.3f} | {r['p90_s']:.3f} | {psnr} | {ssim} | {peak_dev} | {solve} |"
            )
        lines.append("")
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _make_visual_strip(base_dir: Path, report: dict[str, Any], prompt_id: str, out_png: Path) -> None:
    labels = ["bf16_golden"]
    uniforms = [r["label"] for r in report.get("results", []) if r.get("kind") == "uniform" and "int4" in r["label"]]
    mckps = [r["label"] for r in report.get("results", []) if r.get("kind") == "mckp_activation"]
    if uniforms:
        labels.append(uniforms[0])
    if mckps:
        labels.append(mckps[min(1, len(mckps) - 1)])

    by_label = {r["label"]: r for r in report.get("results", [])}
    imgs = []
    for lb in labels:
        img_path = base_dir / "images" / lb / f"{prompt_id}.png"
        if img_path.exists():
            imgs.append((lb, Image.open(img_path).convert("RGB")))
    if len(imgs) < 2:
        return

    tile_w, tile_h, hdr = 512, 512, 42
    canvas = Image.new("RGB", (tile_w * len(imgs), tile_h + hdr), (18, 41, 68))
    draw = ImageDraw.Draw(canvas)
    for idx, (lb, im) in enumerate(imgs):
        resized = im.resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        canvas.paste(resized, (idx * tile_w, hdr))
        r = by_label.get(lb, {})
        psnr = f"{r['mean_psnr_db']:.2f}dB" if r.get("mean_psnr_db") is not None else "BF16 Ref"
        title = f"{lb} | {r.get('dit_gib', 0):.2f} GiB | {psnr}"
        draw.text((idx * tile_w + 14, 12), title, fill=(235, 245, 250))
    canvas.save(out_png)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Pareto frontier and build Markdown report")
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--prompt_id", default="p01_bilingual_poster")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    reports = _load_reports(args.inputs)
    _write_markdown_table(reports, out_dir / "pareto_table.md")
    for path, rep in reports:
        dev = rep.get("hardware", {}).get("device", "dev")
        _render_pareto_svg(rep, out_dir / f"pareto_frontier_{dev}.svg")
        _make_visual_strip(path.parent, rep, args.prompt_id, out_dir / f"visual_compare_{dev}_{args.prompt_id}.png")
    print(f"[OK] Report artifacts written to {out_dir}")


if __name__ == "__main__":
    main()
