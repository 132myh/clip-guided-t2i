"""Generate 300 DPI publication figures, visual grids, and summary statistics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
SUMMARY_PATH = RESULTS_DIR / "summary_stats.json"

# Clean academic typography (works across Windows, Linux/Colab, and Overleaf)
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
        "mathtext.fontset": "stix",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 300,
        "savefig.dpi": 300,
    }
)

# Colorblind-safe Okabe-Ito inspired palette
PALETTE = {
    "blue": "#1f5a8a",
    "teal": "#1b8a78",
    "orange": "#d96b27",
    "purple": "#6d4c9c",
    "red": "#b83227",
    "gray": "#5f6773",
    "gold": "#c9971a",
}


def _load_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _stats(vals: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(list(vals), dtype=np.float64)
    if arr.size == 0:
        return {"n": 0, "mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    return {
        "n": int(arr.size),
        "mean": round(float(arr.mean()), 3),
        "std": round(float(arr.std(ddof=1)) if arr.size > 1 else 0.0, 3),
        "min": round(float(arr.min()), 3),
        "max": round(float(arr.max()), 3),
    }


def _make_labeled_grid(
    cells: List[Tuple[str, Path]],
    cols: int,
    cell_size: Tuple[int, int] = (288, 288),
    row_labels: Optional[List[str]] = None,
    out_path: Path = Path("out.jpg"),
) -> bool:
    """Assemble existing image files into a crisp JPEG grid; returns False if any missing."""
    if not cells or not all(p.exists() for _, p in cells):
        return False

    rows = (len(cells) + cols - 1) // cols
    w, h = cell_size
    pad = 12
    hdr = 30
    left_margin = 140 if row_labels else pad

    canvas_w = left_margin + cols * w + cols * pad
    canvas_h = pad + rows * (h + hdr + pad)
    canvas = Image.new("RGB", (canvas_w, canvas_h), (252, 252, 254))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    if row_labels:
        for r_idx, r_label in enumerate(row_labels[:rows]):
            y_mid = pad + r_idx * (h + hdr + pad) + hdr + h // 2 - 12
            draw.text((14, y_mid), r_label, fill=(30, 34, 42), font=font)

    for idx, (caption, img_path) in enumerate(cells):
        r_idx, c_idx = divmod(idx, cols)
        x0 = left_margin + c_idx * (w + pad)
        y0 = pad + r_idx * (h + hdr + pad)
        draw.text((x0 + 2, y0 + 8), caption[:42], fill=(25, 28, 35), font=font)
        im = Image.open(img_path).convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
        canvas.paste(im, (x0, y0 + hdr))
        draw.rectangle([x0, y0 + hdr, x0 + w - 1, y0 + hdr + h - 1], outline=(205, 210, 220), width=1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="JPEG", quality=88, optimize=True)
    return True


def plot_loss_ablation(data: Dict[str, Any]) -> Dict[str, Any]:
    order = ["cosine", "spherical", "spherical_cutouts_tv", "multi_clip"]
    labels = ["Cosine\n(1 view)", "Spherical\n(1 view)", "Spherical +\nCutouts + TV", "Multi-CLIP +\nCutouts + TV"]
    colors = [PALETTE["gray"], PALETTE["orange"], PALETTE["blue"], PALETTE["teal"]]

    summary: Dict[str, Any] = {}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3), constrained_layout=True)

    # Panel (a): 200-step loss convergence
    for lt, lbl, col in zip(order, ["Cosine", "Spherical", "Spherical+Cutouts+TV", "Multi-CLIP+Cutouts+TV"], colors):
        recs = [v for v in data.values() if v.get("loss_type") == lt]
        curves = np.asarray([r["loss_curve"] for r in recs if r.get("loss_curve")], dtype=np.float64)
        steps = np.arange(1, curves.shape[1] + 1)
        mean_c = curves.mean(axis=0)
        std_c = curves.std(axis=0)
        ax1.plot(steps, mean_c, label=lbl, color=col, linewidth=2.0)
        ax1.fill_between(steps, mean_c - std_c, mean_c + std_c, color=col, alpha=0.14)

        summary[lt] = {
            "clip_score": _stats([r["clip_score"] for r in recs]),
            "aesthetic_score": _stats([r["aesthetic_score"] for r in recs]),
            "latency_sec": _stats([r["latency_sec"] for r in recs]),
            "peak_vram_gb": _stats([r["peak_vram_gb"] for r in recs]),
            "final_loss": _stats([r["loss_curve"][-1] for r in recs if r.get("loss_curve")]),
        }

    ax1.set_title("(a) VQGAN+CLIP Optimization Loss Convergence (200 Steps)", fontsize=10.5, fontweight="bold", pad=8)
    ax1.set_xlabel("Optimization Step", fontsize=9.5)
    ax1.set_ylabel("CLIP Alignment + Regularization Loss", fontsize=9.5)
    ax1.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=8.2, loc="upper right")

    # Panel (b): Independent ViT-L/14 CLIPScore & LAION Aesthetic
    x = np.arange(len(order))
    width = 0.36
    clip_means = [summary[k]["clip_score"]["mean"] for k in order]
    clip_stds = [summary[k]["clip_score"]["std"] for k in order]
    aes_means = [summary[k]["aesthetic_score"]["mean"] for k in order]
    aes_stds = [summary[k]["aesthetic_score"]["std"] for k in order]

    bars1 = ax2.bar(x - width / 2, clip_means, width, yerr=clip_stds, capsize=3, error_kw=dict(ecolor="#222222", elinewidth=1.0, alpha=0.55), color=PALETTE["blue"], alpha=0.9, label="CLIPScore (ViT-L/14)")
    ax2.set_ylabel("Independent CLIPScore (ViT-L/14)", fontsize=9.5, color=PALETTE["blue"])
    ax2.set_ylim(0, 96)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_title("(b) Alignment vs. Aesthetic Quality by Loss Strategy", fontsize=10.5, fontweight="bold", pad=8)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.grid(False)
    bars2 = ax2_r.bar(x + width / 2, aes_means, width, yerr=aes_stds, capsize=3, error_kw=dict(ecolor="#222222", elinewidth=1.0, alpha=0.55), color=PALETTE["teal"], alpha=0.9, label="LAION Aesthetic (1–10)")
    ax2_r.set_ylabel("LAION Aesthetic Score (1–10)", fontsize=9.5, color=PALETTE["teal"])
    ax2_r.set_ylim(0, 7.6)

    for idx_b, b in enumerate(bars1):
        top = b.get_height() + clip_stds[idx_b] + 1.5
        ax2.text(b.get_x() + b.get_width() / 2, top, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=7.8, color=PALETTE["blue"], fontweight="bold")
    for idx_b, b in enumerate(bars2):
        top = b.get_height() + aes_stds[idx_b] + 0.14
        ax2_r.text(b.get_x() + b.get_width() / 2, top, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=7.8, color=PALETTE["teal"], fontweight="bold")

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.0, frameon=True, facecolor="white")

    fig.savefig(FIGURES_DIR / "fig5_1_loss_ablation_curves.png", bbox_inches="tight")
    plt.close(fig)

    # Optional visual grid if raw PNGs are present locally
    raw_dir = RESULTS_DIR / "loss_ablation"
    cells: List[Tuple[str, Path]] = []
    for pid in ("P06", "P16"):
        for lt, short_l in zip(order, ("Cosine", "Spherical", "Sph+Cut+TV", "Multi-CLIP")):
            cells.append((f"{pid} | {short_l}", raw_dir / f"{pid}_{lt}.png"))
    # Add optimization snapshots row on P06_multi_clip if available
    snaps = [(f"Step {s}", raw_dir / f"P06_multi_clip_step{s:03d}.png") for s in (1, 50, 100, 150, 200)]
    _make_labeled_grid(cells, cols=4, cell_size=(256, 256), out_path=FIGURES_DIR / "fig5_2_loss_ablation_grid.jpg")
    if all(p.exists() for _, p in snaps):
        _make_labeled_grid(snaps, cols=5, cell_size=(224, 224), out_path=FIGURES_DIR / "fig5_2b_vqgan_emergence.jpg")

    return summary


def plot_prompt_ablation(data: Dict[str, Any]) -> Dict[str, Any]:
    strategies = ["raw", "enhanced", "negative", "enhanced_negative"]
    labels = ["Raw Short\nPrompt", "Style\nEnhanced", "Negative\nPrompting", "Enhanced +\nNegative"]
    summary: Dict[str, Any] = {}

    for st in strategies:
        recs = [v for v in data.values() if v.get("strategy") == st]
        summary[st] = {
            "clip_score": _stats([r["clip_score"] for r in recs]),
            "aesthetic_score": _stats([r["aesthetic_score"] for r in recs]),
            "latency_sec": _stats([r["latency_sec"] for r in recs]),
        }

    fig, ax1 = plt.subplots(figsize=(7.6, 4.2), constrained_layout=True)
    x = np.arange(len(strategies))
    width = 0.35
    c_means = [summary[s]["clip_score"]["mean"] for s in strategies]
    c_stds = [summary[s]["clip_score"]["std"] for s in strategies]
    a_means = [summary[s]["aesthetic_score"]["mean"] for s in strategies]
    a_stds = [summary[s]["aesthetic_score"]["std"] for s in strategies]

    b1 = ax1.bar(x - width / 2, c_means, width, yerr=c_stds, capsize=3, error_kw=dict(ecolor="#222222", elinewidth=1.0, alpha=0.5), color=PALETTE["blue"], label="CLIPScore (ViT-L/14)")
    ax1.set_ylim(45, 76)
    ax1.set_ylabel("Independent CLIPScore (ViT-L/14)", fontsize=9.5, color=PALETTE["blue"])
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_title("Impact of Prompt Optimization Strategies (SD v1.5, n=6)", fontsize=10.5, fontweight="bold", pad=8)

    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)
    b2 = ax2.bar(x + width / 2, a_means, width, yerr=a_stds, capsize=3, error_kw=dict(ecolor="#222222", elinewidth=1.0, alpha=0.5), color=PALETTE["orange"], label="LAION Aesthetic (1–10)")
    ax2.set_ylim(5.0, 7.2)
    ax2.set_ylabel("LAION Aesthetic Score (1–10)", fontsize=9.5, color=PALETTE["orange"])

    for idx_b, b in enumerate(b1):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + c_stds[idx_b] + 0.6, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=8, color=PALETTE["blue"], fontweight="bold")
    for idx_b, b in enumerate(b2):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + a_stds[idx_b] + 0.05, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=8, color=PALETTE["orange"], fontweight="bold")

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.2, frameon=True, facecolor="white")

    fig.savefig(FIGURES_DIR / "fig5_3_prompt_ablation_chart.png", bbox_inches="tight")
    plt.close(fig)

    raw_dir = RESULTS_DIR / "prompt_ablation"
    cells = [(f"{pid} | {st}", raw_dir / f"{pid}_{st}.png") for pid in ("P01", "P07") for st in strategies]
    _make_labeled_grid(cells, cols=4, cell_size=(256, 256), out_path=FIGURES_DIR / "fig5_4_prompt_ablation_grid.jpg")
    return summary


def plot_guidance_sweep(data: Dict[str, Any]) -> Dict[str, Any]:
    summary: Dict[str, Any] = {"LatentDiffusion": {}, "CLIPGuidedDDIM": {}}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2), constrained_layout=True)

    for model_key, ax, title, xlabel, xticks in (
        ("LatentDiffusion", ax1, "(a) Latent Diffusion CFG Scale Sweep", "Classifier-Free Guidance Scale (w)", [1.0, 3.0, 7.5, 15.0, 25.0]),
        ("CLIPGuidedDDIM", ax2, "(b) CLIP-Guided DDIM Explicit Gradient Sweep", "CLIP Gradient Guidance Scale ($\\gamma$)", [0.0, 4.0, 12.0, 28.0, 60.0]),
    ):
        scales = sorted({v["scale"] for v in data.values() if v.get("model") == model_key})
        c_means, c_stds, a_means, a_stds = [], [], [], []
        for sc in scales:
            recs = [v for v in data.values() if v.get("model") == model_key and v.get("scale") == sc]
            cs = _stats([r["clip_score"] for r in recs])
            aes = _stats([r["aesthetic_score"] for r in recs])
            summary[model_key][str(sc)] = {"clip_score": cs, "aesthetic_score": aes}
            c_means.append(cs["mean"])
            c_stds.append(cs["std"])
            a_means.append(aes["mean"])
            a_stds.append(aes["std"])

        x_pos = np.arange(len(scales))
        c_arr, cs_arr = np.asarray(c_means), np.asarray(c_stds)
        a_arr, as_arr = np.asarray(a_means), np.asarray(a_stds)

        l1, = ax.plot(x_pos, c_arr, marker="o", linewidth=2.2, color=PALETTE["blue"], label="CLIPScore (ViT-L/14)")
        ax.fill_between(x_pos, c_arr - 0.5 * cs_arr, c_arr + 0.5 * cs_arr, color=PALETTE["blue"], alpha=0.10)
        ax.set_xticks(x_pos)
        ax.set_xticklabels([str(s) for s in scales], fontsize=9)
        ax.set_xlabel(xlabel, fontsize=9.5)
        ax.set_ylabel("Independent CLIPScore (ViT-L/14)", fontsize=9.5, color=PALETTE["blue"])
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)

        ax_r = ax.twinx()
        ax_r.spines["top"].set_visible(False)
        ax_r.grid(False)
        l2, = ax_r.plot(x_pos, a_arr, marker="s", linestyle="--", linewidth=2.1, color=PALETTE["red"], label="LAION Aesthetic")
        ax_r.fill_between(x_pos, a_arr - 0.5 * as_arr, a_arr + 0.5 * as_arr, color=PALETTE["red"], alpha=0.08)
        ax_r.set_ylabel("LAION Aesthetic Score (1–10)", fontsize=9.5, color=PALETTE["red"])

        if model_key == "CLIPGuidedDDIM":
            ax.set_ylim(54, 66)
            ax_r.set_ylim(5.1, 6.1)
            ax_r.annotate("Sweet Spot\n($\\gamma=28$, Aes 5.73)", xy=(3, a_means[3]), xytext=(1.65, 5.93),
                          arrowprops=dict(arrowstyle="->", color=PALETTE["red"], lw=1.2),
                          fontsize=8.2, color=PALETTE["red"], fontweight="bold")
        else:
            ax.set_ylim(45, 72)
            ax_r.set_ylim(4.4, 6.7)

        ax.legend([l1, l2], ["CLIPScore (ViT-L/14)", "LAION Aesthetic (1–10)"], loc="lower right", fontsize=8.0, frameon=True, facecolor="white")

    fig.savefig(FIGURES_DIR / "fig5_5_guidance_pareto.png", bbox_inches="tight")
    plt.close(fig)

    raw_dir = RESULTS_DIR / "guidance_sweep"
    cells = [(f"CFG={sc}", raw_dir / f"ldm_P02_cfg{sc}.png") for sc in (1.0, 3.0, 7.5, 15.0, 25.0)]
    cells += [(f"CLIP g={sc}", raw_dir / f"ddim_P02_clip{sc}.png") for sc in (0.0, 4.0, 12.0, 28.0, 60.0)]
    _make_labeled_grid(cells, cols=5, cell_size=(224, 224), row_labels=["SD v1.5\n(CFG)", "CLIP-DDIM\n(Gamma)"], out_path=FIGURES_DIR / "fig5_6_guidance_sweep_grid.jpg")
    return summary


def plot_cross_model(data: Dict[str, Any]) -> Dict[str, Any]:
    has_sdxl = any(v.get("model") == "SDXL-Turbo (ADD)" for v in data.values())
    has_pick = any("pick_score" in v for v in data.values())

    main_models = [
        ("VQGAN+CLIP", "VQGAN+CLIP", PALETTE["orange"]),
        ("CLIP-Guided DDIM (hybrid)", "CLIP-DDIM (hybrid)", PALETTE["teal"]),
        ("Latent Diffusion (SD v1.5 + PromptOpt)", "SD v1.5 + PromptOpt", PALETTE["blue"]),
    ]
    if has_sdxl:
        main_models.append(("SDXL-Turbo (ADD)", "SDXL-Turbo (4-step)", PALETTE["purple"]))

    all_models = [m[0] for m in main_models]
    if any(v.get("model") == "CLIP-Guided DDIM (pure_clip)" for v in data.values()):
        all_models.append("CLIP-Guided DDIM (pure_clip)")

    cats = ["photorealistic", "artistic", "spatial_composition", "abstract_surreal"]
    cat_labels = ["Photorealistic", "Artistic", "Spatial Comp.", "Abstract/Surreal"]

    summary: Dict[str, Any] = {"overall": {}, "by_category": {}}
    for m in all_models:
        recs = [v for v in data.values() if v.get("model") == m]
        entry: Dict[str, Any] = {
            "clip_score": _stats([r["clip_score"] for r in recs]),
            "aesthetic_score": _stats([r["aesthetic_score"] for r in recs]),
            "latency_sec": _stats([r["latency_sec"] for r in recs]),
            "peak_vram_gb": _stats([r["peak_vram_gb"] for r in recs]),
        }
        if has_pick:
            entry["pick_score"] = _stats([r["pick_score"] for r in recs if "pick_score" in r])
        summary["overall"][m] = entry

    for cat in cats:
        summary["by_category"][cat] = {}
        for m, _, _ in main_models:
            recs = [v for v in data.values() if v.get("model") == m and v.get("category") == cat]
            cat_entry: Dict[str, Any] = {
                "clip_score": _stats([r["clip_score"] for r in recs]),
                "aesthetic_score": _stats([r["aesthetic_score"] for r in recs]),
            }
            if has_pick:
                cat_entry["pick_score"] = _stats([r["pick_score"] for r in recs if "pick_score" in r])
            summary["by_category"][cat][m] = cat_entry

    if has_pick:
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.8, 4.9), constrained_layout=True)
    else:
        fig, (ax1, ax3) = plt.subplots(1, 2, figsize=(11.6, 4.4), constrained_layout=True)
        ax2 = None

    # Panel (a): Category-wise CLIPScore
    x = np.arange(len(cats))
    n_m = len(main_models)
    width = 0.78 / n_m
    for idx, (m_key, m_lbl, col) in enumerate(main_models):
        vals = [summary["by_category"][c][m_key]["clip_score"]["mean"] for c in cats]
        offset = (idx - (n_m - 1) / 2.0) * width
        bars = ax1.bar(x + offset, vals, width, label=m_lbl, color=col, alpha=0.92)
        for b in bars:
            ax1.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 0.5,
                f"{b.get_height():.1f}",
                ha="center",
                va="bottom",
                fontsize=6.4 if n_m >= 4 else 7.0,
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(cat_labels, fontsize=8.8)
    ax1.set_ylim(54, 86)
    ax1.set_ylabel("Independent CLIPScore (ViT-L/14)", fontsize=9.5)
    ax1.set_title("(a) Category-Wise Alignment (n=20)", fontsize=10.5, fontweight="bold", pad=8)
    ax1.legend(fontsize=7.6, loc="upper right", frameon=True, facecolor="white", ncol=1)

    # Panel (b): Overall CLIPScore vs. Human Preference (PickScore) — exposes Goodhart's Law
    if ax2 is not None:
        m_keys = [m[0] for m in main_models]
        short_lbls = [
            "VQGAN\n+CLIP",
            "CLIP-DDIM\n(hybrid)",
            "SD v1.5\n+PromptOpt",
        ]
        if has_sdxl:
            short_lbls.append("SDXL-Turbo\n(4-step)")

        xp = np.arange(len(m_keys))
        bw = 0.35
        c_means = [summary["overall"][k]["clip_score"]["mean"] for k in m_keys]
        p_means = [summary["overall"][k]["pick_score"]["mean"] for k in m_keys]

        b_clip = ax2.bar(
            xp - bw / 2, c_means, bw, color=PALETTE["blue"], alpha=0.88, label="CLIPScore (ViT-L/14)"
        )
        ax2.set_xticks(xp)
        ax2.set_xticklabels(short_lbls, fontsize=8.3)
        ax2.set_ylim(56, 78)
        ax2.set_ylabel("CLIPScore (ViT-L/14)", fontsize=9.5, color=PALETTE["blue"])
        ax2.set_title("(b) CLIP Alignment vs. PickScore", fontsize=10.5, fontweight="bold", pad=8)

        ax2_r = ax2.twinx()
        ax2_r.spines["top"].set_visible(False)
        ax2_r.grid(False)
        b_pick = ax2_r.bar(
            xp + bw / 2, p_means, bw, color=PALETTE["red"], alpha=0.88, label="PickScore (Human Pref.)"
        )
        ax2_r.set_ylim(18.0, 24.5)
        ax2_r.set_ylabel("PickScore (logit)", fontsize=9.5, color=PALETTE["red"])

        for b in b_clip:
            ax2.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 0.35,
                f"{b.get_height():.1f}",
                ha="center",
                va="bottom",
                fontsize=7.4,
                color=PALETTE["blue"],
                fontweight="bold",
            )
        for b in b_pick:
            ax2_r.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 0.1,
                f"{b.get_height():.2f}",
                ha="center",
                va="bottom",
                fontsize=7.4,
                color=PALETTE["red"],
                fontweight="bold",
            )

        h1, l1 = ax2.get_legend_handles_labels()
        h2, l2 = ax2_r.get_legend_handles_labels()
        ax2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.6, frameon=True, facecolor="white")

    # Panel (c): Efficiency-Quality Pareto scatter (PickScore if available, else CLIPScore)
    y_metric = "pick_score" if has_pick else "clip_score"
    scatter_defs = [
        ("VQGAN+CLIP", "VQGAN+CLIP", PALETTE["orange"], (0.85, -1.05 if has_pick else -5.8), "right"),
        ("CLIP-Guided DDIM (hybrid)", "CLIP-DDIM (hybrid)", PALETTE["teal"], (0.82, -1.15 if has_pick else -6.5), "right"),
        ("Latent Diffusion (SD v1.5 + PromptOpt)", "SD v1.5 + Opt", PALETTE["blue"], (1.22, -0.45 if has_pick else 1.8), "left"),
    ]
    if has_sdxl:
        scatter_defs.append(
            ("SDXL-Turbo (ADD)", "SDXL-Turbo (4-step)", PALETTE["purple"], (1.28, 0.25 if has_pick else 2.0), "left")
        )
    if "CLIP-Guided DDIM (pure_clip)" in summary["overall"]:
        scatter_defs.append(
            ("CLIP-Guided DDIM (pure_clip)", "CLIP-DDIM (pure, n=6)", PALETTE["gray"], (0.95, 0.95 if has_pick else 5.2), "center")
        )

    for m_key, lbl, col, (mx, dy), ha_align in scatter_defs:
        st = summary["overall"][m_key]
        lat = st["latency_sec"]["mean"]
        y_val = st[y_metric]["mean"]
        aes = st["aesthetic_score"]["mean"]
        vram = st["peak_vram_gb"]["max"]
        ax3.scatter(
            lat, y_val, s=max(120, vram * 85), color=col, alpha=0.88, edgecolors="#222222", linewidth=1.2, zorder=3
        )
        ax3.annotate(
            f"{lbl}\nAes: {aes:.2f} | {vram:.1f} GB",
            xy=(lat, y_val),
            xytext=(lat * mx, y_val + dy),
            ha=ha_align,
            va="center",
            arrowprops=dict(arrowstyle="-", color=col, lw=0.9, alpha=0.7),
            fontsize=7.4,
            fontweight="bold",
            color=col,
        )

    ax3.set_xscale("log")
    if has_pick:
        ax3.set_xlim(0.8, 130)
        ax3.set_ylim(15.6, 24.4)
        ax3.set_ylabel("Mean PickScore (Human Preference)", fontsize=9.5)
        ax3.set_title("(c) Human Preference–Speed–VRAM Pareto", fontsize=10.5, fontweight="bold", pad=8)
    else:
        ax3.set_xlim(4.8, 125)
        ax3.set_ylim(30, 77)
        ax3.set_ylabel("Mean Independent CLIPScore (ViT-L/14)", fontsize=9.5)
        ax3.set_title("(b) Alignment–Speed–VRAM Trade-Off", fontsize=10.5, fontweight="bold", pad=8)
    ax3.set_xlabel("Mean Latency per Image (s, log scale)", fontsize=9.5)

    fig.savefig(FIGURES_DIR / "fig5_7_cross_model_benchmark.png", bbox_inches="tight")
    plt.close(fig)

    raw_dir = RESULTS_DIR / "cross_model"
    cells: List[Tuple[str, Path]] = []
    cols = 4 if has_sdxl else 3
    for pid in ("P01", "P06", "P11", "P16"):
        cells.append((f"{pid} | VQGAN+CLIP", raw_dir / f"vqgan_{pid}.png"))
        cells.append((f"{pid} | CLIP-DDIM (hybrid)", raw_dir / f"ddim_hybrid_{pid}.png"))
        cells.append((f"{pid} | SD v1.5", raw_dir / f"ldm_{pid}.png"))
        if has_sdxl:
            cells.append((f"{pid} | SDXL-Turbo", raw_dir / f"sdxl_turbo_{pid}.png"))
    _make_labeled_grid(cells, cols=cols, cell_size=(256, 256), out_path=FIGURES_DIR / "fig5_8_cross_model_grid.jpg")
    return summary


def plot_bonus_metrics(edit_data: Dict[str, Any], sketch_data: Dict[str, Any]) -> Dict[str, Any]:
    summary: Dict[str, Any] = {"bonus_edit": {}, "bonus_sketch": {}}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2), constrained_layout=True)

    # Panel (a): Local Editing before vs after + LPIPS
    cases = sorted(edit_data.keys())
    before = [edit_data[k]["orig_clip_to_edit_prompt"] for k in cases]
    after = [edit_data[k]["edited_clip_to_edit_prompt"] for k in cases]
    lpips_vals = [edit_data[k]["unmasked_lpips"] for k in cases]
    gains = [edit_data[k]["clip_score_gain"] for k in cases]

    for k in cases:
        summary["bonus_edit"][k] = edit_data[k]
    summary["bonus_edit"]["summary"] = {
        "clip_gain": _stats(gains),
        "unmasked_lpips": _stats(lpips_vals),
        "aesthetic_score": _stats([edit_data[k]["aesthetic_score"] for k in cases]),
    }

    x = np.arange(len(cases))
    w = 0.34
    ax1.bar(x - w / 2, before, w, color=PALETTE["gray"], alpha=0.8, label="Before Edit (Orig Image)")
    b_aft = ax1.bar(x + w / 2, after, w, color=PALETTE["teal"], alpha=0.92, label="After Blended Edit")
    for idx, b in enumerate(b_aft):
        ax1.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 1.2,
            f"+{gains[idx]:.1f}\n(LPIPS {lpips_vals[idx]:.4f})",
            ha="center",
            va="bottom",
            fontsize=7.3,
            color=PALETTE["teal"],
            fontweight="bold",
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{c}\n({edit_data[c]['mask_region']})" for c in cases], fontsize=8.3)
    ax1.set_ylim(0, 82)
    ax1.set_ylabel("CLIPScore vs. Target Edit Prompt", fontsize=9.5)
    ax1.set_title("(a) Bonus I: Local Masked Editing Alignment & LPIPS", fontsize=10.5, fontweight="bold", pad=8)
    ax1.legend(fontsize=8.0, loc="upper left", frameon=True, facecolor="white")

    # Panel (b): Sketch control scale trade-off
    scales = sorted({v["control_scale"] for v in sketch_data.values()})
    c_means, c_stds, a_means, a_stds = [], [], [], []
    for sc in scales:
        recs = [v for v in sketch_data.values() if v["control_scale"] == sc]
        cs = _stats([r["clip_score"] for r in recs])
        aes = _stats([r["aesthetic_score"] for r in recs])
        summary["bonus_sketch"][str(sc)] = {"clip_score": cs, "aesthetic_score": aes}
        c_means.append(cs["mean"])
        c_stds.append(cs["std"])
        a_means.append(aes["mean"])
        a_stds.append(aes["std"])

    xp = np.arange(len(scales))
    c_arr, cs_arr = np.asarray(c_means), np.asarray(c_stds)
    a_arr, as_arr = np.asarray(a_means), np.asarray(a_stds)

    l1, = ax2.plot(xp, c_arr, marker="o", linewidth=2.2, color=PALETTE["blue"], label="CLIPScore (ViT-L/14)")
    ax2.fill_between(xp, c_arr - 0.5 * cs_arr, c_arr + 0.5 * cs_arr, color=PALETTE["blue"], alpha=0.10)
    for idx_v, val in enumerate(c_arr):
        y_off = -1.25 if idx_v == len(c_arr) - 1 else 0.7
        va_align = "top" if idx_v == len(c_arr) - 1 else "bottom"
        ax2.text(xp[idx_v] - (0.06 if idx_v == len(c_arr) - 1 else 0.0), val + y_off, f"{val:.1f}", ha="center", va=va_align, fontsize=8.0, color=PALETTE["blue"], fontweight="bold")
    ax2.set_xticks(xp)
    ax2.set_xticklabels([f"ctrl={s}" for s in scales], fontsize=9)
    ax2.set_xlabel("ControlNet-Scribble Conditioning Scale", fontsize=9.5)
    ax2.set_ylabel("Independent CLIPScore (ViT-L/14)", fontsize=9.5, color=PALETTE["blue"])
    ax2.set_ylim(60, 76)
    ax2.set_title("(b) Bonus II: Text + Sketch Conditioning Weight Sweep", fontsize=10.5, fontweight="bold", pad=8)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.grid(False)
    l2, = ax2_r.plot(xp, a_arr, marker="s", linestyle="--", linewidth=2.1, color=PALETTE["orange"], label="LAION Aesthetic")
    ax2_r.fill_between(xp, a_arr - 0.5 * as_arr, a_arr + 0.5 * as_arr, color=PALETTE["orange"], alpha=0.08)
    for idx_v, val in enumerate(a_arr):
        y_off = 0.05 if idx_v == len(a_arr) - 1 else -0.09
        va_align = "bottom" if idx_v == len(a_arr) - 1 else "top"
        ax2_r.text(xp[idx_v], val + y_off, f"{val:.2f}", ha="center", va=va_align, fontsize=8.0, color=PALETTE["orange"], fontweight="bold")
    ax2_r.set_ylabel("LAION Aesthetic Score (1–10)", fontsize=9.5, color=PALETTE["orange"])
    ax2_r.set_ylim(5.6, 6.6)
    ax2.legend([l1, l2], ["CLIPScore (ViT-L/14)", "LAION Aesthetic (1–10)"], loc="upper right", fontsize=8.0, frameon=True, facecolor="white")

    fig.savefig(FIGURES_DIR / "fig5_10b_bonus_metrics.png", bbox_inches="tight")
    plt.close(fig)

    # Optional visual grids
    edit_dir = RESULTS_DIR / "bonus_edit"
    edit_cells: List[Tuple[str, Path]] = []
    for cid in ("E01", "E02", "E03", "E04"):
        rec = edit_data.get(cid, {})
        edit_cells.append((f"{cid} | Original", edit_dir / f"{cid}_orig.png"))
        edit_cells.append((f"{cid} | Mask ({rec.get('mask_region', '')})", edit_dir / f"{cid}_mask.png"))
        edit_cells.append((f"{cid} | +{rec.get('clip_score_gain', 0):.1f} CLIP, LPIPS {rec.get('unmasked_lpips', 0):.4f}", edit_dir / f"{cid}_edited.png"))
    _make_labeled_grid(edit_cells, cols=3, cell_size=(256, 256), out_path=FIGURES_DIR / "fig5_9_bonus_edit_grid.jpg")

    sketch_dir = RESULTS_DIR / "bonus_sketch"
    sketch_cells: List[Tuple[str, Path]] = []
    for sid in ("S01", "S02", "S03", "S04"):
        sketch_cells.append((f"{sid} | Sketch", sketch_dir / f"{sid}_sketch.png"))
        for sc in (0.5, 0.9, 1.3):
            sketch_cells.append((f"{sid} | ctrl={sc}", sketch_dir / f"{sid}_ctrl{sc}.png"))
    _make_labeled_grid(sketch_cells, cols=4, cell_size=(224, 224), out_path=FIGURES_DIR / "fig5_10_bonus_sketch_grid.jpg")

    return summary


def build_debugging_comparison() -> bool:
    """Crop Before (v1) vs After (v2) tiles from smoke_test grids for Chapter 6."""
    v1_path = RESULTS_DIR / "smoke_test" / "smoke_summary_grid_v1.png"
    v2_path = RESULTS_DIR / "smoke_test" / "smoke_summary_grid_v2.png"
    if not (v1_path.exists() and v2_path.exists()):
        return False

    g1 = Image.open(v1_path).convert("RGB")
    g2 = Image.open(v2_path).convert("RGB")

    # Exact grid tile coordinates from make_comparison_grid(cols=3, cell=(384,384), pad=16, hdr=44)
    ddim_box = (816, 60, 816 + 384, 60 + 384)
    edit_box = (416, 504, 416 + 384, 504 + 384)

    tiles = [
        ("Issue 4 Before: Uncalibrated DDIM (Aes 3.51)", g1.crop(ddim_box)),
        ("Issue 4 After: Cosine-Annealed DDIM (Aes 5.49, CLIP 70.8)", g2.crop(ddim_box)),
        ("Issue 5 Before: Color Leakage (Gain -5.01)", g1.crop(edit_box)),
        ("Issue 5 After: Masked Init Reset (Gain +33.49, LPIPS 0.008)", g2.crop(edit_box)),
    ]

    w, h = 320, 320
    pad, hdr = 14, 34
    canvas = Image.new("RGB", (2 * w + 3 * pad, 2 * (h + hdr) + 3 * pad), (252, 252, 254))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    for idx, (cap, im) in enumerate(tiles):
        r, c = divmod(idx, 2)
        x0 = pad + c * (w + pad)
        y0 = pad + r * (h + hdr + pad)
        draw.text((x0 + 2, y0 + 10), cap, fill=(25, 28, 35), font=font)
        canvas.paste(im.resize((w, h), Image.Resampling.LANCZOS), (x0, y0 + hdr))
        draw.rectangle([x0, y0 + hdr, x0 + w - 1, y0 + hdr + h - 1], outline=(205, 210, 220), width=1)

    out_path = FIGURES_DIR / "fig6_1_debugging_before_after.jpg"
    canvas.save(out_path, format="JPEG", quality=90, optimize=True)
    return True


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, Any] = {}

    loss_data = _load_json(RESULTS_DIR / "loss_ablation" / "metrics.json")
    prompt_data = _load_json(RESULTS_DIR / "prompt_ablation" / "metrics.json")
    sweep_data = _load_json(RESULTS_DIR / "guidance_sweep" / "metrics.json")
    cross_data = _load_json(RESULTS_DIR / "cross_model" / "metrics.json")
    edit_data = _load_json(RESULTS_DIR / "bonus_edit" / "metrics.json")
    sketch_data = _load_json(RESULTS_DIR / "bonus_sketch" / "metrics.json")

    if loss_data:
        summary["loss_ablation"] = plot_loss_ablation(loss_data)
    if prompt_data:
        summary["prompt_ablation"] = plot_prompt_ablation(prompt_data)
    if sweep_data:
        summary["guidance_sweep"] = plot_guidance_sweep(sweep_data)
    if cross_data:
        summary["cross_model"] = plot_cross_model(cross_data)
    if edit_data and sketch_data:
        summary.update(plot_bonus_metrics(edit_data, sketch_data))

    dbg_ok = build_debugging_comparison()
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    generated = sorted(p.name for p in FIGURES_DIR.iterdir() if p.is_file())
    print(f"[generate_figures] Exported summary -> {SUMMARY_PATH}")
    print(f"[generate_figures] Debugging before/after built: {dbg_ok}")
    print(f"[generate_figures] Generated {len(generated)} figures in {FIGURES_DIR}:")
    for name in generated:
        print("  -", name)


if __name__ == "__main__":
    main()
