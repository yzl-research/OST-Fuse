import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

OI = {
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
    "black": "#111111",
    "light_blue": "#EAF3FA",
    "light_orange": "#FDF1E8",
    "light_green": "#EAF7F2",
    "light_gray": "#F4F5F7",
    "light_purple": "#F8EEF4",
}

DISPLAY_NAMES = {
    "OST_Fuse": "OST-Fuse",
    "PCA": "PCA (Transductive)",
    "PCA_Inductive": "PCA (Inductive)",
    "RobustPCA": "RobustPCA",
    "AutoEncoder": "AutoEncoder",
    "LSTMAD": "LSTMAD",
    "AnomalyTransformer": "AnomalyTrans.",
}


def apply_style():
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8.8,
            "mathtext.fontset": "stix",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 300,
        }
    )


def save_both(fig, out_dir: Path, stem: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{stem}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    plt.close(fig)


def draw_box(ax, x, y, w, h, title, body, facecolor, edgecolor, title_color="#111111", lw=1.4):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.012,rounding_size=0.018",
            facecolor=facecolor,
            edgecolor=edgecolor,
            linewidth=lw,
            zorder=3,
        )
    )
    cx = x + w / 2.0
    if body:
        ax.text(cx, y + h * 0.71, title, ha="center", va="center", fontsize=8.8, fontweight="bold", color=title_color, zorder=4)
        ax.text(cx, y + h * 0.34, body, ha="center", va="center", fontsize=7.9, color="#222222", linespacing=1.28, zorder=4)
    else:
        ax.text(cx, y + h * 0.50, title, ha="center", va="center", fontsize=8.6, fontweight="bold", color=title_color, zorder=4)


def draw_arrow(ax, start, end, color="#333333", rad=0.0, lw=1.4):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=5.5,head_width=3.2",
            color=color,
            linewidth=lw,
            zorder=5,
        )
    )


def plot_fig1_architecture(out_dir: Path):
    apply_style()
    fig, ax = plt.subplots(figsize=(13.8, 5.6))
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ax.axis("off")

    ax.add_patch(
        FancyBboxPatch(
            (0.185, 0.560), 0.485, 0.360,
            boxstyle="round,pad=0.01,rounding_size=0.02",
            facecolor="#F7FAFD", edgecolor=OI["blue"], linewidth=1.0, linestyle="--", zorder=1,
        )
    )
    ax.add_patch(
        FancyBboxPatch(
            (0.185, 0.075), 0.485, 0.385,
            boxstyle="round,pad=0.01,rounding_size=0.02",
            facecolor="#FEF9F5", edgecolor=OI["vermillion"], linewidth=1.0, linestyle="--", zorder=1,
        )
    )
    ax.text(0.428, 0.902, "Branch 1: Global Stiefel Orthogonal Subspace  ($\\mathcal{S}^\\perp$)", ha="center", va="center", fontsize=9.1, fontweight="bold", color=OI["blue"])
    ax.text(0.200, 0.440, "Branch 2: Causal Spectral-Temporal Predictor Projected to $\\mathcal{S}$", ha="left", va="center", fontsize=8.8, fontweight="bold", color=OI["vermillion"])

    draw_box(ax, 0.012, 0.36, 0.135, 0.28, "Input Window", "$W_t \\in \\mathbb{R}^{L \\times D}$\n$L = 100$ (causal pad)\nTrain-only z-score\n($X_{\\mathrm{tr}}^{(0)}$ fit)", OI["light_gray"], "#444444")
    draw_box(ax, 0.205, 0.65, 0.205, 0.21, "Global Stiefel Basis", "$U \\in \\mathrm{St}(D, r),\\; U^\\top U = I_r$\n$r = \\max(1,\\min(D-1,\\lfloor 0.25D\\rfloor))$\neigh init; trainable $\\mu$", OI["light_blue"], OI["blue"], OI["blue"])
    draw_box(ax, 0.445, 0.65, 0.205, 0.21, "Off-Manifold Residual", "$e_\\perp(t) = (I_D - U U^\\top)(x_t - \\mu)$\nStrictly lies in $\\mathcal{S}^\\perp$\nCaptures cross-channel faults", OI["light_blue"], OI["blue"], OI["blue"])
    draw_box(ax, 0.205, 0.105, 0.220, 0.295, "Causal Spectral-Temporal", "Centered $H_t = W_{t,1:L-1} - \\mu_{\\mathrm{win}}(t)$\nLeft-pad Dilated Conv ($RF=53$)\nConcat $[f_{\\mathrm{time}};\\, f_{\\mathrm{freq}}]$ (norm. rFFT)\n$\\rightarrow$ Residual $e_{\\mathrm{raw}}(t)$", OI["light_orange"], OI["vermillion"], OI["vermillion"])
    draw_box(ax, 0.455, 0.125, 0.195, 0.260, "In-Manifold Projection", "$e_\\parallel(t) = U_{\\mathrm{det}} U_{\\mathrm{det}}^\\top e_{\\mathrm{raw}}(t)$\nStop-grad $U_{\\mathrm{det}}$ preserves $U$\nStrictly lies in $\\mathcal{S}$", OI["light_orange"], OI["vermillion"], OI["vermillion"])
    draw_box(ax, 0.195, 0.486, 0.285, 0.050, "Direct Sum $\\mathbb{R}^D = \\mathcal{S} \\oplus \\mathcal{S}^\\perp$:  $\\langle e_\\perp(t), e_\\parallel(t) \\rangle \\equiv 0$", "", OI["light_purple"], OI["purple"], "#6E1E4F", lw=1.2)
    draw_box(ax, 0.692, 0.59, 0.140, 0.26, "Subspace Calibration", "Precision stream $p_\\perp(t)$\nChannel RMS ($\\ell_2$)\nTrain/Val IQR $\\rightarrow \\tilde{z}_\\perp(t)$", OI["light_green"], OI["green"], "#005F45")
    draw_box(ax, 0.692, 0.14, 0.140, 0.26, "Temporal Calibration", "Precision stream $p_\\parallel(t)$\nChannel RMS ($\\ell_2$)\nTrain/Val IQR $\\rightarrow \\tilde{z}_\\parallel(t)$", OI["light_green"], OI["green"], "#005F45")
    draw_box(ax, 0.854, 0.315, 0.134, 0.37, "Log-Energy Fusion", "Heavy-tailed damping\n(Student-$t$, $\\nu = 1$):\n\n$S_{\\mathrm{OST}}(t) =$\n$\\log(1 + \\tilde{z}_{\\perp}^{\\,2})$\n$+ \\log(1 + \\tilde{z}_{\\parallel}^{\\,2})$\n\nTail-spike resistant", "#FFF7E2", OI["orange"], "#945600", lw=1.7)

    draw_arrow(ax, (0.147, 0.56), (0.205, 0.74), OI["blue"], -0.12)
    draw_arrow(ax, (0.147, 0.44), (0.205, 0.25), OI["vermillion"], 0.12)
    draw_arrow(ax, (0.410, 0.755), (0.445, 0.755), OI["blue"])
    draw_arrow(ax, (0.425, 0.255), (0.455, 0.255), OI["vermillion"])
    draw_arrow(ax, (0.395, 0.650), (0.595, 0.385), OI["purple"], -0.18, 1.3)
    ax.text(0.555, 0.512, "$U_{\\mathrm{det}}$", ha="center", va="center", fontsize=8.2, fontweight="bold", color=OI["purple"], bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=OI["purple"], lw=0.8), zorder=6)
    draw_arrow(ax, (0.650, 0.755), (0.692, 0.720), OI["blue"])
    draw_arrow(ax, (0.650, 0.255), (0.692, 0.270), OI["vermillion"])
    draw_arrow(ax, (0.832, 0.68), (0.854, 0.56), OI["green"], -0.10)
    draw_arrow(ax, (0.832, 0.30), (0.854, 0.43), OI["green"], 0.10)

    ax.text(0.50, 0.968, "OST-Fuse Architecture: Orthogonal Subspace-Temporal Direct-Sum Decomposition with Student-t Energy Fusion", ha="center", va="center", fontsize=10.6, fontweight="bold", color=OI["black"])
    ax.text(0.50, 0.025, "Inference-time $O(D)$ channel scaling  |  Two-stage train/val IQR calibration  |  Heavy-tailed log-energy fusion ($\\nu=1$)", ha="center", va="center", fontsize=8.0, color="#555555", style="italic")
    save_both(fig, out_dir, "fig1_architecture")


def plot_fig2_sota_and_cd(final_stats: dict, summary_tables: dict, out_dir: Path):
    apply_style()
    overall = {k: v for k, v in summary_tables["overall_all20"].items() if k != "Sub_PCA"}
    ordered = sorted(overall.keys(), key=lambda m: overall[m]["vus_pr"], reverse=True)
    ranks = final_stats["friedman_nemenyi"]["vus_pr"]["avg_ranks"]
    fn = final_stats["friedman_nemenyi"]["vus_pr"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8), gridspec_kw={"width_ratios": [1.25, 1.0]})
    x = np.arange(len(ordered))
    vals = [overall[m]["vus_pr"] for m in ordered]
    colors = [OI["vermillion"] if m == "OST_Fuse" else OI["blue"] for m in ordered]
    ax1.bar(x, vals, color=colors, edgecolor="#222222", linewidth=0.6)
    ax1.set_xticks(x)
    ax1.set_xticklabels([DISPLAY_NAMES.get(m, m) for m in ordered], rotation=38, ha="right", fontsize=8)
    ax1.set_ylabel("Mean VUS-PR (All-20)")
    ax1.set_ylim(0, max(vals) * 1.15)
    ax1.set_title("(a) Mean VUS-PR across 16 Complete Models")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    for xi, vi in zip(x, vals):
        ax1.text(xi, vi + 0.01, f"{vi:.3f}", ha="center", va="bottom", fontsize=7.0, rotation=90)

    ranked = sorted(ordered, key=lambda m: ranks[m])
    y = np.arange(len(ranked))
    rk_vals = [ranks[m] for m in ranked]
    ax2.barh(y, rk_vals, color=[OI["vermillion"] if m == "OST_Fuse" else OI["sky"] for m in ranked], edgecolor="#222222", linewidth=0.6)
    ax2.axvline(rk_vals[0] + fn["nemenyi_cd_005"], color=OI["vermillion"], linestyle="--", linewidth=1.2, label=f"OST-Fuse + CD={fn['nemenyi_cd_005']:.2f}")
    ax2.invert_yaxis()
    ax2.set_yticks(y)
    ax2.set_yticklabels([DISPLAY_NAMES.get(m, m) for m in ranked], fontsize=8)
    ax2.set_xlabel("Average Friedman Rank (lower is better)")
    ax2.set_title(f"(b) Friedman Ranks ($\\chi^2_F={fn['chi2_F']:.1f}$, $p={fn['p_value']:.2e}$)")
    ax2.legend(loc="lower right", fontsize=8)
    ax2.grid(axis="x", linestyle=":", alpha=0.5)
    fig.tight_layout()
    save_both(fig, out_dir, "fig2_sota_comparison_and_cd")


def plot_fig3_ablation(summary_tables: dict, pca_fix: dict, out_dir: Path):
    apply_style()
    ab = summary_tables["ablation_summary"]
    ost_pr = ab["OST_Fuse"]["all_20"]["vus_pr"]
    items = [
        ("ab_LinearGauss", "Linear Gauss ($\\nu=\\infty$)"),
        ("ab_TemporalOnly", "Temporal Only"),
        ("ab_SubspaceOnly", "Subspace Only"),
        ("ab_NoDilation", "No Dilation (RF=13)"),
        ("ab_NoFFT", "No rFFT Branch"),
        ("ab_NoEighInit", "Random Basis Init"),
        ("ab_NoCalibration", "No 2-Stage IQR Cal."),
        ("ab_NoOrthProj", "Unprojected Temporal"),
    ]
    labels, deltas = [], []
    for k, lbl in items:
        if k == "ab_NoDilation":
            val = pca_fix["summary"]["all20"]["ab_NoDilation"]["vus_pr"]
        else:
            key = {"ab_LinearGauss": "ab_GaussianRMS", "ab_NoFFT": "ab_NoFFT_TimeOnly", "ab_NoEighInit": "ab_RandInit", "ab_NoCalibration": "ab_HomoscedasticMSE", "ab_NoOrthProj": "ab_UnprojTemporal"}.get(k, k)
            val = ab[key]["all_20"]["vus_pr"]
        labels.append(lbl)
        deltas.append(val - ost_pr)

    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    y = np.arange(len(labels))
    ax.barh(y, deltas, color=[OI["vermillion"] if d < 0 else OI["green"] for d in deltas], edgecolor="#222222", linewidth=0.6)
    ax.axvline(0.0, color="#222222", linewidth=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("$\\Delta$ Mean VUS-PR relative to Full OST-Fuse")
    ax.set_title("Single-Axis Ablation Impact on All-20 (seed=42)")
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    for yi, di in zip(y, deltas):
        ax.text(di - 0.004 if di < 0 else di + 0.004, yi, f"{di:+.4f}", va="center", ha="right" if di < 0 else "left", fontsize=8)
    fig.tight_layout()
    save_both(fig, out_dir, "fig3_ablation_delta")


def plot_fig7_cross_domain(cross_summary: dict, out_dir: Path):
    apply_style()
    models = ["OST_Fuse", "PCA", "PCA_Inductive", "AutoEncoder", "LSTMAD", "CNN", "IForest"]
    c11 = cross_summary["cross11_summary"]
    p31 = cross_summary["pooled31_summary"]
    x = np.arange(len(models))
    w = 0.36

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.4))
    for ax, metric, title in ((ax1, "vus_pr", "(a) Cross-11 & Pooled-31 VUS-PR"), (ax2, "vus_roc", "(b) Cross-11 & Pooled-31 VUS-ROC")):
        v11 = [c11[m][metric] for m in models]
        v31 = [p31[m][metric] for m in models]
        ax.bar(x - w / 2, v11, w, label="Cross-11 (Unseen Domains)", color=OI["sky"], edgecolor="#222222", linewidth=0.6)
        ax.bar(x + w / 2, v31, w, label="Pooled-31 (All 17 Domains)", color=OI["orange"], edgecolor="#222222", linewidth=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels([DISPLAY_NAMES.get(m, m) for m in models], rotation=30, ha="right", fontsize=8)
        ax.set_title(title)
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        ax.legend(fontsize=8)
    fig.tight_layout()
    save_both(fig, out_dir, "fig7_cross_domain_generalization")


def main():
    parser = argparse.ArgumentParser(description="Generate OST-Fuse publication figures from results JSON logs.")
    parser.add_argument("--results-dir", default="./results", help="Directory containing JSON result logs.")
    parser.add_argument("--out-dir", default="./figures", help="Output directory for PNG and PDF figures.")
    parser.add_argument("--fig1-only", action="store_true", help="Render only Figure 1 architecture diagram.")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    plot_fig1_architecture(out_dir)
    if args.fig1_only:
        return

    res_dir = Path(args.results_dir)
    final_stats = json.loads((res_dir / "final_stats.json").read_text(encoding="utf-8"))
    summary_tables = json.loads((res_dir / "summary_tables.json").read_text(encoding="utf-8"))
    cross_summary = json.loads((res_dir / "cross_domain_summary.json").read_text(encoding="utf-8"))
    pca_fix = json.loads((res_dir / "pca_integer_rank_and_nodilation.json").read_text(encoding="utf-8"))

    plot_fig2_sota_and_cd(final_stats, summary_tables, out_dir)
    plot_fig3_ablation(summary_tables, pca_fix, out_dir)
    plot_fig7_cross_domain(cross_summary, out_dir)
    print(f"Generated figures in {out_dir}")


if __name__ == "__main__":
    main()
