import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch

OI = {
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
    "black": "#111111",
    "dark": "#2B2B2B",
    "light_blue": "#EAF3FA",
    "light_orange": "#FDF1E8",
    "light_green": "#EAF7F2",
    "light_gray": "#F4F5F7",
    "light_purple": "#F8EEF4",
}

DISPLAY_NAMES = {
    "OST_Fuse": "OST-Fuse (Ours)",
    "PCA": "PCA (trans.)",
    "PCA_Inductive": "PCA (Inductive)",
    "CNN_ZScore": "CNN (Z-score)",
    "LSTMAD_ZScore": "LSTMAD (Z-score)",
    "CATCH": "CATCH (ICLR'25)",
    "AutoEncoder": "AutoEncoder",
    "LSTMAD": "LSTMAD",
    "CNN": "CNN",
    "IForest": "IForest",
    "OmniAnomaly": "OmniAnomaly",
    "USAD": "USAD",
    "FITS": "FITS",
    "TimesNet": "TimesNet",
    "RobustPCA": "RobustPCA",
    "KNN": "KNN",
    "TranAD": "TranAD",
    "AnomalyTransformer": "AnomalyTrans.",
}

ABLATION_LABELS = {
    "ab_UnprojTemporal": "Unprojected Temporal (no $\\mathcal{S}$)",
    "ab_SubspaceOnly": "Subspace Branch Only ($e_{\\perp}$)",
    "ab_TemporalOnly": "Temporal Branch Only ($e_{\\parallel}$)",
    "ab_GaussianRMS": "Gaussian RMS Fusion ($\\nu\\to\\infty$)",
    "ab_UnprojFusion": "Unprojected Dual Fusion",
    "ab_NoDilation": "Unit Dilation (3-Layer, RF=13)",
    "ab_PlusStaticMah_3Branch": "+ Static Mahalanobis (3-Branch)",
    "ab_RandInit": "Random Stiefel Init.",
    "ab_PlusFFT": "+ rFFT Spectral Add-on",
    "ab_PlusHeteroNLL": "+ Heteroscedastic NLL Add-on",
    "ab_NarrowConv_RF7": "2-Layer Narrow Conv (RF=7)",
    "ab_FrozenU0": "Frozen PCA Basis ($U_0$)",
    "ab_NoStopGrad": "w/o Stop-Gradient ($U$)",
    "ab_ForcedRank1": "Forced $r=1$ (no bypass)",
}


def apply_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8.8,
            "axes.titlesize": 10.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.2,
            "axes.labelweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 300,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def save_both(fig, out_dir: Path, stem: str, pad_inches: float = 0.14) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(
            out_dir / f"{stem}.{ext}",
            dpi=300,
            bbox_inches="tight",
            pad_inches=pad_inches,
            facecolor="white",
        )
    plt.close(fig)


def draw_box(
    ax, x, y, w, h, title, body, facecolor, edgecolor, title_color="#111111", lw=1.4,
    title_size=9.8, body_size=8.8,
):
    patch = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.011,rounding_size=0.018",
        facecolor=facecolor, edgecolor=edgecolor, linewidth=lw, zorder=3,
    )
    ax.add_patch(patch)
    cx = x + w / 2.0
    if body:
        ax.text(cx, y + h * 0.74, title, ha="center", va="center", fontsize=title_size, fontweight="bold", color=title_color, zorder=4)
        ax.text(cx, y + h * 0.35, body, ha="center", va="center", fontsize=body_size, color="#222222", linespacing=1.28, zorder=4)
    else:
        ax.text(cx, y + h * 0.50, title, ha="center", va="center", fontsize=title_size - 0.3, fontweight="bold", color=title_color, zorder=4)


def draw_arrow(ax, start, end, color="#333333", rad=0.0, lw=1.5):
    ax.add_patch(
        FancyArrowPatch(
            start, end, connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=5.8,head_width=3.3",
            color=color, linewidth=lw, zorder=5,
        )
    )


def find_maximal_cliques(ranks: list[float], cd: float) -> list[tuple[int, int]]:
    k = len(ranks)
    cliques: list[tuple[int, int]] = []
    for i in range(k):
        j = i
        while j + 1 < k and (ranks[j + 1] - ranks[i]) < cd:
            j += 1
        if j > i and (not cliques or j > cliques[-1][1]):
            cliques.append((i, j))
    return cliques


def _draw_cd_panel(ax, avg_ranks: dict, cd: float, title: str, left_elbow: float, right_elbow: float) -> None:
    items = sorted(avg_ranks.items(), key=lambda kv: kv[1])
    s_names = [kv[0] for kv in items]
    s_ranks = [float(kv[1]) for kv in items]
    k = len(s_names)
    dense = k > 12

    ax.set_xlim(-3.8 if dense else -1.4, k + (4.9 if dense else 3.2))
    y_axis = 0.80 if dense else 0.78
    ax.set_ylim(-0.02, 1.09)
    ax.axis("off")

    ax.plot([1, k], [y_axis, y_axis], color="#222222", linewidth=1.35, zorder=3)
    for tick in range(1, k + 1):
        ax.plot([tick, tick], [y_axis, y_axis + 0.022], color="#222222", linewidth=1.0)
        ax.text(tick, y_axis + 0.033, str(tick), ha="center", va="bottom", fontsize=7.8 if dense else 8.0, color="#222222")
    ax.text((1 + k) / 2.0, y_axis + 0.095, "Average Rank (1 = Best)", ha="center", va="bottom", fontsize=8.8, fontweight="bold")

    cd_x0, cd_y = 1.0, 0.995
    ax.plot([cd_x0, cd_x0 + cd], [cd_y, cd_y], color=OI["vermillion"], linewidth=2.2)
    ax.plot([cd_x0, cd_x0], [cd_y - 0.018, cd_y + 0.018], color=OI["vermillion"], linewidth=1.8)
    ax.plot([cd_x0 + cd, cd_x0 + cd], [cd_y - 0.018, cd_y + 0.018], color=OI["vermillion"], linewidth=1.8)
    ax.text(cd_x0 + cd / 2.0 + (0.25 if dense else 0.35), cd_y + 0.020, f"CD = {cd:.3f} (Nemenyi, $\\alpha=0.05$)", ha="center", va="bottom", fontsize=8.1, fontweight="bold", color=OI["vermillion"])

    cliques = find_maximal_cliques(s_ranks, cd)
    if cliques:
        c_top = y_axis - (0.048 if dense else 0.055)
        c_bot = 0.50 if dense else 0.56
        bar_ys = np.linspace(c_top, c_bot, len(cliques))
        for c_i, (c_y, (ci, cj)) in enumerate(zip(bar_ys, cliques)):
            # Highlight top clique containing rank-1 OST-Fuse distinctly
            is_top = (ci == 0)
            ax.plot(
                [s_ranks[ci] - 0.09, s_ranks[cj] + 0.09], [c_y, c_y],
                color=OI["vermillion"] if (dense and is_top) else "#333333",
                linewidth=2.6 if dense else 2.8, solid_capstyle="round", zorder=5,
                alpha=0.92 if is_top else 0.72,
            )

    n_left = (k + 1) // 2
    n_right = k - n_left
    y_top_lbl = 0.43 if dense else 0.50
    y_bot_lbl = 0.01 if dense else 0.06
    left_ys = np.linspace(y_top_lbl, y_bot_lbl, n_left)
    right_ys = np.linspace(y_top_lbl, y_bot_lbl, n_right)

    for idx in range(n_left):
        r_val, m_key = s_ranks[idx], s_names[idx]
        is_ours = m_key == "OST_Fuse"
        col = OI["vermillion"] if is_ours else "#333333"
        y_l = float(left_ys[idx])
        ax.plot([r_val, r_val, left_elbow], [y_axis, y_l, y_l], color=col, linewidth=1.7 if is_ours else 0.85, alpha=1.0 if is_ours else 0.72, zorder=2)
        ax.scatter([r_val], [y_axis], color=col, s=28 if is_ours else 14, zorder=4)
        ax.text(left_elbow - 0.12, y_l, f"{DISPLAY_NAMES.get(m_key, m_key)} ({r_val:.2f})", ha="right", va="center", fontsize=8.0 if dense else 7.9, fontweight="bold" if is_ours else "normal", color=col)

    for j_idx, idx in enumerate(range(k - 1, n_left - 1, -1)):
        r_val, m_key = s_ranks[idx], s_names[idx]
        y_r = float(right_ys[n_right - 1 - j_idx])
        ax.plot([r_val, r_val, right_elbow], [y_axis, y_r, y_r], color="#333333", linewidth=0.85, alpha=0.72, zorder=2)
        ax.scatter([r_val], [y_axis], color="#333333", s=14, zorder=4)
        ax.text(right_elbow + 0.12, y_r, f"({r_val:.2f}) {DISPLAY_NAMES.get(m_key, m_key)}", ha="left", va="center", fontsize=8.0 if dense else 7.9, color="#333333")

    ax.set_title(title, loc="left", pad=8)


def plot_fig1_architecture(out_dir: Path) -> None:
    apply_style()
    fig, ax = plt.subplots(figsize=(15.0, 5.4))
    ax.set_xlim(-0.01, 1.02)
    ax.set_ylim(0.02, 1.02)
    ax.axis("off")

    # Subtle shaded phase zones for crisp visual hierarchy
    ax.add_patch(FancyBboxPatch((0.165, 0.03), 0.495, 0.90, boxstyle="round,pad=0.008,rounding_size=0.018",
                                facecolor="#FAFBFC", edgecolor="#CBD5E1", linewidth=1.0, zorder=0))
    ax.add_patch(FancyBboxPatch((0.680, 0.03), 0.328, 0.90, boxstyle="round,pad=0.008,rounding_size=0.018",
                                facecolor="#F4FBF8", edgecolor="#86CBB3", linewidth=1.0, zorder=0))

    # Top stage headers
    ax.text(0.412, 0.972, "I. Orthogonal Residual Extraction  (Train: Homoscedastic MSE, FP16 AMP  |  Eval: Strict FP32)",
            ha="center", va="center", fontsize=9.6, fontweight="bold", color="#1E293B", zorder=5)
    ax.text(0.844, 0.972, "II. Calibration & Fusion  (float64, Frozen Stats)",
            ha="center", va="center", fontsize=9.6, fontweight="bold", color="#065F46", zorder=5)

    # Branch guide labels (clean, minimal)
    ax.add_patch(FancyBboxPatch((0.180, 0.565), 0.466, 0.325, boxstyle="round,pad=0.006,rounding_size=0.014",
                                facecolor="#F2F7FC", edgecolor=OI["blue"], linewidth=1.0, linestyle="--", zorder=1))
    ax.add_patch(FancyBboxPatch((0.180, 0.065), 0.466, 0.360, boxstyle="round,pad=0.006,rounding_size=0.014",
                                facecolor="#FEF6F0", edgecolor=OI["vermillion"], linewidth=1.0, linestyle="--", zorder=1))
    ax.text(0.194, 0.866, "Subspace Branch ($\\mathcal{S}^\\perp$, cross-channel deviations)",
            ha="left", va="center", fontsize=9.1, fontweight="bold", color=OI["blue"], zorder=4)
    ax.text(0.194, 0.400, "Temporal Branch ($\\mathcal{S}$, channel-independent)",
            ha="left", va="center", fontsize=9.1, fontweight="bold", color=OI["vermillion"], zorder=4)

    # Clean, well-padded nodes
    draw_box(ax, 0.006, 0.355, 0.132, 0.270, "Input Window",
             "$W_t \\in \\mathbb{R}^{L\\times D}$\n$L=100$ (causal pad)\nTrain-only z-score",
             "#F1F5F9", "#475569", "#0F172A", lw=1.2, title_size=9.8, body_size=8.6)

    draw_box(ax, 0.198, 0.602, 0.206, 0.228, "Householder Stiefel Basis",
             "$U(V) = Q_0 H(V)_{:,1:r}(-I_r)$\n$r = \\min(D{-}1,\\lfloor 0.25D\\rfloor)$\neigh init; bypass if $D{\\leq}3$",
             OI["light_blue"], OI["blue"], "#004F7C", lw=1.25, title_size=9.4, body_size=8.3)

    draw_box(ax, 0.434, 0.602, 0.196, 0.228, "Off-Manifold Residual",
             "$e_\\perp(t) = (I_D - U U^\\top)(x_t - \\mu)$\nLies strictly in $\\mathcal{S}^\\perp$\n$O(Dr)$ projection",
             OI["light_blue"], OI["blue"], "#004F7C", lw=1.25, title_size=9.4, body_size=8.3)

    draw_box(ax, 0.198, 0.100, 0.214, 0.262, "Causal Dilated Conv",
             "Window mean centering\n3x Conv1d ($k{=}5, d{=}1,3,9$)\nMLP($64{\\to}64{\\to}1$) $\\to e_{\\mathrm{raw}}(t)$",
             OI["light_orange"], OI["vermillion"], "#9A3F00", lw=1.25, title_size=9.4, body_size=8.3)

    draw_box(ax, 0.438, 0.114, 0.192, 0.234, "In-Manifold Projection",
             "$e_\\parallel(t) = U_{\\mathrm{det}} U_{\\mathrm{det}}^\\top e_{\\mathrm{raw}}(t)$\nStop-grad $U_{\\mathrm{det}}$ isolates $U$\nLies strictly in $\\mathcal{S}$",
             OI["light_orange"], OI["vermillion"], "#9A3F00", lw=1.25, title_size=9.4, body_size=8.3)

    # Central orthogonality pill
    draw_box(ax, 0.202, 0.472, 0.278, 0.058,
             "Direct Sum $\\mathbb{R}^D = \\mathcal{S} \\oplus \\mathcal{S}^\\perp$:  $\\langle e_\\perp, e_\\parallel \\rangle = 0$ (FP32)",
             "", "#F5ECF2", OI["purple"], "#6E1E4F", lw=1.15, title_size=8.6)

    # Calibration boxes
    draw_box(ax, 0.698, 0.602, 0.130, 0.228, "Subspace Calib.",
             "$|e_\\perp(t)| \\to$ ReLU\n$\\ell_2$ pool + IQR\n$\\rightarrow \\tilde{z}_\\perp(t)$",
             OI["light_green"], OI["green"], "#005F45", lw=1.25, title_size=9.4, body_size=8.4)

    draw_box(ax, 0.698, 0.114, 0.130, 0.234, "Temporal Calib.",
             "$|e_\\parallel(t)| \\to$ ReLU\n$\\ell_2$ pool + IQR\n$\\rightarrow \\tilde{z}_\\parallel(t)$",
             OI["light_green"], OI["green"], "#005F45", lw=1.25, title_size=9.4, body_size=8.4)

    # Fusion box
    draw_box(ax, 0.858, 0.282, 0.136, 0.416, "Cauchy Fusion\n($\\nu = 1$)",
             "$S_{\\mathrm{OST}}(t) =$\n$\\log(1 + \\tilde{z}_{\\perp}^{\\,2})$\n$+\\;\\log(1 + \\tilde{z}_{\\parallel}^{\\,2})$\n\nfloat64; spike-safe",
             "#FFF8E7", OI["orange"], "#8C5200", lw=1.55, title_size=9.8, body_size=8.4)

    # Clean orthogonal connectors
    draw_arrow(ax, (0.138, 0.540), (0.198, 0.716), color=OI["blue"], rad=-0.10, lw=1.45)
    draw_arrow(ax, (0.138, 0.440), (0.198, 0.235), color=OI["vermillion"], rad=0.10, lw=1.45)
    draw_arrow(ax, (0.404, 0.716), (0.434, 0.716), color=OI["blue"], lw=1.45)
    draw_arrow(ax, (0.412, 0.231), (0.438, 0.231), color=OI["vermillion"], lw=1.45)

    # Stop-grad tap from U(V) to In-Manifold Projection
    ax.plot([0.374, 0.374, 0.534, 0.534], [0.592, 0.550, 0.550, 0.362], color=OI["purple"], linewidth=1.4, zorder=5)
    draw_arrow(ax, (0.534, 0.382), (0.534, 0.354), color=OI["purple"], lw=1.4)
    ax.text(0.562, 0.498, "$U_{\\mathrm{det}}$ (stop-grad)", ha="center", va="center", fontsize=8.2, fontweight="bold",
            color="#6E1E4F", bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor=OI["purple"], lw=0.85), zorder=6)

    draw_arrow(ax, (0.630, 0.716), (0.698, 0.716), color=OI["blue"], lw=1.45)
    draw_arrow(ax, (0.630, 0.231), (0.698, 0.231), color=OI["vermillion"], lw=1.45)
    draw_arrow(ax, (0.828, 0.710), (0.858, 0.560), color=OI["green"], rad=-0.08, lw=1.45)
    draw_arrow(ax, (0.828, 0.240), (0.858, 0.415), color=OI["green"], rad=0.08, lw=1.45)

    save_both(fig, out_dir, "fig1_architecture", pad_inches=0.10)


def plot_fig2_sota_and_cd(final_stats: dict, summary_tables: dict, out_dir: Path) -> None:
    apply_style()
    tbl = summary_tables["primary20_s42_table"]
    s42_vus_pr = {m: float(v["vus_pr"]) for m, v in tbl.items()}
    z_controls = {m for m, v in tbl.items() if v.get("is_zscore_control")}
    ordered = sorted(s42_vus_pr.keys(), key=lambda m: s42_vus_pr[m], reverse=True)
    fn = final_stats["equal_seed_s42"]["friedman_vus_pr"]

    fig = plt.figure(figsize=(12.0, 9.9))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.10, 1.28], hspace=0.44)
    ax1 = fig.add_subplot(gs[0])
    x = np.arange(len(ordered))
    vals = [s42_vus_pr[m] for m in ordered]
    colors = [
        OI["vermillion"] if m == "OST_Fuse" else (OI["purple"] if m in z_controls else OI["blue"])
        for m in ordered
    ]
    ax1.bar(x, vals, color=colors, edgecolor="#222222", linewidth=0.6, zorder=3)
    ax1.set_xticks(x)
    ax1.set_xticklabels([DISPLAY_NAMES.get(m, m) for m in ordered], rotation=32, ha="right", fontsize=8.0)
    ax1.set_ylabel("Mean VUS-PR (All-20, seed=42)")
    ax1.set_ylim(0.0, max(vals) * 1.24)
    ax1.set_title("(a) Uniform seed=42 VUS-PR: 16 Official Models + 2 Z-Score Controls (Primary 20-Series)", loc="left", pad=8)
    ax1.yaxis.grid(True, linestyle=":", color="#CCCCCC", linewidth=0.7, zorder=0)
    for xi, (m, vi) in enumerate(zip(ordered, vals)):
        ax1.text(
            xi, vi + 0.012, f"{vi:.3f}", ha="center", va="bottom", fontsize=6.8, rotation=90,
            fontweight="bold" if m == "OST_Fuse" else "normal",
            color=OI["vermillion"] if m == "OST_Fuse" else ("#7A2A5B" if m in z_controls else "#222222"),
        )
    leg_handles = [
        Patch(facecolor=OI["vermillion"], edgecolor="#222222", linewidth=0.6, label="OST-Fuse (Ours)"),
        Patch(facecolor=OI["blue"], edgecolor="#222222", linewidth=0.6, label="Official Baselines (15)"),
        Patch(facecolor=OI["purple"], edgecolor="#222222", linewidth=0.6, label="Z-Score Controls (2)"),
    ]
    ax1.legend(handles=leg_handles, loc="upper right", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=8.0, ncol=3)

    ax2 = fig.add_subplot(gs[1])
    mant, exp = f"{fn['p_value']:.2e}".split("e")
    title_b = f"(b) Friedman-Nemenyi CD (seed=42, $N=20, k=16$, $\\chi^2_F={fn['chi2_F']:.2f}, p={mant}\\times 10^{{{int(exp)}}}$)"
    _draw_cd_panel(ax2, fn["avg_ranks"], float(fn["nemenyi_cd_005"]), title_b, left_elbow=0.70, right_elbow=16.05)
    save_both(fig, out_dir, "fig2_sota_comparison_and_cd")


def plot_fig4_ablation(summary_tables: dict, pca_fix: dict, stiefel_ablation: dict, out_dir: Path) -> None:
    apply_style()
    ab = summary_tables["ablation_summary"]
    ost_pr = ab["OST_Fuse"]["all_20"]["vus_pr"]
    rows = []
    for k, block in ab.items():
        if k == "OST_Fuse":
            continue
        mv = float(block["all_20"]["vus_pr"])
        pv = block.get("p20")
        rows.append((k, ABLATION_LABELS.get(k, k), mv, mv - ost_pr, float(pv) if pv is not None else 1.0))
    rows.sort(key=lambda r: r[3])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.2), gridspec_kw={"width_ratios": [1.22, 1.12], "wspace": 0.30})
    y = np.arange(len(rows))
    deltas = [r[3] for r in rows]
    pvals = [r[4] for r in rows]
    cols = [OI["vermillion"] if d <= -0.014 else (OI["orange"] if d < 0 else OI["green"]) for d in deltas]
    ax1.axvline(0.0, color="#222222", linewidth=1.2, zorder=3)
    ax1.axvspan(-0.005, 0.005, color=OI["light_gray"], alpha=0.5, zorder=1)
    for yi, d, c, pv in zip(y, deltas, cols, pvals):
        sig = pv < 0.05
        ax1.barh(
            yi, d, height=0.62, color=c, edgecolor="#222222", linewidth=0.7 if sig else 0.55,
            alpha=0.95 if sig else 0.58, hatch="" if sig else "///", zorder=3,
        )
    ax1.set_xlim(min(deltas) - 0.050, max(0.044, max(deltas) + 0.044))
    for yi, (_, _, _, d, pv) in enumerate(rows):
        sig_mark = "*" if pv < 0.05 else ""
        ax1.text(d - 0.0025 if d < 0 else d + 0.0025, yi, f"{d:+.4f}{sig_mark}", va="center", ha="right" if d < 0 else "left", fontsize=7.4, fontweight="bold" if pv < 0.05 else "normal")
    ax1.set_yticks(y)
    ax1.set_yticklabels([r[1] for r in rows], fontsize=7.8)
    ax1.set_xlabel(f"$\\Delta$ All-20 VUS-PR vs. OST-Fuse ({ost_pr:.4f})")
    ax1.set_title("(a) Single-Axis Ablations (All-20, 3-seed mean)", loc="left", pad=10)
    ax1.xaxis.grid(True, linestyle=":", color="#CCCCCC", linewidth=0.7, zorder=0)
    sig_handles = [
        Patch(facecolor=OI["vermillion"], edgecolor="#222222", alpha=0.95, label="* $p < 0.05$ (Wilcoxon)"),
        Patch(facecolor="#BBBBBB", edgecolor="#222222", alpha=0.58, hatch="///", label="n.s. ($p \\geq 0.05$)"),
    ]
    ax1.legend(handles=sig_handles, loc="upper left", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=6.9)

    oc = stiefel_ablation["summary_variants"]
    spec = [
        ("OST_Lean", "Lean\nOST-Fuse", OI["blue"]),
        ("ab_NoStopGrad", "w/o\nStop-Grad", OI["orange"]),
        ("ab_PlusHeteroNLL", "+ Hetero.\nNLL", OI["green"]),
        ("ab_PlusFFT", "+ rFFT\nAdd-on", OI["green"]),
        ("OST_FrozenU0", "Frozen PCA\n(MSE)", OI["vermillion"]),
        ("OST_FrozenU0_Hetero", "Frozen PCA\n(Hetero.)", OI["vermillion"]),
        ("OST_FrozenU0_Narrow2L", "Frozen PCA\n(2-Layer)", OI["sky"]),
    ]
    xb = np.arange(len(spec))
    means = [oc[k]["all20_vus_pr_mean"] for k, _, _ in spec]
    stds = [oc[k]["all20_vus_pr_std_ddof1"] for k, _, _ in spec]
    ax2.bar(xb, means, yerr=stds, width=0.60, color=[c for _, _, c in spec], edgecolor="#222222", linewidth=0.6, capsize=3.5, zorder=3)
    ax2.axhline(means[0], color=OI["blue"], linestyle="--", linewidth=0.9, alpha=0.55, zorder=2)
    for xi, mv, sv in zip(xb, means, stds):
        ax2.text(xi, mv + sv + 0.0035, f"{mv:.4f}\n±{sv:.4f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold" if xi == 0 else "normal", color=OI["blue"] if xi == 0 else "#222222")
    ax2.set_xticks(xb)
    ax2.set_xticklabels([lbl for _, lbl, _ in spec], rotation=0, ha="center", fontsize=7.0)
    ax2.set_ylim(0.50, 0.638)
    ax2.set_ylabel("All-20 Mean VUS-PR (3-seed ± s.d.)")
    ax2.set_title("(b) 3-Seed Stiefel Adaptation & Stop-Gradient", loc="left", pad=10)
    ax2.yaxis.grid(True, linestyle=":", color="#CCCCCC", linewidth=0.7, zorder=0)
    fig.subplots_adjust(left=0.22)
    save_both(fig, out_dir, "fig4_ablation_delta", pad_inches=0.18)


def _extract_spans(label: np.ndarray):
    padded = np.concatenate([[0], label, [0]])
    starts = np.where((padded[:-1] == 0) & (padded[1:] == 1))[0]
    ends = np.where((padded[:-1] == 1) & (padded[1:] == 0))[0]
    return list(zip(starts.tolist(), ends.tolist()))


def plot_fig7_case_studies(traces_json: dict, out_dir: Path) -> None:
    apply_style()
    traces = traces_json["datasets"] if "datasets" in traces_json else traces_json
    case_specs = [
        ("SMAP", "(a) SMAP — Temporal Dominance", (3000, 4400)),
        ("Daphnet", "(b) Daphnet — Balanced Dual Cueing", (7800, 11800)),
        ("SMD_2", "(c) SMD_2 — Joint Subspace-Temporal Cueing", (17500, 22500)),
    ]
    fig, axes = plt.subplots(3, 2, figsize=(13.0, 8.2), gridspec_kw={"width_ratios": [1.35, 1.0], "wspace": 0.18, "hspace": 0.44})
    for row_i, (key, title_prefix, z_default) in enumerate(case_specs):
        d = traces[key]
        t = np.asarray(d["t"], dtype=np.int32)
        ep = np.asarray(d["e_perp_log"], dtype=np.float64)
        et = np.asarray(d["e_par_log"], dtype=np.float64)
        so = np.asarray(d["score"], dtype=np.float64)
        lbl = np.asarray(d["label"], dtype=np.int32)
        spans = _extract_spans(lbl)
        ymax = float(max(ep.max(), et.max(), so.max())) * 1.15

        # Pick an informative anomaly window containing a visible span
        if spans:
            best_span = max(spans, key=lambda sp: sp[1] - sp[0])
            t0_s, t1_s = int(t[best_span[0]]), int(t[min(best_span[1], len(t) - 1)])
            pad = max(250, int(0.6 * (t1_s - t0_s)))
            z0 = max(int(t[0]), t0_s - pad)
            z1 = min(int(t[-1]), t1_s + pad)
        else:
            z0, z1 = z_default

        ax_full, ax_zoom = axes[row_i, 0], axes[row_i, 1]
        for st_i, en_i in spans:
            en_idx = min(en_i, len(t) - 1)
            ax_full.axvspan(t[st_i], t[en_idx], color=OI["vermillion"], alpha=0.14, zorder=1)
            ax_zoom.axvspan(t[st_i], t[en_idx], color=OI["vermillion"], alpha=0.14, zorder=1)

        # Full timeline (semi-transparent fused curve so branch curves remain visible)
        ax_full.plot(t, ep, color=OI["blue"], linewidth=1.0, alpha=0.88, label="Spatial $\\log(1+\\tilde{z}_{\\perp}^2)$", zorder=3)
        ax_full.plot(t, et, color=OI["green"], linewidth=0.95, linestyle="--", alpha=0.88, label="Temporal $\\log(1+\\tilde{z}_{\\parallel}^2)$", zorder=4)
        ax_full.plot(t, so, color=OI["vermillion"], linewidth=0.95, alpha=0.55, label="Fused $S_{\\mathrm{OST}}(t)$", zorder=2)
        ax_full.axvspan(z0, z1, facecolor="none", edgecolor="#333333", linewidth=1.1, linestyle=":", zorder=5)
        ax_full.set_xlim(int(t[0]), int(t[-1]))
        ax_full.set_ylim(0.0, ymax)
        ax_full.set_ylabel("Marginal Log-Energy")
        ax_full.yaxis.grid(True, linestyle=":", color="#CCCCCC", linewidth=0.7, zorder=0)
        ax_full.set_title(f"{title_prefix}  |  VUS-PR={d['full_vus_pr_s42']:.4f} (3-seed: {d['full_vus_pr_3seed']:.4f})", loc="left", pad=5, fontsize=9.2)

        # Zoomed window clearly exposing branch separation
        mask = (t >= z0) & (t <= z1)
        if mask.sum() > 2:
            tz = t[mask]
            epz, etz, soz = ep[mask], et[mask], so[mask]
            ymz = float(max(epz.max(), etz.max(), soz.max(), 1.0)) * 1.16
        else:
            tz, epz, etz, soz, ymz = t, ep, et, so, ymax
        ax_zoom.plot(tz, epz, color=OI["blue"], linewidth=1.35, alpha=0.95, zorder=3)
        ax_zoom.plot(tz, etz, color=OI["green"], linewidth=1.30, linestyle="--", alpha=0.95, zorder=4)
        ax_zoom.plot(tz, soz, color=OI["vermillion"], linewidth=1.25, alpha=0.72, zorder=2)
        ax_zoom.set_xlim(z0, z1)
        ax_zoom.set_ylim(0.0, ymz)
        ax_zoom.yaxis.grid(True, linestyle=":", color="#CCCCCC", linewidth=0.7, zorder=0)
        ax_zoom.set_title(f"Zoomed window: $t \\in [{z0:,}, {z1:,}]$", loc="left", pad=5, fontsize=9.0, color="#333333")

    axes[-1, 0].set_xlabel("Test Time Step ($t$)")
    axes[-1, 1].set_xlabel("Test Time Step ($t$, zoomed)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles.append(Patch(facecolor=OI["vermillion"], alpha=0.22, edgecolor="none"))
    labels.append("Ground-truth anomaly span")
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.985), ncol=4, frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=8.4)
    fig.subplots_adjust(top=0.91, left=0.065, right=0.98, bottom=0.07)
    save_both(fig, out_dir, "fig7_orthogonal_case_studies")


def plot_fig6_efficiency(summary_tables: dict, out_dir: Path) -> None:
    apply_style()
    eff_raw = summary_tables["primary20_efficiency_s42"]
    # Plot both chunked default (0.5978) and unchunked fast mode (0.5977) explicitly from JSON
    eff_table = {
        k: (float(v["sec_mean"]), float(v["vus_pr_s42"]), float(v["vram_max_mb"]), bool(v.get("is_zscore_control")))
        for k, v in eff_raw.items()
    }
    labels_override = {
        "OST_Fuse_Chunked": "OST-Fuse\n(chunk=512, 0.5978)",
        "OST_Fuse": "OST-Fuse\n(unchunked, 0.5977)",
    }
    offsets = {
        "OST_Fuse_Chunked": (20, 18),
        "OST_Fuse": (-14, 16),
        "CNN_ZScore": (16, 4),
        "LSTMAD_ZScore": (22, -16),
        "PCA": (16, 12),
        "PCA_Inductive": (8, -56),
        "AutoEncoder": (-18, 12),
        "LSTMAD": (22, 0),
        "CNN": (-18, -14),
        "IForest": (18, 4),
        "OmniAnomaly": (-18, -26),
        "USAD": (-18, -10),
        "FITS": (-12, -20),
        "TimesNet": (20, 2),
        "RobustPCA": (16, -20),
        "KNN": (-10, -18),
        "TranAD": (-16, -16),
        "AnomalyTransformer": (24, 0),
        "CATCH": (-18, 38),
    }

    def vram_to_area(mb: float) -> float:
        return 28.0 + 0.14 * mb

    fig, ax = plt.subplots(figsize=(10.6, 7.2))
    for m, (sec, vus, vram, is_zc) in eff_table.items():
        if m == "OST_Fuse_Chunked":
            ax.scatter(sec, vus, s=vram_to_area(vram), color=OI["vermillion"], edgecolor="#111111", linewidth=1.6, alpha=0.95, zorder=6)
        elif m == "OST_Fuse":
            ax.scatter(sec, vus, s=vram_to_area(vram), color=OI["orange"], edgecolor="#111111", linewidth=1.2, alpha=0.72, zorder=5)
        elif is_zc:
            ax.scatter(sec, vus, s=vram_to_area(vram), color=OI["purple"], edgecolor="#222222", linewidth=1.1, alpha=0.92, zorder=5)
        elif vram <= 0.5:
            ax.scatter(sec, vus, s=vram_to_area(0.0), marker="D", color=OI["sky"], edgecolor="#222222", linewidth=0.9, alpha=0.95, zorder=5)
        else:
            ax.scatter(sec, vus, s=vram_to_area(vram), color=OI["green"], edgecolor="#222222", linewidth=0.8, alpha=0.72, zorder=4)

        dx, dy = offsets.get(m, (10, 6))
        base_lbl = labels_override.get(m, DISPLAY_NAMES.get(m, m))
        suffix = f"\n({vram:.1f} MB)" if m in ("OST_Fuse_Chunked", "CNN_ZScore", "CATCH") else ""
        # Defer top-right dense labels cleanly via inset
        if m in ("OST_Fuse_Chunked", "OST_Fuse", "CNN_ZScore", "PCA", "LSTMAD_ZScore"):
            continue
        shrink_b = 18 if m == "CATCH" else (11 if m == "AnomalyTransformer" else 5)
        ax.annotate(
            f"{base_lbl}{suffix}",
            xy=(sec, vus), xytext=(dx, dy), textcoords="offset points",
            ha="right" if dx < 0 else "left",
            va="center" if dy == 0 else ("top" if dy < 0 else "bottom"),
            fontsize=7.6, color="#7A2A5B" if is_zc else "#222222",
            arrowprops=dict(arrowstyle="-", color="#777777", lw=0.65, shrinkA=0, shrinkB=shrink_b),
            zorder=7,
        )

    # Zoomed inset placed strictly in empty upper-left quadrant [x: ~0.02..2.2, y: ~0.43..0.67]
    axins = ax.inset_axes([0.145, 0.605, 0.340, 0.345])
    inset_keys = ("OST_Fuse_Chunked", "OST_Fuse", "CNN_ZScore", "PCA", "LSTMAD_ZScore")
    ins_offsets = {
        "OST_Fuse_Chunked": (10, 10),
        "OST_Fuse": (-20, 18),
        "CNN_ZScore": (10, -14),
        "PCA": (-10, -10),
        "LSTMAD_ZScore": (-8, -12),
    }
    for m in inset_keys:
        sec, vus, vram, is_zc = eff_table[m]
        if m == "OST_Fuse_Chunked":
            axins.scatter(sec, vus, s=vram_to_area(vram), color=OI["vermillion"], edgecolor="#111111", linewidth=1.4, alpha=0.95, zorder=6)
        elif m == "OST_Fuse":
            axins.scatter(sec, vus, s=vram_to_area(vram), color=OI["orange"], edgecolor="#111111", linewidth=1.1, alpha=0.72, zorder=5)
        elif is_zc:
            axins.scatter(sec, vus, s=vram_to_area(vram), color=OI["purple"], edgecolor="#222222", linewidth=1.0, alpha=0.92, zorder=5)
        else:
            axins.scatter(sec, vus, s=vram_to_area(0.0), marker="D", color=OI["sky"], edgecolor="#222222", linewidth=0.9, alpha=0.95, zorder=5)
        dx, dy = ins_offsets[m]
        txt = labels_override.get(m, DISPLAY_NAMES.get(m, m))
        if m in ("OST_Fuse_Chunked", "CNN_ZScore", "OST_Fuse"):
            txt += f"\n({vram:.1f} MB)"
        axins.annotate(
            txt, xy=(sec, vus), xytext=(dx, dy), textcoords="offset points",
            ha="center" if m == "OST_Fuse" else ("left" if dx > 0 else "right"),
            va="top" if dy < 0 else "bottom",
            fontsize=6.2, fontweight="bold" if m == "OST_Fuse_Chunked" else "normal",
            color=OI["vermillion"] if m == "OST_Fuse_Chunked" else ("#7A2A5B" if is_zc else "#222222"),
            arrowprops=dict(arrowstyle="-", color="#777777", lw=0.6, shrinkA=0, shrinkB=5),
            zorder=7,
        )
    axins.set_xscale("log")
    axins.set_xlim(3.2, 26.0)
    axins.set_ylim(0.475, 0.675)
    axins.set_xticks([4, 6, 10, 15, 20])
    axins.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    axins.tick_params(labelsize=6.5, pad=2)
    axins.set_facecolor("#FAFAFA")
    axins.grid(True, linestyle=":", color="#CCCCCC", linewidth=0.6)
    axins.set_title("Cluster zoom (3.2–26 s)", fontsize=7.3, fontweight="bold", loc="left", pad=3)
    ax.indicate_inset_zoom(axins, edgecolor="#555555", linewidth=0.85, linestyle="--")

    ax.set_xscale("log")
    ax.set_xlim(0.006, 1200.0)
    ax.set_ylim(0.06, 0.68)
    ax.set_xlabel("Mean Training/Inference Runtime per Series (s, $\\log_{10}$ scale)")
    ax.set_ylabel("All-20 VUS-PR (seed=42)")
    ax.grid(True, which="major", linestyle=":", color="#CCCCCC", linewidth=0.7, zorder=0)
    ax.set_title("Accuracy-Runtime-VRAM Trade-off (16 Official Models + 2 Z-Score Controls, seed=42)", loc="left", pad=10)
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=OI["vermillion"], markeredgecolor="#111111", markersize=8.5, label="OST-Fuse (chunk=512, default)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=OI["orange"], markeredgecolor="#111111", markersize=8.0, alpha=0.8, label="OST-Fuse (unchunked fast)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=OI["purple"], markeredgecolor="#222222", markersize=7.5, alpha=0.9, label="Z-Score Controls (GPU)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=OI["green"], markeredgecolor="#222222", markersize=7.5, alpha=0.8, label="Official Deep Baselines (GPU)"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor=OI["sky"], markeredgecolor="#222222", markersize=4.6, label="CPU Classical (0 MB)"),
    ]
    ax.legend(handles=handles, loc="lower left", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=7.4)
    size_refs = [50, 500, 2000, 7600]
    size_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#DDDDDD", markeredgecolor="#333333",
               markeredgewidth=0.7, markersize=float(np.sqrt(vram_to_area(mb))), label=f"{mb:,} MB")
        for mb in size_refs
    ]
    fig.subplots_adjust(left=0.09, right=0.97, top=0.92, bottom=0.25)
    fig.text(0.53, 0.125, "Bubble Area: Max Peak GPU VRAM", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#333333")
    fig.legend(
        handles=size_handles,
        loc="center", bbox_to_anchor=(0.53, 0.065), ncol=4,
        columnspacing=2.6, handletextpad=1.6,
        frameon=False, fontsize=7.8,
    )
    save_both(fig, out_dir, "fig6_efficiency_pareto")


def plot_fig5_sensitivity(sens: dict, out_dir: Path) -> None:
    apply_style()
    ds_dict = sens["datasets"]
    ds_order = list(ds_dict.keys())
    dev_10 = [k for k, v in ds_dict.items() if v.get("split_group") == "dev_10"]
    unseen_10 = [k for k, v in ds_dict.items() if v.get("split_group") == "unseen_10"]
    sweep_keys = list(next(iter(ds_dict.values()))["sweeps"].keys())
    split_means = {
        k: {
            "all20": float(np.mean([ds_dict[ds]["sweeps"][k]["vus_pr"] for ds in ds_order])),
            "dev10": float(np.mean([ds_dict[ds]["sweeps"][k]["vus_pr"] for ds in dev_10])),
            "unseen10": float(np.mean([ds_dict[ds]["sweeps"][k]["vus_pr"] for ds in unseen_10])),
        }
        for k in sweep_keys
    }
    panels = [
        ("(a) Subspace Rank Ratio ($r / D$)", "Rank Ratio $r / D$", [("0.10", "rank_0.10", False), ("0.25*", "default_r0.25_L100_d64", True), ("0.50", "rank_0.50", False), ("0.75", "rank_0.75", False)]),
        ("(b) Causal Window Length ($L$)", "Window Length $L$", [("50", "win_50", False), ("100*", "default_r0.25_L100_d64", True), ("150", "win_150", False), ("200", "win_200", False)]),
        ("(c) Temporal Hidden Width ($d_m$)", "Hidden Dimension $d_m$", [("32", "dmodel_32", False), ("64*", "default_r0.25_L100_d64", True), ("128", "dmodel_128", False)]),
        ("(d) Student-$t$ Tail Weight ($\\nu$ vs. Gaussian)", "Degrees of Freedom $\\nu$", [("0.5", "nu_0.5", False), ("1.0*", "nu_1.0", True), ("2.0", "nu_2.0", False), ("5.0", "nu_5.0", False), ("$\\infty$ (Gauss)", "nu_inf_Gaussian", False)]),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(9.8, 6.5), sharey=True)
    fig.subplots_adjust(hspace=0.44, wspace=0.14, top=0.86, right=0.96, bottom=0.10, left=0.08)
    def_all = split_means["default_r0.25_L100_d64"]["all20"]
    for idx_p, (ax, (title, xlabel, pts)) in enumerate(zip(axes.ravel(), panels)):
        xs = np.arange(len(pts))
        y_all = [split_means[k]["all20"] for _, k, _ in pts]
        y_dev = [split_means[k]["dev10"] for _, k, _ in pts]
        y_uns = [split_means[k]["unseen10"] for _, k, _ in pts]
        ax.axhline(def_all, color="#999999", linestyle=":", linewidth=0.9, zorder=1)
        ax.plot(xs, y_dev, marker="s", markersize=5.0, linestyle="--", linewidth=1.3, color=OI["sky"], label="Dev-10 (n=10)")
        ax.plot(xs, y_uns, marker="^", markersize=5.5, linestyle="-.", linewidth=1.3, color=OI["green"], label="Unseen-10 (n=10)")
        ax.plot(xs, y_all, marker="o", markersize=6.0, linestyle="-", linewidth=2.0, color=OI["blue"], label="All-20 (n=20)")
        for xi, (yi, (_, _, is_def)) in enumerate(zip(y_all, pts)):
            if is_def:
                ax.scatter([xi], [yi], marker="*", s=160, color=OI["vermillion"], edgecolor="#111111", linewidth=0.6, zorder=5)
            arrow_kw = None
            if idx_p == 0 and xi == 3:
                dx_off, dy_off, ha_off, va_off = 0, 8, "center", "bottom"
            elif idx_p == 1 and xi == 0:
                dx_off, dy_off, ha_off, va_off = 0, -34, "center", "top"
                arrow_kw = dict(arrowstyle="-", color=OI["blue"], lw=0.6, shrinkA=1, shrinkB=4)
            elif idx_p == 1 and xi == 1:
                dx_off, dy_off, ha_off, va_off = 0, -34, "center", "top"
                arrow_kw = dict(arrowstyle="-", color=OI["vermillion"], lw=0.6, shrinkA=1, shrinkB=5)
            elif idx_p == 2 and xi == 0:
                dx_off, dy_off, ha_off, va_off = 5, 5, "left", "bottom"
            elif idx_p == 3 and xi == 3:
                dx_off, dy_off, ha_off, va_off = -5, -7, "right", "top"
            elif idx_p == 3 and xi == 4:
                dx_off, dy_off, ha_off, va_off = 0, 6, "center", "bottom"
            else:
                dx_off, dy_off, ha_off, va_off = 0, 7, "center", "bottom"
            ax.annotate(f"{yi:.3f}", xy=(xi, yi), xytext=(dx_off, dy_off), textcoords="offset points", ha=ha_off, va=va_off, fontsize=7.5, fontweight="bold" if is_def else "normal", color=OI["vermillion"] if is_def else OI["blue"], bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.95), arrowprops=arrow_kw, zorder=6)
        ax.set_xticks(xs)
        ax.set_xticklabels([lbl for lbl, _, _ in pts])
        ax.set_xlim(-0.42, len(pts) - 0.35 if idx_p == 3 else len(pts) - 0.58)
        ax.set_ylim(0.38, 0.70)
        ax.set_xlabel(xlabel)
        if idx_p % 2 == 0:
            ax.set_ylabel("Mean VUS-PR")
        ax.set_title(title, loc="left", pad=6)
        ax.yaxis.grid(True, linestyle=":", color="#CCCCCC", linewidth=0.7, zorder=0)
        span_all = float(max(y_all) - min(y_all))
        box_x, box_ha = (0.97, "right") if idx_p == 0 else (0.03, "left")
        ax.text(box_x, 0.05, f"All-20 span: $\\Delta={span_all:.3f}$", transform=ax.transAxes, ha=box_ha, fontsize=7.0, color="#444444", bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#CCCCCC", alpha=0.92), zorder=7)
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    handles.append(Line2D([0], [0], marker="*", color="w", markerfacecolor=OI["vermillion"], markeredgecolor="#111111", markersize=11, label="Default (*)"))
    labels.append("Default (*)")
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.96), ncol=4, frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=8.4)
    save_both(fig, out_dir, "fig5_sensitivity")


def plot_fig3_balanced69(b69: dict, out_dir: Path) -> None:
    apply_style()
    official_9 = sorted(list(b69["complete_models"]), key=lambda m: b69["overall"][m]["vus_pr"], reverse=True)
    controls_2 = sorted(["CNN_ZScore", "LSTMAD_ZScore"], key=lambda m: b69["overall"][m]["vus_pr"], reverse=True)
    ordered = official_9 + controls_2
    overall = b69["overall"]
    fam17 = b69["fammacro17"]
    fr = b69["friedman_zscore_substituted_9"]["vus_pr"]

    fig = plt.figure(figsize=(14.2, 5.7))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.34, 1.0], wspace=0.22, left=0.065, right=0.98, bottom=0.25, top=0.88)
    ax1 = fig.add_subplot(gs[0])
    gap = 0.55
    x = np.array([float(i) for i in range(len(official_9))] + [float(i) + gap for i in range(len(official_9), len(ordered))])
    w = 0.36
    v_all = [overall[m]["vus_pr"] for m in ordered]
    v_fam = [fam17[m]["vus_pr"] for m in ordered]
    c_all = [OI["vermillion"] if m == "OST_Fuse" else (OI["purple"] if m.endswith("_ZScore") else OI["blue"]) for m in ordered]
    c_fam = [OI["orange"] if m == "OST_Fuse" else ("#DFB0CC" if m.endswith("_ZScore") else OI["sky"]) for m in ordered]
    ax1.bar(x - w / 2, v_all, width=w, color=c_all, edgecolor="#222222", linewidth=0.6, label="Overall VUS-PR ($N=69$)", zorder=3)
    ax1.bar(x + w / 2, v_fam, width=w, color=c_fam, edgecolor="#222222", linewidth=0.6, label="FamMacro-17 VUS-PR (17 domains)", zorder=3)
    for xi, m, va, vf in zip(x, ordered, v_all, v_fam):
        ax1.text(xi - w / 2, va + 0.0055, f"{va + 1e-9:.3f}", ha="center", va="bottom", fontsize=6.0, rotation=90, fontweight="bold" if m == "OST_Fuse" else "normal", color=OI["vermillion"] if m == "OST_Fuse" else "#222222")
        ax1.text(xi + w / 2, vf + 0.0055, f"{vf + 1e-9:.3f}", ha="center", va="bottom", fontsize=6.0, rotation=90, fontweight="bold" if m == "OST_Fuse" else "normal", color="#945600" if m == "OST_Fuse" else "#333333")
    sep_x = (len(official_9) - 1 + len(official_9) + gap) / 2.0
    ax1.axvline(sep_x, color="#666666", linestyle="--", linewidth=0.9, alpha=0.8, zorder=2)
    ax1.text(len(official_9) / 2.0 - 0.5, 0.422, "Official Inductive (9)", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#333333")
    ax1.text((x[len(official_9)] + x[-1]) / 2.0, 0.422, "Z-score\nControls (2)", ha="center", va="center", fontsize=7.2, fontweight="bold", color=OI["purple"])
    ax1.set_xticks(x)
    ax1.set_xticklabels([DISPLAY_NAMES.get(m, m) for m in ordered], rotation=32, ha="right", fontsize=7.8)
    for lbl, m in zip(ax1.get_xticklabels(), ordered):
        if m == "OST_Fuse":
            lbl.set_fontweight("bold")
            lbl.set_color(OI["vermillion"])
    ax1.set_ylabel("Mean VUS-PR")
    ax1.set_xlim(-0.62, float(x[-1]) + 0.62)
    ax1.set_ylim(0.0, 0.455)
    ax1.yaxis.grid(True, linestyle=":", color="#CCCCCC", linewidth=0.7, zorder=0)
    ax1.set_title("(a) Balanced-69 Overall and 17-Domain Macro VUS-PR", loc="left", pad=10)
    handles = [
        Patch(facecolor=OI["blue"], edgecolor="#222222", label="Overall VUS-PR ($N=69$)"),
        Patch(facecolor=OI["sky"], edgecolor="#222222", label="FamMacro-17 (17 domains)"),
        Patch(facecolor=OI["purple"], edgecolor="#222222", label="Z-score Control (Overall)"),
        Patch(facecolor="#DFB0CC", edgecolor="#222222", label="Z-score Control (FamMacro-17)"),
    ]
    ax1.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.43, 0.90), ncol=2, frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=6.8)

    ax2 = fig.add_subplot(gs[1])
    mant, exp = f"{fr['p_value']:.2e}".split("e")
    title_b = f"(b) Friedman-Nemenyi CD ($N=69, k=9$, Z-score controls)\n$\\chi^2_F={fr['chi2_F']:.2f},\\; p={mant}\\times 10^{{{int(exp)}}}$"
    _draw_cd_panel(ax2, fr["avg_ranks"], float(fr["nemenyi_cd_005"]), title_b, left_elbow=1.85, right_elbow=7.25)
    save_both(fig, out_dir, "fig3_balanced69_generalization")


def main():
    parser = argparse.ArgumentParser(description="Generate all 7 OST-Fuse publication figures from results JSON logs.")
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
    pca_fix = json.loads((res_dir / "pca_integer_rank_and_nodilation.json").read_text(encoding="utf-8"))
    stiefel_ablation = json.loads((res_dir / "stiefel_ablation_20.json").read_text(encoding="utf-8"))
    traces = json.loads((res_dir / "primary_20_case_traces.json").read_text(encoding="utf-8"))
    sens = json.loads((res_dir / "sensitivity_280.json").read_text(encoding="utf-8"))
    b69 = json.loads((res_dir / "balanced_69_summary.json").read_text(encoding="utf-8"))

    plot_fig2_sota_and_cd(final_stats, summary_tables, out_dir)
    plot_fig3_balanced69(b69, out_dir)
    plot_fig4_ablation(summary_tables, pca_fix, stiefel_ablation, out_dir)
    plot_fig5_sensitivity(sens, out_dir)
    plot_fig6_efficiency(summary_tables, out_dir)
    plot_fig7_case_studies(traces, out_dir)
    print(f"Generated all 7 figure pairs in {out_dir}")


if __name__ == "__main__":
    main()
