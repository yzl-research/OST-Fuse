import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter

OI = {
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
    "black": "#111111",
    "dark": "#2B2B2B",
    "gray": "#8C939D",
    "light_gray": "#F4F5F7",
}

DISPLAY_NAMES = {
    "OST_Fuse": "OST-Fuse (Probe)",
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


def apply_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8.6,
            "axes.titlesize": 9.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.9,
            "axes.labelweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.dpi": 600,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def save_both(fig, out_dir: Path, stem: str, pad_inches: float = 0.14) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight", pad_inches=pad_inches, facecolor="white")
    fig.savefig(out_dir / f"{stem}.png", dpi=600, bbox_inches="tight", pad_inches=pad_inches, facecolor="white")
    plt.close(fig)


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
    ax.set_xlim(-2.2, k + 3.4)
    y_axis = 0.80
    ax.set_ylim(-0.04, 1.12)
    ax.axis("off")

    ax.plot([1, k], [y_axis, y_axis], color="#222222", linewidth=1.8, zorder=3)
    for tick in range(1, k + 1):
        ax.plot([tick, tick], [y_axis, y_axis + 0.025], color="#222222", linewidth=1.35)
        ax.text(tick, y_axis + 0.036, str(tick), ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#222222")
    ax.text((1 + k) / 2.0, y_axis + 0.108, "Average Rank (1 = Best)", ha="center", va="bottom", fontsize=9.6, fontweight="bold")

    cd_x0, cd_y = 1.0, 1.02
    ax.plot([cd_x0, cd_x0 + cd], [cd_y, cd_y], color=OI["vermillion"], linewidth=2.8)
    ax.plot([cd_x0, cd_x0], [cd_y - 0.020, cd_y + 0.020], color=OI["vermillion"], linewidth=2.2)
    ax.plot([cd_x0 + cd, cd_x0 + cd], [cd_y - 0.020, cd_y + 0.020], color=OI["vermillion"], linewidth=2.2)
    ax.text(cd_x0 + cd / 2.0 + 0.55, cd_y + 0.024, f"CD = {cd:.3f} (Nemenyi, $\\alpha=0.05$)", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=OI["vermillion"])

    cliques = find_maximal_cliques(s_ranks, cd)
    if cliques:
        bar_ys = np.linspace(0.71, 0.59, len(cliques))
        for c_y, (ci, cj) in zip(bar_ys, cliques):
            ax.plot([s_ranks[ci] - 0.08, s_ranks[cj] + 0.08], [c_y, c_y], color=OI["vermillion"] if ci == 0 else "#333333", linewidth=3.4, solid_capstyle="round", zorder=5, alpha=0.92 if ci == 0 else 0.84)
        ax.text(k + 0.2, cd_y + 0.024, "Bold bars: no significant difference ($p \\geq 0.05$)", ha="right", va="bottom", fontsize=8.1, color="#444444", style="italic")

    n_left = (k + 1) // 2
    n_right = k - n_left
    left_ys = np.linspace(0.44, 0.01, n_left)
    right_ys = np.linspace(0.44, 0.01, n_right)

    for idx in range(n_left):
        r_val, m_key = s_ranks[idx], s_names[idx]
        col = OI["vermillion"] if m_key == "OST_Fuse" else (OI["blue"] if m_key == "CNN" else "#222222")
        y_l = float(left_ys[idx])
        ax.plot([r_val, r_val, left_elbow], [y_axis, y_l, y_l], color=col, linewidth=1.9 if m_key in ("OST_Fuse", "CNN") else 1.25, alpha=0.95, zorder=2)
        ax.scatter([r_val], [y_axis], color=col, s=36 if m_key in ("OST_Fuse", "CNN") else 22, zorder=4)
        ax.text(left_elbow - 0.14, y_l, f"{DISPLAY_NAMES.get(m_key, m_key)} ({r_val:.2f})", ha="right", va="center", fontsize=9.0, fontweight="bold" if m_key in ("OST_Fuse", "CNN") else "normal", color=col)

    for j_idx, idx in enumerate(range(k - 1, n_left - 1, -1)):
        r_val, m_key = s_ranks[idx], s_names[idx]
        y_r = float(right_ys[n_right - 1 - j_idx])
        ax.plot([r_val, r_val, right_elbow], [y_axis, y_r, y_r], color="#222222", linewidth=1.25, alpha=0.82, zorder=2)
        ax.scatter([r_val], [y_axis], color="#222222", s=22, zorder=4)
        ax.text(right_elbow + 0.14, y_r, f"({r_val:.2f}) {DISPLAY_NAMES.get(m_key, m_key)}", ha="left", va="center", fontsize=9.0, color="#222222")
    ax.set_title(title, loc="left", pad=10, fontsize=10.2)


def _holm_adjust(ps: list[float]) -> list[float]:
    arr = np.asarray(ps, dtype=np.float64)
    m = len(arr)
    order = np.argsort(arr)
    out = np.empty(m, dtype=np.float64)
    prev = 0.0
    for i, idx in enumerate(order):
        val = max(prev, min(1.0, (m - i) * arr[idx]))
        out[idx] = val
        prev = val
    return [float(x) for x in out]


def plot_fig2_zscore_paradox(ds: dict, wd: dict, out_dir: Path) -> None:
    apply_style()
    fig = plt.figure(figsize=(13.8, 5.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.10, 1.0, 1.08], wspace=0.45)

    # Panel (a): Dedup-17 9-architecture Before vs After Z-score (dumbbell)
    ax_a = fig.add_subplot(gs[0, 0])
    d17_order = ["CNN", "OmniAnomaly", "USAD", "TranAD", "LSTMAD", "TimesNet", "FITS", "AutoEncoder", "AnomalyTransformer"]
    y = np.arange(len(d17_order))[::-1]
    pca_ref = ds["p20_all16_before_after_z"]["dedup17"]["models"]["PCA"]["raw_pr"]
    ost_ref = ds["p20_all16_before_after_z"]["dedup17"]["models"]["OST_Fuse"]["raw_pr"]
    ax_a.axvline(pca_ref, color=OI["gray"], linestyle="--", linewidth=1.1, label=f"PCA (trans.) {pca_ref:.3f}")
    ax_a.axvline(ost_ref, color=OI["vermillion"], linestyle=":", linewidth=1.2, label=f"OST-Fuse {ost_ref:.3f}")
    for yi, m in zip(y, d17_order):
        r = ds["p20_zscore_9arch"][m]["dedup17"]["raw_pr"]
        z = ds["p20_zscore_9arch"][m]["dedup17"]["z_pr"]
        col = OI["vermillion"] if z < r else OI["blue"]
        ax_a.plot([r, z], [yi, yi], color=col, linewidth=2.2, zorder=2)
        ax_a.scatter([r], [yi], color="white", edgecolor="#444444", s=44, linewidth=1.2, zorder=3)
        ax_a.scatter([z], [yi], color=col, edgecolor="white", s=50, linewidth=0.6, zorder=4)
        dx = 0.012 if z >= r else -0.012
        ha = "left" if z >= r else "right"
        ax_a.text(z + dx, yi, f"{z - r:+.3f}", va="center", ha=ha, fontsize=7.0, fontweight="bold", color=col,
                  zorder=5, bbox=dict(facecolor="white", edgecolor="none", pad=0.7, alpha=0.90))
    ax_a.set_yticks(y)
    ax_a.set_yticklabels([DISPLAY_NAMES.get(m, m) for m in d17_order], fontsize=7.9)
    ax_a.set_xlim(0.06, 0.655)
    ax_a.set_ylim(-0.9, len(d17_order) - 0.3)
    ax_a.set_xlabel("Mean VUS-PR (Dedup-17, s=42)")
    ax_a.set_title("(a) 9-Arch. Z-Score Shift (Dedup-17)", loc="left", pad=8)
    ax_a.grid(axis="x", linestyle=":", alpha=0.4)
    ax_a.legend(
        handles=[
            Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor="#444444", markersize=6, label="Official raw"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor=OI["blue"], markersize=6.5, label="+ Z-score (gain)"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor=OI["vermillion"], markersize=6.5, label="+ Z-score (drop)"),
            Line2D([0], [0], color=OI["gray"], linestyle="--", linewidth=1.1, label=f"PCA (trans.) {pca_ref:.3f}"),
            Line2D([0], [0], color=OI["vermillion"], linestyle=":", linewidth=1.2, label=f"OST-Fuse {ost_ref:.3f}"),
        ],
        fontsize=6.6, frameon=True, facecolor="white", edgecolor="#DDDDDD", loc="lower right",
    )

    # Panel (b): Balanced-69 7-architecture Before vs After Z-score
    ax_b = fig.add_subplot(gs[0, 1])
    b69_order = ["CNN", "LSTMAD", "USAD", "OmniAnomaly", "TranAD", "FITS", "AutoEncoder"]
    yb = np.arange(len(b69_order))[::-1]
    pca_ind_ref = ds["b69_all9_after_z"]["models"]["PCA_Inductive"]["vus_pr"]
    ost_b_ref = ds["b69_all9_after_z"]["models"]["OST_Fuse"]["vus_pr"]
    ax_b.axvline(pca_ind_ref, color=OI["gray"], linestyle="--", linewidth=1.1, label=f"PCA-I {pca_ind_ref:.3f}")
    ax_b.axvline(ost_b_ref, color=OI["vermillion"], linestyle=":", linewidth=1.2, label=f"OST-Fuse {ost_b_ref:.3f}")
    for yi, m in zip(yb, b69_order):
        r = ds["b69_zscore_7arch"][m]["raw_pr"]
        z = ds["b69_zscore_7arch"][m]["z_pr"]
        col = OI["vermillion"] if z < r else OI["green"]
        ax_b.plot([r, z], [yi, yi], color=col, linewidth=2.2, zorder=2)
        ax_b.scatter([r], [yi], color="white", edgecolor="#444444", s=44, linewidth=1.2, zorder=3)
        ax_b.scatter([z], [yi], color=col, edgecolor="white", s=50, linewidth=0.6, zorder=4)
        dx = 0.008 if z >= r else -0.008
        ha = "left" if z >= r else "right"
        ax_b.text(z + dx, yi, f"{z - r:+.3f}", va="center", ha=ha, fontsize=7.0, fontweight="bold", color=col,
                  zorder=5, bbox=dict(facecolor="white", edgecolor="none", pad=0.7, alpha=0.90))
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([DISPLAY_NAMES.get(m, m) for m in b69_order], fontsize=7.9)
    ax_b.set_xlim(0.11, 0.465)
    ax_b.set_ylim(-0.9, len(b69_order) - 0.3)
    ax_b.set_xlabel("Mean VUS-PR (Balanced-69, s=42)")
    ax_b.set_title("(b) 7-Arch. Z-Score Shift (Balanced-69)", loc="left", pad=8)
    ax_b.grid(axis="x", linestyle=":", alpha=0.4)
    ax_b.legend(
        handles=[
            Line2D([0], [0], color=OI["gray"], linestyle="--", linewidth=1.1, label=f"PCA (Ind.) {pca_ind_ref:.3f}"),
            Line2D([0], [0], color=OI["vermillion"], linestyle=":", linewidth=1.2, label=f"OST-Fuse {ost_b_ref:.3f}"),
        ],
        fontsize=6.9, frameon=True, facecolor="white", edgecolor="#DDDDDD", loc="lower right",
    )

    # Panel (c): Standardization Paradox scatter on Balanced-69 (TranAD vs AutoEncoder)
    ax_c = fig.add_subplot(gs[0, 2])
    reg = wd["block_1e_dedup200"]["regime_b69"]
    fnames = sorted(reg.keys())
    xs = np.array([np.log10(max(reg[fn]["channel_scale_ratio"], 1.0)) for fn in fnames])
    y_tr = np.array([ds["b69_zscore_7arch"]["TranAD"]["per_series_delta_pr"][fn] for fn in fnames])
    y_ae = np.array([ds["b69_zscore_7arch"]["AutoEncoder"]["per_series_delta_pr"][fn] for fn in fnames])
    # Compute Holm-adjusted Spearman p-values dynamically across all 7 models
    sp_models = sorted(ds["b69_zscore_7arch"].keys())
    sp_holm = dict(zip(
        sp_models,
        _holm_adjust([ds["b69_zscore_7arch"][m]["spearman"]["log10_scale_ratio"]["p"] for m in sp_models]),
    ))
    tr_rho = float(ds["b69_zscore_7arch"]["TranAD"]["spearman"]["log10_scale_ratio"]["rho"])
    ae_rho = float(ds["b69_zscore_7arch"]["AutoEncoder"]["spearman"]["log10_scale_ratio"]["rho"])
    ax_c.axhline(0.0, color="#666666", linestyle="--", linewidth=0.9, zorder=1)
    ax_c.scatter(xs, y_tr, color=OI["blue"], alpha=0.30, s=22, edgecolor="white", linewidth=0.3,
                 label=f"TranAD ($r_s$={tr_rho:+.3f}, $p_{{\\mathrm{{holm}}}}$={sp_holm['TranAD']:.4f})")
    ax_c.scatter(xs, y_ae, color=OI["vermillion"], alpha=0.30, s=22, marker="s", edgecolor="white", linewidth=0.3,
                 label=f"AutoEncoder ($r_s$={ae_rho:+.3f}, $p_{{\\mathrm{{holm}}}}$={sp_holm['AutoEncoder']:.4f})")
    # Nonparametric 5-quantile binned median trend (consistent with Spearman r_s)
    edges = np.quantile(xs, np.linspace(0.0, 1.0, 6))
    bx, bt_med, ba_med = [], [], []
    for bi in range(5):
        mask = (xs >= edges[bi]) & (xs <= edges[bi + 1] if bi == 4 else xs < edges[bi + 1])
        if np.any(mask):
            bx.append(float(np.median(xs[mask])))
            bt_med.append(float(np.median(y_tr[mask])))
            ba_med.append(float(np.median(y_ae[mask])))
    halo = [pe.Stroke(linewidth=3.4, foreground="white", alpha=0.92), pe.Normal()]
    ax_c.plot(bx, bt_med, color=OI["blue"], linewidth=2.1, marker="o", markersize=5.4,
              markeredgecolor="white", markeredgewidth=0.7, path_effects=halo, zorder=5)
    ax_c.plot(bx, ba_med, color=OI["vermillion"], linewidth=2.1, linestyle="-.", marker="s", markersize=5.2,
              markeredgecolor="white", markeredgewidth=0.7, path_effects=halo, zorder=5)
    ax_c.set_xlabel("$\\log_{10}$(Channel Scale Ratio)")
    ax_c.set_ylabel("$\\Delta$ VUS-PR (Z-score $-$ Raw)", labelpad=6)
    ax_c.set_ylim(-1.05, 1.28)
    ax_c.set_title("(c) Scale-Ratio Trend (5-Bin Median, $n$=69)", loc="left", pad=8)
    ax_c.grid(linestyle=":", alpha=0.35)
    ax_c.legend(fontsize=7.4, frameon=True, facecolor="white", edgecolor="#DDDDDD", loc="upper left")

    save_both(fig, out_dir, "fig2_zscore_paradox")


def plot_fig3_balanced69_generalization(ds: dict, out_dir: Path) -> None:
    apply_style()
    models = ds["b69_all9_after_z"]["models"]
    order = sorted(models.keys(), key=lambda m: models[m]["vus_pr"], reverse=True)
    fig = plt.figure(figsize=(12.2, 8.6))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.25], hspace=0.38)

    ax_a = fig.add_subplot(gs[0, 0])
    x = np.arange(len(order))
    w = 0.36
    overall = [models[m]["vus_pr"] for m in order]
    fam17 = [
        models[m]["fam17_pr"] if m == "OST_Fuse" else ds["b69_zscore_7arch"][m]["fam17_z_pr"]
        if m in ds["b69_zscore_7arch"] else 0.2769
        for m in order
    ]
    colors_o = [OI["vermillion"] if m == "OST_Fuse" else (OI["blue"] if m == "CNN" else (OI["gray"] if m == "PCA_Inductive" else "#6FA8DC")) for m in order]
    colors_f = [OI["orange"] if m == "OST_Fuse" else "#B4D2E7" for m in order]
    b1 = ax_a.bar(x - w / 2, overall, width=w, color=colors_o, edgecolor="white", linewidth=0.5, label="Overall Mean (n=69)")
    b2 = ax_a.bar(x + w / 2, fam17, width=w, color=colors_f, edgecolor="#555555", linewidth=0.4, hatch="//", label="FamMacro-17 (17 domains)")
    for rect, val in zip(b1, overall):
        ax_a.text(rect.get_x() + rect.get_width() / 2, val + 0.008, f"{val:.3f}", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color="#222222")
    for rect, val in zip(b2, fam17):
        ax_a.text(rect.get_x() + rect.get_width() / 2, val + 0.008, f"{val:.3f}", ha="center", va="bottom", fontsize=6.7, color="#444444")
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([f"{DISPLAY_NAMES.get(m, m)}\n(+Z)" if m not in ("OST_Fuse", "PCA_Inductive") else DISPLAY_NAMES.get(m, m) for m in order], fontsize=7.6)
    ax_a.set_ylim(0, 0.44)
    ax_a.set_ylabel("Mean VUS-PR")
    ax_a.set_title("(a) Balanced-69 Complete 9-Model Comparison After Uniform Train-Only Z-Score (s=42)", loc="left", pad=8)
    ax_a.grid(axis="y", linestyle=":", alpha=0.4)
    ax_a.legend(fontsize=7.6, frameon=True, facecolor="white", edgecolor="#DDDDDD", loc="upper right")

    ax_b = fig.add_subplot(gs[1, 0])
    fr = ds["b69_all9_after_z"]["friedman_pr"]
    ranks = {m: models[m]["rank_pr"] for m in order}
    _draw_cd_panel(
        ax_b, ranks, fr["cd_005"],
        f"(b) Friedman-Nemenyi CD Diagram (n=69, k=9, $\\chi^2_F$={fr['chi2']:.2f}, $p$={fr['p']:.2e})",
        left_elbow=-0.1, right_elbow=9.15,
    )
    save_both(fig, out_dir, "fig3_balanced69_generalization")


def plot_fig4_precision_and_decoupling(ds: dict, db: dict, out_dir: Path) -> None:
    apply_style()
    fig = plt.figure(figsize=(13.6, 5.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.12, 1.05], wspace=0.37)

    # Panel (a): FP16 vs FP32 max |cos| sorted across Balanced-69
    ax_a = fig.add_subplot(gs[0, 0])
    c2 = db["block_2c_ost_b69"]
    worst_fn = max(c2.keys(), key=lambda k: c2[k]["fp16_amp_eval"]["max_abs_cos"])
    worst_cos = float(c2[worst_fn]["fp16_amp_eval"]["max_abs_cos"])
    worst_dpr = float(c2[worst_fn]["fp32_eval"]["vus_pr"] - c2[worst_fn]["fp16_amp_eval"]["vus_pr"])
    parts = worst_fn.split("_")
    worst_lbl = f"{parts[1]}_{parts[3]}" if len(parts) >= 4 else worst_fn[:12]

    c16 = np.array([max(v["fp16_amp_eval"]["max_abs_cos"], 1e-8) for v in c2.values()])
    c32 = np.array([max(v["fp32_eval"]["max_abs_cos"], 1e-8) for v in c2.values()])
    idx_s = np.argsort(c16)[::-1]
    c16_s, c32_s = c16[idx_s], c32[idx_s]
    xs = np.arange(len(c16_s))
    ax_a.semilogy(xs, c16_s, color=OI["vermillion"], linewidth=1.8, label=f"FP16 AMP eval (max {float(c16.max()):.2f})")
    ax_a.semilogy(xs, c32_s, color=OI["blue"], linewidth=1.5, linestyle="--", label=f"Strict FP32 eval (max {float(c32.max()):.4f})")
    ax_a.fill_between(xs, c32_s, c16_s, where=(c16_s > c32_s), color=OI["vermillion"], alpha=0.10)
    ax_a.annotate(f"{worst_lbl}: cos={worst_cos:.2f}\n($\\Delta$PR {worst_dpr:+.3f})", xy=(0, worst_cos), xytext=(12, 0.30),
                  fontsize=6.9, color=OI["vermillion"], fontweight="bold",
                  arrowprops=dict(arrowstyle="->", color=OI["vermillion"], lw=0.9))
    ax_a.set_ylim(5e-9, 2.5)
    ax_a.set_xlabel("Balanced-69 Series Rank (sorted by FP16)")
    ax_a.set_ylabel("$\\max\\,|\\cos(e_\\perp, e_\\parallel)|$ (log)", labelpad=6)
    ax_a.set_title("(a) Orthogonality Leakage (n=69)", loc="left", pad=8)
    ax_a.grid(axis="y", linestyle=":", alpha=0.4)
    ax_a.legend(fontsize=6.9, frameon=True, facecolor="white", edgecolor="#DDDDDD", loc="lower left")

    # Panel (b): Precision x Damping Interaction on Primary-20
    ax_b = fig.add_subplot(gs[0, 1])
    pt = ds["precision_and_timing"]["p20_chunk512"]
    cats = ["Cauchy\n(float64)", "Cauchy\n(float32)", "Gauss. Quad.\n(float64)", "Gauss. Quad.\n(float32)"]
    v32 = [pt["fp32_cauchy_f64"], pt["fp32_cauchy_f64"], pt["fp32_grms_f64"], pt["fp32_grms_f32"]]
    v16 = [pt["fp16_cauchy_f64"], pt["fp16_cauchy_f64"], pt["fp16_grms_f64"], pt["fp16_grms_f32"]]
    x = np.arange(len(cats))
    w = 0.36
    b1 = ax_b.bar(x - w / 2, v32, width=w, color=OI["blue"], edgecolor="white", label="Strict FP32 eval")
    b2 = ax_b.bar(x + w / 2, v16, width=w, color=OI["vermillion"], edgecolor="white", label="FP16 AMP eval")
    for r, v in zip(b1, v32):
        ax_b.text(r.get_x() + r.get_width() / 2, v + 0.006, f"{v:.3f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold")
    for r, v in zip(b2, v16):
        ax_b.text(r.get_x() + r.get_width() / 2, v + 0.006, f"{v:.3f}", ha="center", va="bottom", fontsize=6.9)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(cats, fontsize=7.6)
    ax_b.set_ylim(0.46, 0.675)
    ax_b.set_ylabel("Mean VUS-PR (Primary-20)")
    ax_b.set_title("(b) Precision $\\times$ Damping (n=20)", loc="left", pad=8)
    ax_b.grid(axis="y", linestyle=":", alpha=0.4)
    ax_b.legend(fontsize=7.0, frameon=True, facecolor="white", edgecolor="#DDDDDD", loc="upper right", ncol=1)

    # Panel (c): Fair Z-Score Decoupling (80/20 split, seed=42)
    ax_c = fig.add_subplot(gs[0, 2])
    fd = ds["fair_decoupling_p20"]
    ms = ["CNN", "LSTMAD", "AutoEncoder"]
    x_c = np.arange(len(ms))
    wc = 0.27
    nat = [fd[m]["native_pr"] for m in ms]
    c1d = [fd[m]["cal1d_pr"] for m in ms]
    fus = [fd[m]["pca2d_fused_pr"] for m in ms]
    ost_p = fd["OST_Fuse_s42"]["vus_pr"]
    ax_c.axhline(ost_p, color=OI["vermillion"], linestyle="--", linewidth=1.3, label=f"OST-Fuse ({ost_p:.4f})")
    r1 = ax_c.bar(x_c - wc, nat, width=wc, color=OI["gray"], label="Native (+Z)")
    r2 = ax_c.bar(x_c, c1d, width=wc, color=OI["sky"], label="+ 1D Cal.")
    r3 = ax_c.bar(x_c + wc, fus, width=wc, color=OI["green"], label="PCA(2D) + Model (+Z)")
    for bars in (r1, r2, r3):
        for rect in bars:
            v = rect.get_height()
            ax_c.text(rect.get_x() + rect.get_width() / 2, v + 0.010, f"{v:.4f}",
                      ha="center", va="bottom", fontsize=5.9, rotation=90)
    ax_c.set_xticks(x_c)
    ax_c.set_xticklabels(["CNN\n(Z-score)", "LSTMAD\n(Z-score)", "AutoEncoder\n(Z-score)"], fontsize=7.6)
    ax_c.set_ylim(0.0, 0.80)
    ax_c.set_ylabel("Mean VUS-PR (80/20 Split)")
    ax_c.set_title("(c) Fair Z-Score Decoupling (n=20)", loc="left", pad=8)
    ax_c.grid(axis="y", linestyle=":", alpha=0.4)
    ax_c.legend(fontsize=6.5, frameon=True, facecolor="white", edgecolor="#DDDDDD", loc="upper center", ncol=2)

    save_both(fig, out_dir, "fig4_precision_and_decoupling")


def plot_fig5_ablation_and_sensitivity(ds: dict, sens: dict, out_dir: Path) -> None:
    apply_style()
    fig = plt.figure(figsize=(13.0, 4.8))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 0.95, 0.95], wspace=0.33)

    # Panel (a): Holm-corrected 3-seed Ablations (Dedup-17 vs Balanced-69) with paired SEM bars
    ax_a = fig.add_subplot(gs[0, 0])
    keys = ["UnprojTemporal_Retrained_f64", "GaussianRMS_f64", "UnprojFusion_Retrained_f64"]
    lbls = ["Unproj. Temporal\n(retrained)", "Gaussian Quad.\n($\\nu\\to\\infty$, f64)", "Unproj. Dual\nFusion (retrained)"]
    d17 = [ds["ablations_dedup17_holm"][k]["delta_vs_ost"] for k in keys]
    p17 = [ds["ablations_dedup17_holm"][k]["p_holm"] for k in keys]
    e17 = [ds["ablations_dedup17_holm"][k].get("paired_sem", 0.0) for k in keys]
    b69 = [ds["ablations_b69_holm"][k]["delta_vs_ost"] for k in keys]
    p69 = [ds["ablations_b69_holm"][k]["p_holm"] for k in keys]
    e69 = [ds["ablations_b69_holm"][k].get("paired_sem", 0.0) for k in keys]
    y = np.arange(len(keys))[::-1]
    h = 0.34
    def _fmt_delta(v: float) -> str:
        return f"{v:+.4f}" if abs(v) < 0.001 else f"{v:+.3f}"

    for yi, dv17, pv17, ev17, dv69, pv69, ev69 in zip(y, d17, p17, e17, b69, p69, e69):
        ax_a.barh(yi + h / 2, dv17, xerr=ev17, height=h, color=OI["blue"], hatch="" if pv17 < 0.05 else "//",
                  edgecolor="#222222", linewidth=0.5, error_kw=dict(ecolor="#222222", lw=1.0, capsize=2.6))
        ax_a.barh(yi - h / 2, dv69, xerr=ev69, height=h, color=OI["orange"], hatch="" if pv69 < 0.05 else "//",
                  edgecolor="#222222", linewidth=0.5, error_kw=dict(ecolor="#222222", lw=1.0, capsize=2.6))
        tx17 = min(dv17 - ev17 - 0.005, -0.006)
        tx69 = min(dv69 - ev69 - 0.005, -0.006)
        ax_a.text(tx17, yi + h / 2, f"{_fmt_delta(dv17)} (p={pv17:.3f}{'*' if pv17<0.05 else ''})", ha="right", va="center", fontsize=6.9, fontweight="bold" if pv17 < 0.05 else "normal",
                  bbox=dict(facecolor="white", edgecolor="none", pad=0.4, alpha=0.82))
        ax_a.text(tx69, yi - h / 2, f"{_fmt_delta(dv69)} (p={pv69:.3f})", ha="right", va="center", fontsize=6.9,
                  bbox=dict(facecolor="white", edgecolor="none", pad=0.4, alpha=0.82))
    ax_a.axvline(0.0, color="#222222", linewidth=1.0)
    ax_a.set_yticks(y)
    ax_a.set_yticklabels(lbls, fontsize=7.9)
    ax_a.set_xlim(-0.295, 0.025)
    ax_a.set_xticks([-0.24, -0.18, -0.12, -0.06, 0.00])
    ax_a.set_xlabel("$\\Delta$ VUS-PR vs. Full Probe (3-seed, $\\pm$SEM)")
    ax_a.set_title("(a) Holm-Corrected Ablations", loc="left", pad=8)
    ax_a.grid(axis="x", linestyle=":", alpha=0.4)
    ax_a.legend(
        handles=[
            Patch(facecolor=OI["blue"], edgecolor="#222222", label="Dedup-17"),
            Patch(facecolor=OI["orange"], edgecolor="#222222", label="Balanced-69"),
            Patch(facecolor="white", edgecolor="#222222", label="Solid: $p_{\\mathrm{holm}} < 0.05$"),
            Patch(facecolor="white", edgecolor="#222222", hatch="//", label="Hatched: n.s."),
        ],
        fontsize=7.4, frameon=True, facecolor="white", edgecolor="#DDDDDD", loc="lower left",
    )

    # Panel (b) & (c): Sensitivity on signal-deduplicated Dedup-17 (exclude 3 twins)
    twins = {"MSL_3", "Exathlon_3", "Exathlon_5"}

    def sweep_means_dedup17(cfg_list):
        d_m, u_m, a_m = [], [], []
        for ck in cfg_list:
            dv = [v["sweeps"][ck]["vus_pr"] for k, v in sens["datasets"].items() if k not in twins and v["split_group"] == "dev_10"]
            uv = [v["sweeps"][ck]["vus_pr"] for k, v in sens["datasets"].items() if k not in twins and v["split_group"] == "unseen_10"]
            av = [v["sweeps"][ck]["vus_pr"] for k, v in sens["datasets"].items() if k not in twins]
            d_m.append(float(np.mean(dv)))
            u_m.append(float(np.mean(uv)))
            a_m.append(float(np.mean(av)))
        return d_m, u_m, a_m

    ax_b = fig.add_subplot(gs[0, 1])
    nu_fin = ["nu_0.5", "nu_1.0", "nu_2.0", "nu_5.0"]
    nu_all = nu_fin + ["nu_inf_Gaussian"]
    dm, um, am = sweep_means_dedup17(nu_all)
    x_fin = np.log2([0.5, 1.0, 2.0, 5.0])
    x_inf = 3.55
    x_brk = 2.95
    ax_b.plot(x_fin, am[:4], marker="o", color=OI["vermillion"], linewidth=2.0, label="Dedup-17 (n=17)")
    ax_b.plot(x_fin, dm[:4], marker="s", color=OI["blue"], linewidth=1.4, linestyle="--", label="Dev-10 (n=10)")
    ax_b.plot(x_fin, um[:4], marker="^", color=OI["green"], linewidth=1.4, linestyle=":", label="Unseen-7 (n=7)")
    # Plot infinity across explicit broken-axis separator
    ax_b.axvline(x_brk, color="#888888", linestyle="--", linewidth=0.9, alpha=0.75)
    ax_b.plot([x_inf], [am[4]], marker="o", color=OI["vermillion"], markersize=6.5)
    ax_b.plot([x_inf], [dm[4]], marker="s", color=OI["blue"], markersize=5.8)
    ax_b.plot([x_inf], [um[4]], marker="^", color=OI["green"], markersize=6.0)
    ax_b.text(x_brk, 0.377, "//", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#555555",
              bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    ax_b.set_xticks(list(x_fin) + [x_inf])
    ax_b.set_xticklabels(["0.5", "1.0", "2.0", "5.0", "$\\infty$"], fontsize=8.0)
    ax_b.set_xlim(-1.35, 3.95)
    ax_b.set_ylim(0.38, 0.62)
    ax_b.set_xlabel("Student-$t$ d.o.f. $\\nu$ (log$_2$ finite; break to $\\infty$)")
    ax_b.set_ylabel("Mean VUS-PR (s=42, Dedup-17)")
    ax_b.set_title("(b) Tail Damping (Dedup-17)", loc="left", pad=8)
    ax_b.grid(linestyle=":", alpha=0.4)
    ax_b.legend(fontsize=6.7, frameon=True, facecolor="white", edgecolor="#DDDDDD", loc="lower left")

    ax_c = fig.add_subplot(gs[0, 2])
    r_keys = ["rank_0.10", "default_r0.25_L100_d64", "rank_0.50", "rank_0.75"]
    dm, um, am = sweep_means_dedup17(r_keys)
    xc = np.array([0.10, 0.25, 0.50, 0.75])
    ax_c.plot(xc, am, marker="o", color=OI["vermillion"], linewidth=2.0, label="Dedup-17 (n=17)")
    ax_c.plot(xc, dm, marker="s", color=OI["blue"], linewidth=1.4, linestyle="--", label="Dev-10 (n=10)")
    ax_c.plot(xc, um, marker="^", color=OI["green"], linewidth=1.4, linestyle=":", label="Unseen-7 (n=7)")
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(["0.10", "0.25", "0.50", "0.75"], fontsize=8.0)
    ax_c.set_xlim(0.04, 0.81)
    ax_c.set_ylim(0.38, 0.62)
    ax_c.set_xlabel("Subspace rank ratio $\\rho = r/D$")
    ax_c.set_title("(c) Rank Ratio (Dedup-17)", loc="left", pad=8)
    ax_c.grid(linestyle=":", alpha=0.4)

    save_both(fig, out_dir, "fig5_ablation_and_sensitivity")


def plot_fig6_efficiency_pareto(ds: dict, summary_tables: dict, dp20: dict, out_dir: Path) -> None:
    apply_style()
    eff_old = summary_tables["primary20_efficiency_s42"]
    b1b = dp20["block_1b_zscore_p20"]
    c512 = dp20["block_1d_precision"]["ost_chunk512_p20"]
    c0 = dp20["block_1d_precision"]["ost_chunk0_p20"]

    ost_c512_sec = float(np.mean([v["fp32_eval"]["total_sec"] for v in c512.values()]))
    ost_c512_pr = float(np.mean([v["fp32_eval"]["cauchy_f64"]["vus_pr"] for v in c512.values()]))
    ost_c512_vr = float(np.max([v["fp32_eval"]["peak_vram_mb"] for v in c512.values()]))
    # Independent strict-FP32 VUS-PR for unchunked mode (no proxy reuse)
    ost_c0_sec = float(np.mean([v["fp32_eval"]["total_sec"] for v in c0.values()]))
    ost_c0_pr = float(np.mean([v["fp32_eval"]["cauchy_f64"]["vus_pr"] for v in c0.values()]))
    ost_c0_vr = float(np.max([v["fp32_eval"]["peak_vram_mb"] for v in c0.values()]))

    points = [
        ("OST-Fuse (chunk=512)", ost_c512_sec, ost_c512_pr, ost_c512_vr, OI["vermillion"], "o"),
        ("OST-Fuse (unchunked)", ost_c0_sec, ost_c0_pr, ost_c0_vr, OI["orange"], "s"),
    ]
    # Non-block_1b Z-score / CPU / external baselines from summary_tables.json (matched to Table 11)
    for m_key, disp, is_cpu, col in [
        ("PCA_Inductive", "PCA (Ind.)", True, OI["gray"]),
        ("CNN_ZScore", "CNN (+Z)", False, OI["blue"]),
        ("LSTMAD_ZScore", "LSTMAD (+Z)", False, OI["sky"]),
        ("PCA", "PCA (trans.)", True, OI["green"]),
        ("CATCH", "CATCH", False, OI["purple"]),
    ]:
        if m_key not in eff_old:
            continue
        e = eff_old[m_key]
        pr_val = float(summary_tables["primary20_s42_table"][m_key]["vus_pr"])
        points.append((disp, float(e["sec_mean"]), pr_val, 0.0 if is_cpu else float(e["vram_max_mb"]), col, "D" if is_cpu else "o"))

    # All 7 remaining neural baselines strictly from Z-score sweep block_1b_zscore_p20 (matched to Table 11)
    for m_key, disp, col in [
        ("OmniAnomaly", "Omni (+Z)", "#4F7CAC"),
        ("USAD", "USAD (+Z)", "#4F7CAC"),
        ("TranAD", "TranAD (+Z)", "#4F7CAC"),
        ("AutoEncoder", "AE (+Z)", "#6D7C8C"),
        ("TimesNet", "TimesNet (+Z)", "#6D7C8C"),
        ("FITS", "FITS (+Z)", "#6D7C8C"),
        ("AnomalyTransformer", "AT (+Z)", "#888888"),
    ]:
        if m_key not in b1b:
            continue
        vals = list(b1b[m_key].values())
        sec_m = float(np.mean([v["runtime_sec"] for v in vals]))
        pr_m = float(np.mean([v["vus_pr"] for v in vals]))
        vr_m = float(np.max([v["peak_vram_mb"] for v in vals]))
        points.append((disp, sec_m, pr_m, vr_m, col, "o"))

    def _vram_size(vr: float, mk: str) -> float:
        return 62.0 if mk == "D" else float(max(42.0, min(420.0, 32.0 + 0.052 * vr)))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.4), gridspec_kw={"width_ratios": [1.14, 1.0], "wspace": 0.25})
    for ax, xlim, ylim, title in [
        (ax1, (0.0055, 1100), (0.07, 0.68), "(a) Full Log-Scale Overview (Primary-20, s=42)"),
        (ax2, (2.4, 24.0), (0.42, 0.655), "(b) Zoom: High-Accuracy Cluster (2.4-24 s)"),
    ]:
        for name, t, pr, vr, col, mk in points:
            sz = _vram_size(vr, mk)
            ax.scatter([t], [pr], s=sz, c=col, marker=mk, edgecolor="#222222", linewidth=0.75, alpha=0.88,
                       zorder=5 if "chunk=512" in name else 4)
        ax.set_xscale("log")
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_xlabel("Mean Per-Series Runtime (s, log scale)")
        ax.set_ylabel("Mean VUS-PR (All-20, Z-score)")
        ax.set_title(title, loc="left", pad=8)
        ax.grid(True, which="major", linestyle=":", alpha=0.45)

    # Clean non-colliding tick labels on zoom panel (b)
    ax2.xaxis.set_major_locator(FixedLocator([2.5, 3, 4, 5, 7, 10, 15, 20]))
    ax2.xaxis.set_minor_locator(NullLocator())
    ax2.xaxis.set_major_formatter(ScalarFormatter())
    ax2.ticklabel_format(axis="x", style="plain")
    ax2.set_xticklabels(["2.5", "3", "4", "5", "7", "10", "15", "20"])

    # Label ALL 14 plotted points cleanly on (a)
    offs_a = {
        "OST-Fuse (chunk=512)": (10, 14), "OST-Fuse (unchunked)": (-96, 16),
        "PCA (Ind.)": (7, 8), "PCA (trans.)": (10, -4), "CATCH": (-44, 14),
        "CNN (+Z)": (-52, 10), "LSTMAD (+Z)": (10, -14), "AT (+Z)": (8, 8),
        "TimesNet (+Z)": (10, -6), "FITS (+Z)": (8, -16),
        "USAD (+Z)": (-56, -12), "AE (+Z)": (9, -8), "Omni (+Z)": (-54, 12), "TranAD (+Z)": (-64, -22),
    }
    for name, t, pr, vr, col, mk in points:
        if name in offs_a:
            ax1.annotate(
                name, (t, pr), xytext=offs_a[name], textcoords="offset points", fontsize=6.4,
                color=OI["vermillion"] if "OST-Fuse" in name else "#222222",
                fontweight="bold" if ("OST-Fuse" in name or name == "CNN (+Z)") else "normal",
                arrowprops=dict(arrowstyle="-", color="#777777", lw=0.6, alpha=0.7),
            )
    vram_handles = [
        Line2D([0], [0], marker="D", color="w", markerfacecolor=OI["gray"], markeredgecolor="#222222", markersize=6.5, label="CPU (0 MB)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#CCCCCC", markeredgecolor="#222222", markersize=np.sqrt(_vram_size(50, "o")), label="50 MB VRAM"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#CCCCCC", markeredgecolor="#222222", markersize=np.sqrt(_vram_size(500, "o")), label="500 MB VRAM"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#CCCCCC", markeredgecolor="#222222", markersize=np.sqrt(_vram_size(2000, "o")), label="2,000 MB VRAM"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#CCCCCC", markeredgecolor="#222222", markersize=np.sqrt(_vram_size(7600, "o")), label="7,600 MB VRAM"),
    ]
    ax1.legend(handles=vram_handles, title="Peak VRAM (area)", title_fontsize=6.6, fontsize=6.4,
               loc="lower left", frameon=True, facecolor="white", edgecolor="#DDDDDD", labelspacing=0.65, borderpad=0.55)

    # Clear zoom labels on (b) with ALL Z-score models inside (2.4-24s, 0.42-0.655)
    offs_b = {
        "OST-Fuse (chunk=512)": (10, 12), "OST-Fuse (unchunked)": (-104, 10),
        "CNN (+Z)": (-32, 16), "LSTMAD (+Z)": (10, -16), "PCA (trans.)": (-46, -16),
        "Omni (+Z)": (-10, 18), "USAD (+Z)": (10, 8), "TranAD (+Z)": (-52, -20), "TimesNet (+Z)": (-28, -14),
    }
    for name, t, pr, vr, col, mk in points:
        if 2.4 <= t <= 24.0 and 0.42 <= pr <= 0.655 and name in offs_b:
            ax2.annotate(
                name, (t, pr), xytext=offs_b[name], textcoords="offset points", fontsize=7.0,
                color=OI["vermillion"] if "OST-Fuse" in name else "#222222",
                fontweight="bold" if ("OST-Fuse" in name or name == "CNN (+Z)") else "normal",
                arrowprops=dict(arrowstyle="-", color="#777777", lw=0.6, alpha=0.75),
            )
    ax2.legend(
        handles=[
            Line2D([0], [0], marker="o", color="w", markerfacecolor=OI["vermillion"], markeredgecolor="#222222", markersize=7.2, label=f"OST-Fuse (chunk=512, {ost_c512_vr:.0f} MB)"),
            Line2D([0], [0], marker="s", color="w", markerfacecolor=OI["orange"], markeredgecolor="#222222", markersize=7.8, label=f"OST-Fuse (unchunked, {ost_c0_vr:,.0f} MB)"),
        ],
        fontsize=6.6, loc="lower left", frameon=True, facecolor="white", edgecolor="#DDDDDD",
    )

    save_both(fig, out_dir, "fig6_efficiency_pareto")


def plot_fig7_case_studies(traces: dict, out_dir: Path) -> None:
    apply_style()
    cases = [("SMAP", "(a) SMAP (temporal-dominant)"), ("Daphnet", "(b) Daphnet (balanced trade-off)"), ("SMD_2", "(c) SMD_2 (joint cueing)")]
    fig, axes = plt.subplots(3, 2, figsize=(12.0, 7.9), gridspec_kw={"width_ratios": [1.35, 1.0], "hspace": 0.48, "wspace": 0.22})
    for r_i, (tag, title) in enumerate(cases):
        tr = traces["datasets"][tag]
        t = np.asarray(tr["t"])
        y = np.asarray(tr["label"])
        ep = np.asarray(tr["e_perp_log"])
        ea = np.asarray(tr["e_par_log"])
        sc = np.asarray(tr["score"])
        pos = np.where(y > 0)[0]
        if len(pos) > 0:
            c = pos[len(pos) // 2]
            span = max(80, len(t) // 8)
            z0, z1 = max(0, c - span), min(len(t) - 1, c + span)
        else:
            z0, z1 = 0, len(t) - 1
        for c_i, (sl, sub_t) in enumerate([(slice(None), "Full Test Stream"), (slice(z0, z1), "Zoomed Anomaly Window")]):
            ax = axes[r_i, c_i]
            tt = t[sl]
            ax.fill_between(tt, 0, np.max(sc[sl]) * 1.08 + 1e-3, where=(y[sl] > 0), color=OI["orange"], alpha=0.22, step="mid", label="Ground-truth anomaly")
            ax.plot(tt, ep[sl], color=OI["blue"], linewidth=1.0, alpha=0.9, label="Subspace branch ($S^\\perp$)")
            ax.plot(tt, ea[sl], color=OI["green"], linewidth=1.0, alpha=0.9, label="Temporal branch ($S$)")
            ax.plot(tt, sc[sl], color=OI["vermillion"], linewidth=1.25, label="Fused score $S_{\\mathrm{OST}}(t)$")
            if c_i == 0:
                ax.set_ylabel("Log-Energy Score", fontsize=8.0)
                ax.set_title(f"{title} - {sub_t}", loc="left", fontsize=8.9, pad=5)
            else:
                ax.set_title(f"{tag} - {sub_t}", loc="left", fontsize=8.9, pad=5)
            if r_i == 2:
                ax.set_xlabel("Test Timestamp $t$", fontsize=8.2)
            ax.grid(axis="y", linestyle=":", alpha=0.35)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.subplots_adjust(top=0.89)
    fig.legend(handles, labels, ncol=4, fontsize=8.0, loc="upper center", bbox_to_anchor=(0.5, 0.985), frameon=True, facecolor="white", edgecolor="#DDDDDD")
    save_both(fig, out_dir, "fig7_orthogonal_case_studies")


def main():
    parser = argparse.ArgumentParser(description="Generate all diagnostic manuscript figures (PDF + 600 dpi PNG).")
    parser.add_argument("--results-dir", default="./results")
    parser.add_argument("--out-dir", default="../paper/figures")
    args = parser.parse_args()
    rd, od = Path(args.results_dir), Path(args.out_dir)

    ds = json.loads((rd / "diagnostic_summary.json").read_text(encoding="utf-8"))
    wd = json.loads((rd / "wrapper_audit_and_dedup200.json").read_text(encoding="utf-8"))
    db = json.loads((rd / "diagnostic_b69_full.json").read_text(encoding="utf-8"))
    dp20 = json.loads((rd / "diagnostic_p20_full.json").read_text(encoding="utf-8"))
    sens = json.loads((rd / "sensitivity_280.json").read_text(encoding="utf-8"))
    st = json.loads((rd / "summary_tables.json").read_text(encoding="utf-8"))
    traces = json.loads((rd / "primary_20_case_traces.json").read_text(encoding="utf-8"))

    plot_fig2_zscore_paradox(ds, wd, od)
    plot_fig3_balanced69_generalization(ds, od)
    plot_fig4_precision_and_decoupling(ds, db, od)
    plot_fig5_ablation_and_sensitivity(ds, sens, od)
    plot_fig6_efficiency_pareto(ds, st, dp20, od)
    plot_fig7_case_studies(traces, od)
    print("Generated all 6 diagnostic figures (PDF + 600 dpi PNG) in", od)


if __name__ == "__main__":
    main()
