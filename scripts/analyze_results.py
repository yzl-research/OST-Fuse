import argparse
import json
import os
from pathlib import Path


def load_json(results_dir: Path, name: str):
    path = results_dir / name
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def print_main_benchmark(final_stats: dict, summary_tables: dict):
    print("\n[All-20 Primary Benchmark Summary]")
    ranks = final_stats["friedman_nemenyi"]["vus_pr"]["avg_ranks"]
    wil_pr = final_stats["wilcoxon_vs_ost"]["vus_pr"]
    rows = []
    for model, m in summary_tables["overall_all20"].items():
        if model == "Sub_PCA":
            continue
        rows.append((ranks.get(model, 99.0), model, m))
    rows.sort(key=lambda x: x[0])

    print(f"{'Model':20s} {'VUS-PR':>8s} {'VUS-ROC':>8s} {'AUC-PR':>8s} {'Std-F1':>8s} {'Rank':>6s} {'p_holm':>9s}")
    for rk, model, m in rows:
        p_holm = "---"
        if model in wil_pr:
            p_holm = f"{wil_pr[model]['p_holm']:.4f}"
        print(
            f"{model:20s} {m['vus_pr']:8.4f} {m['vus_roc']:8.4f} "
            f"{m['auc_pr']:8.4f} {m['standard_f1']:8.4f} {rk:6.2f} {p_holm:>9s}"
        )

    fn = final_stats["friedman_nemenyi"]["vus_pr"]
    print(f"Friedman VUS-PR chi2_F={fn['chi2_F']:.2f}, p={fn['p_value']:.3e}, CD_0.05={fn['nemenyi_cd_005']:.3f}")


def print_family_summary(final_stats: dict):
    print("\n[Family-6 Macro Summary]")
    fams = ["SMD", "MSL", "SMAP", "SWaT", "Daphnet", "Exathlon"]
    models = ["OST_Fuse", "PCA", "CATCH", "PCA_Inductive", "AutoEncoder", "LSTMAD", "CNN", "IForest"]
    fam_tables = final_stats["family_tables"]
    for model in models:
        vals_pr = [fam_tables[f]["models"][model]["vus_pr"] for f in fams if model in fam_tables[f]["models"]]
        vals_roc = [fam_tables[f]["models"][model]["vus_roc"] for f in fams if model in fam_tables[f]["models"]]
        if vals_pr:
            print(f"{model:18s} FamMacro-6 VUS-PR={sum(vals_pr)/len(vals_pr):.4f}, VUS-ROC={sum(vals_roc)/len(vals_roc):.4f}")


def print_ablations_and_cross(summary_tables: dict, cross_summary: dict, pca_fix: dict):
    print("\n[Single-Axis Ablations on All-20 (seed=42)]")
    ab_sum = summary_tables["ablation_summary"]
    ost_pr = ab_sum["OST_Fuse"]["all_20"]["vus_pr"]
    for name, block in ab_sum.items():
        m = block["all_20"]
        delta = m["vus_pr"] - ost_pr
        print(f"{name:24s} VUS-PR={m['vus_pr']:.4f} (Delta={delta:+.4f}) VUS-ROC={m['vus_roc']:.4f}")
    no_dil = pca_fix["summary"]["all20"]["ab_NoDilation"]
    print(f"{'ab_NoDilation':24s} VUS-PR={no_dil['vus_pr']:.4f} (Delta={no_dil['vus_pr']-ost_pr:+.4f}) VUS-ROC={no_dil['vus_roc']:.4f}")

    print("\n[Cross-11 & Pooled-31 Generalization]")
    for model, m in cross_summary["cross11_summary"].items():
        p31 = cross_summary["pooled31_summary"].get(model, {})
        print(
            f"{model:18s} Cross-11 PR/ROC={m['vus_pr']:.4f}/{m['vus_roc']:.4f} | "
            f"Pooled-31 PR/ROC={p31.get('vus_pr', 0.0):.4f}/{p31.get('vus_roc', 0.0):.4f}"
        )


def main():
    parser = argparse.ArgumentParser(description="Print verified benchmark and statistical summaries from results JSON files.")
    parser.add_argument("--results-dir", default="./results", help="Directory containing JSON result logs.")
    args = parser.parse_args()
    results_dir = Path(args.results_dir)

    final_stats = load_json(results_dir, "final_stats.json")
    summary_tables = load_json(results_dir, "summary_tables.json")
    cross_summary = load_json(results_dir, "cross_domain_summary.json")
    pca_fix = load_json(results_dir, "pca_integer_rank_and_nodilation.json")

    print_main_benchmark(final_stats, summary_tables)
    print_family_summary(final_stats)
    print_ablations_and_cross(summary_tables, cross_summary, pca_fix)


if __name__ == "__main__":
    main()
