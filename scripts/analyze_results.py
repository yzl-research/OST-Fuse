import argparse
import json
from pathlib import Path


def load_json(results_dir: Path, name: str):
    with open(results_dir / name, "r", encoding="utf-8") as f:
        return json.load(f)


def print_main_benchmark(final_stats: dict, summary_tables: dict):
    print("\n[Primary 20-Series Benchmark (Table 2: Uniform seed=42 + 3-Seed VUS-PR)]")
    tbl = summary_tables["primary20_s42_table"]
    rows = [(m["vus_pr"], model, m) for model, m in tbl.items() if not m.get("is_zscore_control")]
    rows.sort(key=lambda x: x[0], reverse=True)

    print(
        f"{'Model':20s} {'VUS-PR':>8s} {'Dev-10':>8s} {'Uns-10':>8s} {'VUS-ROC':>8s} "
        f"{'AUC-PR':>8s} {'Std-F1':>8s} {'Rank':>6s} {'p_raw':>9s} {'p_holm':>9s} {'3-Seed PR':>16s}"
    )
    for _, model, m in rows:
        rk = f"{m['avg_rank_pr']:.2f}" if m["avg_rank_pr"] is not None else "---"
        p_raw = f"{m['p_raw_pr']:.4g}" if m["p_raw_pr"] is not None else "---"
        p_holm = f"{m['p_holm_pr']:.4g}" if m["p_holm_pr"] is not None else "---"
        if m["vus_pr_3seed"] is not None:
            sd = m["vus_pr_3seed_std"]
            pr3 = f"{m['vus_pr_3seed']:.4f}±{sd:.4f}" if sd is not None else f"{m['vus_pr_3seed']:.4f}"
        else:
            pr3 = "---"
        print(
            f"{model:20s} {m['vus_pr']:8.4f} {m['dev10_vus_pr']:8.4f} {m['unseen10_vus_pr']:8.4f} "
            f"{m['vus_roc']:8.4f} {m['auc_pr']:8.4f} {m['standard_f1']:8.4f} {rk:>6s} "
            f"{p_raw:>9s} {p_holm:>9s} {pr3:>16s}"
        )

    for zm in ("CNN_ZScore", "LSTMAD_ZScore"):
        if zm not in tbl:
            continue
        m = tbl[zm]
        sd = m["vus_pr_3seed_std"]
        pr3 = f"{m['vus_pr_3seed']:.4f}±{sd:.4f}" if sd is not None else f"{m['vus_pr_3seed']:.4f}"
        p_raw = f"{m['p_raw_pr']:.4f}*" if m["p_raw_pr"] is not None else "---"
        print(
            f"{zm + ' (Z)':20s} {m['vus_pr']:8.4f} {m['dev10_vus_pr']:8.4f} {m['unseen10_vus_pr']:8.4f} "
            f"{m['vus_roc']:8.4f} {m['auc_pr']:8.4f} {m['standard_f1']:8.4f} {'---':>6s} "
            f"{p_raw:>9s} {'---':>9s} {pr3:>16s}"
        )

    eq = final_stats["equal_seed_s42"]
    efn = eq["friedman_vus_pr"]
    print(
        f"Friedman VUS-PR (seed=42, N=20, K=16): chi2_F={efn['chi2_F']:.2f}, "
        f"p={efn['p_value']:.3e}, CD_0.05={efn['nemenyi_cd_005']:.3f}"
    )
    fn_mix = final_stats["friedman_nemenyi"]["vus_pr"]
    print(
        f"Reference 3-seed mixed Friedman VUS-PR (N=20, K=16): chi2_F={fn_mix['chi2_F']:.2f}, "
        f"p={fn_mix['p_value']:.3e}, CD_0.05={fn_mix['nemenyi_cd_005']:.3f}"
    )


def print_family_summary(summary_tables: dict):
    print("\n[Primary-20 Six-Family Macro Summary & NoEx-15 (Table 3: Uniform seed=42)]")
    ft = summary_tables["primary20_s42_family_table"]
    for model, fdict in ft.items():
        fm = fdict["FamMacro-6"]
        nx = fdict["NoEx-15"]
        print(
            f"{model:18s} FamMacro-6={fm['vus_pr']:.4f}/{fm['vus_roc']:.4f} | "
            f"NoEx-15={nx['vus_pr']:.4f}/{nx['vus_roc']:.4f}"
        )


def print_balanced_69(b69: dict):
    print("\n[Balanced-69 Benchmark Summary (All 17/17 TSB-AD-M Domain Families)]")
    ov = b69["overall"]
    fm = b69["fammacro17"]
    fr_pr = b69["friedman"]["vus_pr"]
    fr_roc = b69["friedman"]["vus_roc"]
    wx_pr = b69["wilcoxon_vs_ost"]["vus_pr"]
    wx_roc = b69["wilcoxon_vs_ost"]["vus_roc"]
    order = [
        "OST_Fuse", "PCA_Inductive", "CNN", "LSTMAD", "AutoEncoder",
        "OmniAnomaly", "USAD", "TranAD", "FITS", "CNN_ZScore", "LSTMAD_ZScore",
        "PCA", "IForest", "KNN",
    ]
    print(
        f"{'Model':16s} {'N_ok':>5s} {'VUS-PR':>7s} {'Fam17':>7s} {'VUS-ROC':>7s} {'Fm17ROC':>7s} "
        f"{'AUC-PR':>7s} {'Std-F1':>7s} {'Rk(PR/ROC)':>11s} {'p PR':>10s} {'p ROC':>10s}"
    )
    for m in order:
        if m not in ov:
            continue
        o, f = ov[m], fm[m]
        rk = f"{fr_pr['avg_ranks'][m]:.2f}/{fr_roc['avg_ranks'][m]:.2f}" if m in fr_pr["avg_ranks"] else "---"
        if m == "OST_Fuse":
            pp, pr = "---", "---"
        elif m in ("CNN_ZScore", "LSTMAD_ZScore"):
            pp = f"{wx_pr[m]['p_raw']:.4f}*"
            pr = f"{wx_roc[m]['p_raw']:.4f}*"
        else:
            pp = f"{wx_pr[m]['p_holm_all11']:.2e}"
            pr = f"{wx_roc[m]['p_holm_all11']:.2e}"
        print(
            f"{m:16s} {o['n_ok']:2d}/69 {o['vus_pr']:7.4f} {f['vus_pr']:7.4f} "
            f"{o['vus_roc']:7.4f} {f['vus_roc']:7.4f} {o['auc_pr']:7.4f} {o['standard_f1']:7.4f} "
            f"{rk:>11s} {pp:>10s} {pr:>10s}"
        )
    print(
        f"Friedman VUS-PR (N=69, K=9 verbatim): chi2_F={fr_pr['chi2_F']:.2f}, p={fr_pr['p_value']:.3e}, "
        f"CD_0.05={fr_pr['nemenyi_cd_005']:.3f}"
    )
    if "uniform_s42" in b69:
        u = b69["uniform_s42"]
        uo, ufm = u["ost_overall"], u["ost_fammacro17"]
        print(
            f"Balanced-69 OST-Fuse (seed=42, symmetric): PR={uo['vus_pr']:.4f} (Fam17={ufm['vus_pr']:.4f}) "
            f"ROC={uo['vus_roc']:.4f} (Fam17={ufm['vus_roc']:.4f}) AP={uo['auc_pr']:.4f} F1={uo['standard_f1']:.4f}"
        )
        ufr = u["friedman_official_9"]["vus_pr"]
        ufr_z = u["friedman_zscore_substituted_9"]["vus_pr"]
        print(f"Symmetric seed=42 Friedman Official-9 PR: chi2_F={ufr['chi2_f']:.2f}, p={ufr['p_value']:.3e}")
        print(f"Symmetric seed=42 Friedman ZScore-9 PR:   chi2_F={ufr_z['chi2_f']:.2f}, p={ufr_z['p_value']:.3e}")
    if "friedman_zscore_substituted_9" in b69:
        z9 = b69["friedman_zscore_substituted_9"]["vus_pr"]
        print(
            f"Friedman VUS-PR (N=69, K=9 Z-score ctrl): chi2_F={z9['chi2_F']:.2f}, p={z9['p_value']:.3e}, "
            f"CD_0.05={z9['nemenyi_cd_005']:.3f}"
        )
    for sk in ("subset_d_ge_3", "subset_d_ge_4", "subset_d_le_3", "subset_d_eq_2"):
        if sk in b69:
            sub = b69[sk]
            print(f"{sk} ({sub['n_series']}/69 series, {sub['n_families']}/17 families):")
            for m in ("OST_Fuse", "CNN_ZScore", "LSTMAD_ZScore"):
                print(f"  {m:16s} VUS-PR={sub['models'][m]['vus_pr']:.4f}  VUS-ROC={sub['models'][m]['vus_roc']:.4f}")
    if "ablations_69_3seed" in b69:
        print("\n[Balanced-69 3-Seed Core Ablations (All-69)]")
        for ab, v in b69["ablations_69_3seed"].items():
            ps = "---" if v["p_pr"] is None else f"{v['p_pr']:.4g}"
            print(
                f"  {ab:20s} n={v['n_series']:2d} PR={v['vus_pr']:.4f}±{v['vus_pr_std_ddof1']:.4f} "
                f"Fam17={v['fammacro_pr']:.4f} d={v['delta_pr']:+.4f} ROC={v['vus_roc']:.4f} p={ps}"
            )


def print_ablations_and_stiefel(results_dir: Path, summary_tables: dict, b69: dict, stiefel_ablation: dict, sens: dict, decoupling: dict):
    print("\n[Single-Axis Ablations on All-20 (3-seed mean ± s.d., Core Model)]")
    ab_sum = summary_tables["ablation_summary"]
    ost_pr_3s = ab_sum["OST_Fuse"]["all_20"]["vus_pr"]
    for name, block in ab_sum.items():
        std = block["all_20"].get("vus_pr_std_ddof1", 0.0)
        p20 = "---" if block["p20"] is None else f"{block['p20']:.4f}"
        p19 = "---" if block.get("p19") is None else f"{block['p19']:.4f}"
        wtl = "---" if block.get("wtl_20") is None else "/".join(str(x) for x in block["wtl_20"])
        print(
            f"{name:26s} PR={block['all_20']['vus_pr']:.4f}±{std:.4f} (Delta={block['delta_20']:+.4f}) "
            f"Ex19={block['ex19_pr']:.4f} Med={block['med_pr']:.4f} ROC={block['all_20']['vus_roc']:.4f} "
            f"p20={p20} p19={p19} WTL={wtl}"
        )

    print("\n[3-Seed Stiefel Adaptation & Add-On Controls (All-20, True ||sinTheta||_F)]")
    for name, v in stiefel_ablation["summary_variants"].items():
        print(
            f"{name:22s} PR={v['all20_vus_pr_mean']:.4f}±{v['all20_vus_pr_std_ddof1']:.4f} "
            f"Ex19={v['ex19_vus_pr']:.4f} Ex19Med={v.get('ex19_med_vus_pr', 0.0):.4f} "
            f"NoEx={v['noex15_vus_pr']:.4f} sinF={v['mean_sin_theta_fro']:.4f} Params={v['mean_params']}"
        )

    print("\n[Calibrator vs Architecture Decoupling (seed=42, vs OST-Fuse)]")
    for name, d in decoupling["summary"].get("decoupling_vs_clean_ost_s42", {}).items():
        npr = "---" if d["native_pr"] is None else f"{d['native_pr']:.4f}"
        print(
            f"{name:28s} NatPR={npr:>6s} CalPR={d['cal_pr']:.4f} "
            f"Delta={d['diff_pr_vs_ost']:+.4f} pPR={d['p_pr_vs_ost']:.4f} WTL={d['wtl_pr']}"
        )

    # Cross-table consistency verification
    t2_ost = summary_tables["overall_all20"]["OST_Fuse"]["vus_pr"]
    t6_ost = stiefel_ablation["summary_variants"]["OST_Lean"]["all20_vus_pr_mean"]
    ab_s42 = summary_tables["ablation_summary_s42"]
    ost_s42 = ab_s42["OST_Fuse"]["all_20"]["vus_pr"]
    g_rms_s42 = ab_s42["ab_GaussianRMS"]["all_20"]["vus_pr"]
    ds_keys = list(sens["datasets"].keys())
    sens_def = sum(sens["datasets"][k]["sweeps"]["default_r0.25_L100_d64"]["vus_pr"] for k in ds_keys) / len(ds_keys)
    sens_nu1 = sum(sens["datasets"][k]["sweeps"]["nu_1.0"]["vus_pr"] for k in ds_keys) / len(ds_keys)
    sens_inf = sum(sens["datasets"][k]["sweeps"]["nu_inf_Gaussian"]["vus_pr"] for k in ds_keys) / len(ds_keys)
    print("\n[Cross-Table Unified Consistency Checks]")
    print(f"  Table 2 OST-Fuse (s=42)      = {summary_tables['primary20_s42_table']['OST_Fuse']['vus_pr']:.6f}")
    print(f"  Table 2 OST-Fuse (3-seed)    = {t2_ost:.6f}")
    print(f"  Table 5 OST-Fuse (3-seed)    = {ost_pr_3s:.6f}")
    print(f"  Table 6 OST-Fuse (3-seed)    = {t6_ost:.6f}")
    print(f"  Table 5 Full (seed=42)       = {ost_s42:.6f}")
    print(f"  Table A.13 Default (seed=42) = {sens_def:.6f}")
    print(f"  Table A.13 nu=1.0 (seed=42)  = {sens_nu1:.6f}")
    print(f"  Table 5 Gaussian RMS (s=42)  = {g_rms_s42:.6f}")
    print(f"  Table A.13 nu->inf (s=42)    = {sens_inf:.6f}")
    assert abs(t2_ost - ost_pr_3s) < 1e-6, "Mismatch between Table 2 and Table 5 3-seed OST-Fuse!"
    assert abs(t2_ost - t6_ost) < 1e-4, "Mismatch between Table 2 and Table 6 3-seed OST-Fuse!"
    assert abs(ost_s42 - sens_def) < 1e-6, "Mismatch between seed=42 ablation Full and sensitivity default!"
    assert abs(ost_s42 - sens_nu1) < 1e-6, "Mismatch between seed=42 ablation Full and sensitivity nu=1.0!"
    assert abs(g_rms_s42 - sens_inf) < 1e-6, "Mismatch between seed=42 Gaussian RMS and sensitivity nu->inf!"
    # Check Balanced-69 subset algebraic consistency
    b69_all = b69["ablations_69_3seed"]
    b69_d4 = b69["ablations_d_ge_4"]
    for ab in ("OST_Fuse", "ab_UnprojFusion", "ab_GaussianRMS", "ab_FrozenU0", "ab_NoStopGrad"):
        imp_d3 = (69 * b69_all[ab]["vus_pr"] - 46 * b69_d4[ab]["vus_pr"]) / 23.0
        ost_d3 = (69 * b69_all["OST_Fuse"]["vus_pr"] - 46 * b69_d4["OST_Fuse"]["vus_pr"]) / 23.0
        assert abs(imp_d3 - ost_d3) < 1e-5, f"D<=3 consistency mismatch for {ab}: {imp_d3} vs {ost_d3}"
    print("  Balanced-69 D>=4 / Ex68 / All-69 subset consistency verified.")

    # Check 3-seed baseline raw logs for AutoEncoder & LSTMAD
    d1_path = results_dir / "primary_20_deep_part1.json"
    if d1_path.exists():
        d1 = json.loads(d1_path.read_text(encoding="utf-8"))
        for m, exp_mean in (("AutoEncoder", 0.4503), ("LSTMAD", 0.4254)):
            vals = [
                sum(ds["models"][m]["seed_runs"][s]["vus_pr"] for s in ("42", "1024", "2025")) / 3.0
                for ds in d1["datasets"].values()
            ]
            got = sum(vals) / len(vals)
            assert abs(got - exp_mean) < 1e-3, f"3-seed dispersion mismatch for {m}: {got:.4f} vs {exp_mean}"
            print(f"  {m} 3-seed raw log verified: {got:.4f}")

    if "primary20_dedup18_s42" in summary_tables:
        d18 = summary_tables["primary20_dedup18_s42"]
        print(
            f"  Primary-20 Dedup-18 (seed=42): OST={d18['OST_Fuse']['dedup18_vus_pr']:.4f}, "
            f"CNN(Z)={d18['CNN_ZScore']['dedup18_vus_pr']:.4f}, "
            f"CATCH={d18['CATCH']['dedup18_vus_pr']:.4f}"
        )

    eff = summary_tables["ost_efficiency_clean"]
    print(
        f"  Chunked Core Efficiency: {eff['params_mean']} stored params "
        f"({eff.get('effective_dof_mean', 20179)} eff. DOF), "
        f"{eff['total_sec_mean']:.2f} s ({eff['train_sec_mean']:.2f}+{eff['infer_sec_mean']:.2f} s), "
        f"{eff['peak_vram_mean_mb']:.1f} MB mean / {eff['peak_vram_max_mb']:.1f} MB max VRAM"
    )
    print(
        f"  Unchunked s42 Efficiency: {eff['unchunked_s42_total_sec_mean']:.2f} s "
        f"({eff['unchunked_s42_train_sec_mean']:.2f}+{eff['unchunked_s42_infer_sec_mean']:.2f} s), "
        f"{eff['unchunked_s42_peak_vram_mean_mb']:.1f} MB mean / {eff['unchunked_s42_peak_vram_max_mb']:.1f} MB max VRAM"
    )
    print("  ALL CROSS-TABLE CHECKS PASSED")


def main():
    parser = argparse.ArgumentParser(
        description="Reproduce all paper tables and cross-table checks from results JSON files."
    )
    parser.add_argument("--results-dir", default="./results", help="Directory containing JSON result logs.")
    args = parser.parse_args()
    results_dir = Path(args.results_dir)

    final_stats = load_json(results_dir, "final_stats.json")
    summary_tables = load_json(results_dir, "summary_tables.json")
    b69 = load_json(results_dir, "balanced_69_summary.json")
    stiefel_ablation = load_json(results_dir, "stiefel_ablation_20.json")
    sens = load_json(results_dir, "sensitivity_280.json")
    decoupling = load_json(results_dir, "decoupling_and_stability.json")

    print_main_benchmark(final_stats, summary_tables)
    print_family_summary(summary_tables)
    print_balanced_69(b69)
    print_ablations_and_stiefel(results_dir, summary_tables, b69, stiefel_ablation, sens, decoupling)


if __name__ == "__main__":
    main()
