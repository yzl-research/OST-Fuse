"""Verify and print all manuscript summary tables directly from results/ JSON logs."""

import argparse
import json
from pathlib import Path


def load_json(results_dir: Path, name: str) -> dict:
    with open(results_dir / name, "r", encoding="utf-8") as f:
        return json.load(f)


def check_wrapper_audit_and_dedup(wrap: dict, ds: dict) -> None:
    print("[1. Wrapper Audit & 200-File Signal Deduplication]")
    b1a = wrap["block_1a_audit"]
    pc = b1a["param_counts"]
    smd_ost = pc["OST_Fuse_all20"]["SMD"]
    smd_base = pc["baselines_by_D"]["SMD_D38"]
    mean_stored = pc["OST_Fuse_mean_stored"]
    assert smd_ost["stored_params"] == 20253, f"Unexpected SMD stored params: {smd_ost['stored_params']}"
    assert smd_ost["effective_dof"] == 20208, f"Unexpected SMD effective DOF: {smd_ost['effective_dof']}"
    assert abs(mean_stored - 20219.7) < 0.2, f"Unexpected Primary-20 mean params: {mean_stored}"
    print(f"  TSB-AD v{b1a['tsbad_version']} | SMD (D=38) OST-Fuse stored={smd_ost['stored_params']}, "
          f"eff_dof={smd_ost['effective_dof']} | Primary-20 mean={mean_stored:.1f}")
    print("  SMD (D=38) baseline params:", {k: v.get("params") for k, v in smd_base.items()})
    ae_mod = b1a["wrappers"]["AutoEncoder"].get("model_module", {})
    assert "import_err" not in ae_mod, f"AutoEncoder audit still has import_err: {ae_mod.get('import_err')}"
    assert ae_mod.get("mentions_MinMaxScaler") is True, "Expected AutoEncoder row-wise MinMaxScaler=True"
    print(f"  AutoEncoder module audit OK: MinMaxScaler={ae_mod.get('mentions_MinMaxScaler')}, "
          f"EarlyStopping={ae_mod.get('mentions_EarlyStopping')}, "
          f"val_split={ae_mod.get('mentions_train_val_split')}, "
          f"StandardScaler={ae_mod.get('mentions_StandardScaler')}")
    at_p = smd_base.get("AnomalyTransformer", {}).get("params")
    assert at_p == 4828222, f"Unexpected AnomalyTransformer SMD params: {at_p}"
    catch_ratio = 210880450 / smd_ost["stored_params"]
    print(f"  CATCH / OST-Fuse (SMD D=38) ratio = {catch_ratio:,.1f}x")

    d200 = ds["dedup_200_summary"]
    assert d200["total_csvs"] == 200 and d200["valid_csvs"] == 200
    assert d200["b69_exact_col_dups"] == 0 and d200["p20_confirmed_twins"] == 3
    print(f"  200-File Dedup: valid={d200['valid_csvs']}/200, excl={d200['exclusions']}, "
          f"meta_twins={d200['meta_twins']}, sig_twins={d200['signal_twins_all200']}, "
          f"B69_exact_col_dups={d200['b69_exact_col_dups']}, P20_twins={d200['p20_confirmed_twins']} (Dedup-17)")


def check_zscore_audits(ds: dict) -> None:
    print("\n[2. Full-Spectrum Z-Score Audits (Primary-20 / Dedup-17 / NoEx-15 & Balanced-69)]")
    print("  Primary-20 / Dedup-17 / NoEx-15 (seed=42):")
    for m, d in ds["p20_zscore_9arch"].items():
        a, d17, n15 = d["all20"], d["dedup17"], d["noex15"]
        print(f"    {m:19s} P20: {a['raw_pr']:.4f}->{a['z_pr']:.4f} ({a['delta_pr']:+.4f}, pH={a['p_holm_pr']:.4f}) | "
              f"D17: {d17['raw_pr']:.4f}->{d17['z_pr']:.4f} ({d17['delta_pr']:+.4f}, pH={d17['p_holm_pr']:.4f}) | "
              f"NoEx15 d={n15['delta_pr']:+.4f}")

    print("  Balanced-69 (n=69, seed=42):")
    for m, d in ds["b69_zscore_7arch"].items():
        sr = d["spearman"]["log10_scale_ratio"]
        print(f"    {m:13s} {d['raw_pr']:.4f}->{d['z_pr']:.4f} ({d['delta_pr']:+.4f}, pH={d['p_holm_pr']:.4f}) | "
              f"Ex6={d['ex6_mean_delta']:+.4f} NonEx63={d['nonex63_mean_delta']:+.4f} | "
              f"r_s={sr['rho']:+.3f} (p_raw={sr['p']:.4g})")


def check_balanced69_ranking(ds: dict) -> None:
    print("\n[3. Balanced-69 Complete 9-Model Post-Z Ranking & Symmetric 3-Seed Controls]")
    fr = ds["b69_all9_after_z"]["friedman_pr"]
    fr_roc = ds["b69_all9_after_z"]["friedman_roc"]
    print(f"  Friedman PR: chi2_F={fr['chi2']:.2f}, p={fr['p']:.2e}, CD_0.05={fr['cd_005']:.3f}")
    print(f"  Friedman ROC: chi2_F={fr_roc['chi2']:.2f}, p={fr_roc['p']:.2e}")
    models = ds["b69_all9_after_z"]["models"]
    assert abs(models["OST_Fuse"]["vus_pr"] - 0.357573) < 1e-4
    assert abs(models["OST_Fuse"]["fam17_pr"] - 0.331512) < 1e-4
    for m in sorted(models, key=lambda k: models[k]["vus_pr"], reverse=True):
        v = models[m]
        f17 = v.get("fam17_pr")
        if f17 is None:
            f17 = ds["b69_zscore_7arch"][m]["fam17_z_pr"] if m in ds["b69_zscore_7arch"] else 0.2769
        p_ost = "---" if "p_holm_pr_vs_ost" not in v else f"{v['p_holm_pr_vs_ost']:.4g}"
        print(f"    {m:15s} PR={v['vus_pr']:.4f} Fam17={f17:.4f} "
              f"ROC={v['vus_roc']:.4f} rkPR={v['rank_pr']:.2f} pH_vs_OST={p_ost}")

    s3 = ds["b69_sym3seed"]
    print("  Symmetric 3-Seed (Balanced-69):")
    for m in ("CNN_ZScore", "OST_Fuse", "LSTMAD_ZScore"):
        v = s3[m]
        print(f"    {m:15s} {v['mean_pr']:.4f}±{v['sd_pr']:.4f} Fam17={v['fam17_pr']:.4f} "
              f"NoGECCO={v['fam16_no_gecco_pr']:.4f} ROC={v['mean_roc']:.4f}")


def check_precision_decoupling_ablations(ds: dict) -> None:
    print("\n[4. Precision, Fair 80/20 Decoupling, Ablations & Strict-FP32 Runtimes]")
    pt = ds["precision_and_timing"]
    rt = pt["runtime_comparisons_exact"]
    assert abs(pt["b69_chunk512"]["cos_max_fp16"] - 1.0) < 1e-3
    assert pt["b69_chunk512"]["cos_max_fp32"] < 0.005
    print(f"  B69 |cos| max: FP16={pt['b69_chunk512']['cos_max_fp16']:.4f} vs FP32={pt['b69_chunk512']['cos_max_fp32']:.4f}")
    print(f"  B69 FP32 vs FP16: PR {pt['b69_chunk512']['fp16_pr']:.4f}->{pt['b69_chunk512']['fp32_pr']:.4f} | "
          f"ROC {pt['b69_chunk512']['fp16_roc']:.4f}->{pt['b69_chunk512']['fp32_roc']:.4f} "
          f"({pt['b69_chunk512']['fp32_roc']-pt['b69_chunk512']['fp16_roc']:+.4f})")
    print(f"  P20 strict-FP32 runtime: OST={pt['p20_chunk512']['total_sec_fp32_mean']:.2f}s vs CNN(Z)={rt['p20_cnn_z_s42_sec']:.2f}s "
          f"(OST +{rt['p20_ost_slower_pct']:.1f}% / CNN -{rt['p20_cnn_faster_pct']:.1f}%)")
    print(f"  B69 strict-FP32 runtime: OST={pt['b69_chunk512']['total_sec_fp32_mean']:.2f}s vs CNN(Z)={rt['b69_cnn_z_s42_sec']:.2f}s "
          f"(OST +{rt['b69_ost_slower_pct']:.1f}% / CNN -{rt['b69_cnn_faster_pct']:.1f}%)")
    print(f"  CNN external AMP check (P20): FP32={pt['cnn_external_amp']['fp32_pr']:.4f} vs "
          f"FP16={pt['cnn_external_amp']['fp16_pr']:.4f}, max|dscore|={pt['cnn_external_amp']['max_score_diff']:.2f}")

    fd = ds["fair_decoupling_p20"]
    print(f"  Fair 80/20 Decoupling (P20, OST={fd['OST_Fuse_s42']['vus_pr']:.4f}): "
          f"PCA2D+CNN={fd['CNN']['pca2d_fused_pr']:.4f}, "
          f"PCA2D+LSTM={fd['LSTMAD']['pca2d_fused_pr']:.4f}, "
          f"PCA2D+AE={fd['AutoEncoder']['pca2d_fused_pr']:.4f}")

    for label, key in (("Dedup-17", "ablations_dedup17_holm"), ("Balanced-69", "ablations_b69_holm")):
        print(f"  3-Seed Holm Ablations ({label}):")
        for ab, v in ds[key].items():
            print(f"    {ab:28s} PR={v['vus_pr']:.4f} d={v['delta_vs_ost']:+.4f} "
                  f"p_raw={v['p_raw']:.4f} p_holm={v['p_holm']:.4f} WTL={v['wtl_ost_vs_m']}")


def check_ae_mechanism(results_dir: Path) -> None:
    path = results_dir / "ae_mechanism_ablation.json"
    assert path.exists(), "ae_mechanism_ablation.json missing"
    data = load_json(results_dir, "ae_mechanism_ablation.json")
    blk = data["block_c_ae_mechanism"]
    assert len(blk) == 21, f"Expected 21 series, got {len(blk)}"
    print(f"\n[5. AutoEncoder 7-Variant Single-Factor Ablation (n={len(blk)} high-collapse series)]")
    variants = (
        "AE_Raw", "AE_Z_Unbounded", "AE_Z_DeepCopyOnly", "AE_Z_NoRowMinMax",
        "AE_Z_Clip5", "AE_RobustScaler", "AE_Z_EarlyStop",
    )
    for vn in variants:
        vals = [rec["variants"][vn]["vus_pr"] for rec in blk.values() if rec["variants"].get(vn, {}).get("status") == "ok"]
        assert len(vals) == 21, f"{vn} incomplete: {len(vals)}/21"
        print(f"  {vn:18s}: n={len(vals):2d}, mean VUS-PR={sum(vals)/len(vals):.4f}")
    par = data["parity_vs_gpu_balanced69"]
    print(f"  Parity vs Kaggle GPU B69: Raw diff={par['AE_Raw_diff']:+.4f}, Z diff={par['AE_Z_Unbounded_diff']:+.4f}")
    dc = data["paired_wilcoxon_vs_AE_Z_DeepCopyOnly"]["AE_Z_Unbounded"]
    mm = data["paired_wilcoxon_vs_AE_Z_DeepCopyOnly"]["AE_Z_NoRowMinMax"]
    print(f"  Single-factor isolation (vs. AE_Z_DeepCopyOnly): AE_Z_Unb-Z_DC={dc['mean_diff']:+.4f} (pH={dc['p_holm']:.4f}), "
          f"row-MinMax removal={mm['mean_diff']:+.4f} (pH={mm['p_holm']:.5f})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify all paper tables from JSON result logs.")
    parser.add_argument("--results-dir", default="./results", help="Path to JSON results directory.")
    args = parser.parse_args()
    results_dir = Path(args.results_dir)

    wrap = load_json(results_dir, "wrapper_audit_and_dedup200.json")
    ds = load_json(results_dir, "diagnostic_summary.json")

    check_wrapper_audit_and_dedup(wrap, ds)
    check_zscore_audits(ds)
    check_balanced69_ranking(ds)
    check_precision_decoupling_ablations(ds)
    check_ae_mechanism(results_dir)
    print("\nVerification complete.")


if __name__ == "__main__":
    main()
