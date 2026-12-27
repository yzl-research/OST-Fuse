# OST-Fuse: Controlled Orthogonal Probe & TSB-AD-M Diagnostic Suite

Reference PyTorch implementation, TSB-AD-M wrapper audit, 200-file signal-level deduplication suite, full-spectrum train-only Z-score diagnostics, precision audit logs, and unified statistical/figure verification scripts accompanying:

> *Why Do Deep Multivariate Time Series Anomaly Detectors Appear to Trail Linear PCA? A Controlled Diagnostic Study of Preprocessing, Deduplication, and Numerical Precision on TSB-AD-M.*

## Key Diagnostic Findings

1. **Preprocessing Audit & Divergent Z-Score Effects**:
   - Auditing 13 official TSB-AD v1.5 wrappers plus custom PyOD `PCA_Inductive` and external `CATCH` (15 baselines total) splits the 9 neural modules into 6 raw-input (`CNN`, `LSTMAD`, `AnomalyTransformer`, plus `USAD`, `OmniAnomaly`, and `TranAD` with unused `MinMaxScaler` imports), 2 instance-normalized (`FITS`, `TimesNet`), and 1 double-scaled (`AutoEncoder` in `TSB_AD.models.AE`, which executes row-wise `MinMaxScaler((0,1)).fit_transform(X.T).T` plus default column-wise Z-scoring without early stopping).
   - Exact `AnomalyTransformer` parameter counts measured across `D in {8, 25, 38, 55, 66}` include **`4,828,222` on `SMD` (`D=38`)**.
   - Uniform train-only Z-score standardization lifts **4 of 7** complete deep baselines numerically above inductive PCA (`0.3201`) on `Balanced-69` (`CNN` `0.3597` significantly surpasses it: Holm `p=0.0348` single-seed, `0.0127` 3-seed).
   - Raw-to-Z positive shifts are Holm-significant only for `TranAD` on `Dedup-17` (`+0.2647, p_holm=0.0059`; `Balanced-69` positive shifts `p_holm >= 0.098`). After Holm adjustment across 7 `Balanced-69` Spearman tests against `log10(channel_scale_ratio)`, `TranAD` (`r_s=+0.426, p_holm=0.0019`) and `LSTMAD` (`r_s=+0.314, p_holm=0.0432`) correlate positively while **`AutoEncoder` collapses significantly** (`0.2865 -> 0.2027, p_holm=0.0373, r_s=-0.335, p_holm=0.0296`).
   - A 6-variant causal ablation across all 21 `Balanced-69` series in the 6 high-collapse domains (`ae_mechanism_ablation.json`) confirms removing `AutoEncoder`'s internal row-wise `MinMaxScaler` recovers **70.7%** of the drop (`0.3546 -> 0.5521, +0.1975, p_holm=0.00064, W/T/L=17/0/4`), whereas clipping (`0.3558`), `RobustScaler` (`0.2953`), and early stopping (`0.3623`) do not (`p_holm >= 0.995`).
   - `AnomalyTransformer` stays near floor (`0.1258 -> 0.1333`), pointing to an architectural/objective mismatch with surface metrics.

2. **200-File Signal-Level Deduplication Audit**:
   - All 200 raw CSV files in TSB-AD-M are syntactically valid (0 corrupt). Metadata deduplication finds 25 exact metadata twins; signal-level column fingerprinting detects **69 overlapping signal-twin pairs** (67 `Exathlon`, 1 `MSL`, 1 `TAO`: `121_TAO_id_6` vs. `128_TAO_id_13`, excluded from `Balanced-69`).
   - `Balanced-69` has **0 exact matrices and 0 shared exact raw columns** within same-shape `(family, N_tr, N_te)` pairs.
   - `Primary-20` has **3 hidden twins**: `Exathlon`/`Exathlon_3`, `Exathlon_4`/`Exathlon_5`, and exact-matrix twin `MSL_2`/`MSL_3` (`max_abs_diff=0.0`, label IoU `0.7238`), forming **`Dedup-17`**.

3. **Scoped Numerical Precision Audit & Fair Baselines**:
   - For explicit orthogonal-projection and quadratic-energy pipelines, CUDA FP16 AMP evaluation on `Balanced-69` collapses orthogonality to `max |cos| = 1.0000` (`166_SMAP_id_23`, `+0.0434` VUS-PR restored by FP32; `178_Exathlon_id_5`, `+0.1788` VUS-PR); on `Primary-20`, FP16 drops Gaussian-fused `MSL_3` by `-0.1715` and `MSL_2` by `-0.1002`, while `float32` rounding collapses `SMAP_5` (`0.9163 -> 0.0267`). Unprojected `CNN (Z-score)` shifts by only `0.0001` (`0.5508` vs `0.5509`).
   - Across 3 symmetric seeds on `Balanced-69`, `CNN (Z-score)` (`0.3578 ± 0.0019`) and `OST-Fuse` (`0.3542 ± 0.0015`) are statistically indistinguishable (`p=0.6603`, 95% CI `[-0.0355, +0.0401]`, W/T/L `36/0/33` `OST-Fuse`), with `CNN` running in `17.9–29.0%` less strict-FP32 time (`6.76 s` vs `8.23 s` on `Primary-20`; `10.51 s` vs `14.79 s` on `Balanced-69`).
   - On matched `SMD` (`D=38`), `OST-Fuse` (`20,253` stored params; `20,208` effective DOF) is **`10,412x` smaller** than `CATCH` (`210,880,450` params).
   - Fair 80/20 Z-score decoupling (`Primary-20` / `Dedup-17`, `seed=42`): `OST-Fuse` `0.6022` / `0.5574` vs `PCA(2D)+CNN(Z)` `0.5302` / `0.4857`, `PCA(2D)+LSTMAD(Z)` `0.5123` / `0.4647`, `PCA(2D)+AE(Z)` `0.4671` / `0.4279`.

## Repository Layout

```text
OST-Fuse/
├── ost_fuse/                          # Compact orthogonal subspace-temporal probe
├── scripts/
│   ├── audit_wrappers_and_dedup.py    # TSB-AD wrapper audit, param counts, 200-file dedup
│   ├── run_diagnostic_suite.py        # Z-score sweeps & AutoEncoder mechanism ablation
│   ├── build_balanced69_manifest.py   # Manifest builder + --verify-signal-dedup
│   ├── analyze_results.py             # Verifies all manuscript tables from JSON logs
│   ├── plot_figures.py                # Generates Figs. 2-7 (600 dpi PNG + editable PDF)
│   ├── run_benchmark.py               # OST-Fuse 3-seed benchmark & ablations
│   ├── run_baselines.py               # Official TSB-AD wrappers & Z-score controls
│   ├── run_large69.py                 # Balanced-69 17-domain runner
│   ├── run_decoupling.py              # Orthogonality, precision & decoupling runner
│   ├── run_sensitivity.py             # 14-configuration hyperparameter sweep
│   └── aggregate_runs.py
├── results/
│   ├── wrapper_audit_and_dedup200.json  # TSB-AD v1.5 wrapper audit, SMD params, 200-file dedup
│   ├── diagnostic_p20_full.json         # Blocks 1D/1C/1B (FP16/FP32, f32/f64, decoupling, 7-arch Z)
│   ├── diagnostic_b69_full.json         # Blocks 2C/2B/2A (strict-FP32 re-timing, 3-seed, 5-arch Z)
│   ├── ae_mechanism_ablation.json       # 21-series x 6-variant AutoEncoder causal ablation
│   ├── diagnostic_summary.json          # Unified computed stats, Spearman rho & Holm tests
│   └── ...                              # Original balanced-69, primary-20, ablation, & trace JSONs
├── requirements.txt
└── LICENSE (MIT)
```

## Quick Verification

```bash
python scripts/analyze_results.py --results-dir ./results
python scripts/plot_figures.py --results-dir ./results --out-dir ./figures
```

## License

Released under the [MIT License](LICENSE).
