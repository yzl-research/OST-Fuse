# OST-Fuse & TSB-AD-M Diagnostic Suite

Reference PyTorch implementation and verification scripts accompanying our empirical diagnostic study of preprocessing asymmetry, signal-level duplication, and GPU numerical precision on TSB-AD-M (`TSB-AD==1.5`).

## Summary of Audited Artifacts

- **Wrapper & Parameter Audit (`results/wrapper_audit_and_dedup200.json`)**
  Inspects 13 official `TSB-AD==1.5` wrappers plus custom inductive PCA (`PyOD`) and external `CATCH` (15 baselines total). Splits the 9 neural modules into 6 raw-input (`CNN`, `LSTMAD`, `AnomalyTransformer`, plus `USAD`, `OmniAnomaly`, and `TranAD` carrying unused `MinMaxScaler` imports), 2 instance-normalized (`FITS`, `TimesNet`), and `AutoEncoder` (`TSB_AD.models.AE`), which runs row-wise `MinMaxScaler((0,1)).fit_transform(X.T).T` followed by column Z-scoring without early stopping. Verified `SMD` (`D=38`) counts: `OST-Fuse` `20,253` stored params (`20,208` DOF), `AnomalyTransformer` `4,828,222`, `CATCH` `210,880,450`.

- **Balanced-69 Manifest (`scripts/build_balanced69_manifest.py`)**
  Deterministically reproduces all 69 series across 17 domains from raw `TSB-AD-M.zip` with 9 uniform metadata fields per entry (`size_mb <= 60.0` and `n_total <= 250,000` for multi-file families, excluding 2/6 `CATSv2` and 1/2 `SWaT` oversized files; single-file `CreditCard` and `PSM` retained for 17/17 coverage; metadata dedup + quantile-spaced cap of 6/family). Passing `--verify-signal-dedup` checks all 31 same-shape pairs (`overlaps=0`).

- **7-Variant AutoEncoder Causal Ablation (`results/ae_mechanism_ablation.json`)**
  Executed on multi-core CPU (`PyTorch 2.5.1+cpu`, `NumPy 2.0.2`, `TSB-AD==1.5`, `seed=42`, `failures=0`) across the 21 `Balanced-69` series in the 6 high-collapse domains, parity-checked against Kaggle T4 `Balanced-69` (`AE_Raw` diff `+0.0039`, `AE_Z_Unbounded` diff `-0.0012`). Isolating PyTorch's shallow `state_dict()` reference bug (`AE_Z_DeepCopyOnly`) shifts VUS-PR by `+0.0012` (`0.4%`, `p_holm=1.000`). Removing internal row-wise `MinMaxScaler(X.T).T` and redundant second Z-scoring (`AE_Z_NoRowMinMax`) recovers `+0.1963` (`70.2%`, `p_holm=0.00081`, `W/T/L=17/0/4`), while clipping, `RobustScaler`, and early stopping do not.

- **Precision & Baseline Logs (`results/diagnostic_p20_full.json`, `diagnostic_b69_full.json`, `diagnostic_summary.json`)**
  All diagnostic GPU sweeps executed on Kaggle T4 (`PyTorch 2.11.0+cu130`, `NumPy 2.1.3`, `FAILURES=0`). Strict FP32 evaluation eliminates orthogonality collapse (`max |cos| = 1.0000 -> 0.0027` on `Balanced-69`; aggregate VUS-PR `+0.0022, p=0.471`, VUS-ROC `-0.0149, p=0.733` driven by four `D=248` `OPPORTUNITY` streams). On `Primary-20`, unprojected `CNN (Z-score)` shifts by only `0.0001` (`0.5508` vs `0.5509`).

## Archival Sharded Baseline Logs

The four historical sharded logs (`primary_20_classical.json`, `primary_20_deep_part1.json`, `primary_20_deep_part2.json`, `primary_20_robustpca.json`) originate from multi-stage baseline runs and retain non-target probe errors in their `failures` arrays:
- `primary_20_classical.json`: 20 `Sub_PCA` zero-feature errors (unused variant; `PCA`, `IForest`, `KNN` succeeded cleanly).
- `primary_20_deep_part1.json`: 160 `sklearn` API errors from an early environment snapshot (superseded by the clean `primary_20_deep_part2.json` and `diagnostic_*` sweeps).
- `primary_20_robustpca.json`: 120 `hurst` import errors in non-`RobustPCA` entries (`RobustPCA` itself completed cleanly on 20/20 series).

All reported manuscript metrics use the verified `TSB-AD` metric backend (`fallback_approx=0`).

## Repository Structure

```text
OST-Fuse/
├── ost_fuse/                          # Compact orthogonal subspace-temporal probe
├── scripts/
│   ├── audit_wrappers_and_dedup.py    # TSB-AD wrapper audit, param counts, 200-file dedup
│   ├── build_balanced69_manifest.py   # Reproduces exact 69-series manifest + SHA-1 check
│   ├── run_diagnostic_suite.py        # Z-score sweeps & 7-variant AutoEncoder ablation
│   ├── analyze_results.py             # Verifies all manuscript tables from JSON logs
│   ├── plot_figures.py                # Generates Figs. 2-7 (PDF + 600 dpi PNG)
│   ├── run_benchmark.py               # OST-Fuse 3-seed benchmark & ablations
│   ├── run_baselines.py               # Official TSB-AD wrappers & Z-score controls
│   ├── run_large69.py                 # Balanced-69 17-domain runner
│   ├── run_decoupling.py              # Orthogonality, precision & decoupling runner
│   ├── run_sensitivity.py             # 14-configuration hyperparameter sweep
│   └── aggregate_runs.py
├── results/                           # Verified audit, diagnostic, ablation & trace JSONs
├── requirements.txt
└── LICENSE (MIT)
```

## Quick Verification

```bash
python scripts/analyze_results.py --results-dir ./results
python scripts/plot_figures.py --results-dir ./results --out-dir ./figures
```

Released under the [MIT License](LICENSE).
