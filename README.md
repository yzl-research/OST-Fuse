# OST-Fuse: Controlled Subspace–Temporal Reference Implementation & TSB-AD-M Diagnostic Suite

Reference PyTorch implementation, TSB-AD-M benchmark runners, statistical summary tools, and evaluation logs accompanying our empirical and diagnostic study of subspace–temporal fusion, preprocessing bias, and numerical precision on TSB-AD-M.

## Method Overview

OST-Fuse partitions the normalized channel space into an $r$-dimensional principal subspace $\mathcal{S} = \mathrm{col}(U)$ with Stiefel constraint $U^\top U = I_r$ and natural rank $r = \min(D-1, \lfloor 0.25 D \rfloor)$ (setting $r = 0$ via integer floor truncation when $D \le 3$) and its orthogonal complement $\mathcal{S}^\perp$:

1. **Spatial Subspace Branch ($\mathcal{S}^\perp$, $r \ge 1$)**: Computes off-manifold projections $e_\perp(t) = (I_D - U U^\top)(x_t - \mu)$ initialized via training covariance eigendecomposition (`initialize_global_eigh`) and maintained via PyTorch's Householder dynamic trivialization (`orthogonal_map="householder"`, `use_trivialization=True`) under homoscedastic MSE.
2. **Causal Dilated Temporal Branch ($\mathcal{S}$)**: Applies weight-shared channel-independent left-padded 3-layer causal dilated convolutions ($d \in \{1, 3, 9\}$, receptive field $\mathrm{RF} = 53$) trained with homoscedastic MSE, projecting prediction residuals strictly into $\mathcal{S}$ via stop-gradient operator $e_\parallel(t) = U_{\mathrm{det}} U_{\mathrm{det}}^\top e_{\mathrm{raw}}(t)$ (or $e_\parallel = e_{\mathrm{raw}}$ when $r = 0$). Validation, calibration, and test inference disable mixed precision and execute strictly in FP32 to preserve orthogonality.
3. **Two-Stage Robust Calibration & Heavy-Tailed Log-Energy Fusion**: Calibrates residual magnitudes $|e_b(t)|$ in `float64` strictly on chronological training and held-out normal validation IQR statistics with $\ell_2$ pooling, then fuses branch energies via Student-$t$ logarithmic damping:
   $$S_{\mathrm{OST}}(t) = \sum_{b \in \mathcal{B}} \frac{\nu+1}{2}\log\!\left(1 + \frac{\tilde{z}_b(t)^2}{\nu}\right), \quad \mathcal{B} = \begin{cases} \{\perp, \parallel\}, & r \ge 1, \\ \{\parallel\}, & r = 0, \end{cases}$$
   which simplifies to $\sum_{b \in \mathcal{B}} \log(1 + \tilde{z}_b(t)^2)$ at the default Cauchy setting ($\nu = 1$).

Optional off-by-default flags (`use_fft=False`, `heteroscedastic=False`, `force_min_rank1=False`) are retained in `ost_fuse/model.py` solely to reproduce the add-on and bypass ablation rows.

## Repository Layout

```text
OST-Fuse/
├── ost_fuse/
│   ├── __init__.py          # Package exports
│   ├── model.py             # OSTConfig, GlobalOrthonormalSubspace, CausalDilatedTemporal, OSTFuse, initialize_global_eigh
│   ├── calibration.py       # Two-stage train/val robust IQR calibration, log_damped_single, log_damped_fusion
│   ├── data.py              # TSB-AD-M loader, Primary-20, Balanced-69 manifest & causal padding
│   └── metrics.py           # Official TSB-AD sliding-window & VUS-PR/VUS-ROC/AUC-PR/F1 wrapper
├── scripts/
│   ├── run_benchmark.py     # OST-Fuse 3-seed primary 20-series benchmark & single-axis/add-on ablations
│   ├── run_baselines.py     # Official TSB-AD wrapper & integer-rank PyOD Inductive PCA runners
│   ├── run_large69.py       # Deduplicated Balanced-69 (all 17 TSB-AD-M domains) benchmark runner
│   ├── run_sensitivity.py   # 14-configuration x 20-series hyperparameter sweep
│   ├── run_decoupling.py    # Orthogonality, 3-seed Stiefel/stop-grad controls, & calibration decoupling
│   ├── build_balanced69_manifest.py # Deduplicates TSB-AD-M and builds Balanced-69 manifest
│   ├── aggregate_runs.py    # Converts flat *_run.json logs into nested summary JSON schemas
│   ├── analyze_results.py   # Reproduces all manuscript tables & cross-table checks from results/ JSON logs
│   └── plot_figures.py      # Reproduces publication figures 2-7 (PNG + PDF; Fig. 1 is native LaTeX TikZ)
├── results/                 # Verbatim JSON logs (Balanced-69, Primary-20, orthogonality/precision, ablations)
│   └── orthogonality_and_precision_s42.json  # FP16 AMP vs strict FP32 & SMAP_5 f32/f64 diagnostics
├── requirements.txt
└── LICENSE
```

## Installation

```bash
pip install -r requirements.txt
```

To re-run official baselines end-to-end from scratch, install [TSB-AD](https://github.com/TheDatumOrg/TSB-AD) (`pyod`, `scikit-learn`, `torch`, `scipy`).

## Reproducing Summary Tables & Figures

One command reproduces every primary, Balanced-69, Z-score control, ablation, Stiefel, equal-seed, and decoupling table and verifies exact cross-table consistency directly from `results/`:

```bash
python scripts/analyze_results.py --results-dir ./results
python scripts/plot_figures.py --results-dir ./results --out-dir ./figures
```

Re-run experiments on TSB-AD-M:

```bash
python scripts/run_benchmark.py --work-dir ./data_cache --output-dir ./results --seeds 42 1024 2025
python scripts/run_baselines.py --work-dir ./data_cache --output-dir ./results
python scripts/run_large69.py --work-dir ./data_cache --manifest ./results/balanced_69_manifest.json --output-dir ./results --seeds 42 1024 2025
python scripts/run_sensitivity.py --work-dir ./data_cache --output-dir ./results
python scripts/run_decoupling.py --work-dir ./data_cache --output-dir ./results --seeds 42 1024 2025
python scripts/aggregate_runs.py --input-dir ./results --output-dir ./results_aggregated
```

## Summary of Headline Results

All evaluations use strictly causal zero-leakage preprocessing and official TSB-AD metrics (`VUS-PR`, `VUS-ROC`, `AUC-PR`, `Standard-F1`, `Affiliation-F1`).

### 1. Deduplicated Balanced-69 Benchmark (Table 2: All 17 / 17 TSB-AD-M Domain Families, Uniform `seed=42`)

- Official 9-inductive Friedman (`seed=42`, $N=69, K=9, \mathrm{CD}_{0.05} = 1.446$): VUS-PR $\chi^2_F = 55.88$, $p = 2.98 \times 10^{-9}$; VUS-ROC $\chi^2_F = 58.26$, $p = 1.02 \times 10^{-9}$.
- Z-score-substituted 9-inductive Friedman (`seed=42`): VUS-PR $\chi^2_F = 63.78$, $p = 8.42 \times 10^{-11}$; VUS-ROC $\chi^2_F = 68.86$, $p = 8.30 \times 10^{-12}$.

| Model | $N_{\mathrm{ok}}$ | VUS-PR | FamMacro-17 PR | VUS-ROC | FamMacro-17 ROC | Rank (PR / ROC) | $p$ (PR / ROC) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **OST-Fuse (`seed=42`)** | **69/69** | 0.3554 | **0.3301** | **0.7585** | **0.7873** | **3.78 / 3.35** | --- |
| PCA (Inductive) | 69/69 | 0.3201 | 0.2769 | 0.7111 | 0.7284 | 4.47 / 4.64 | 0.3932 / **0.0025** |
| CNN (verbatim) | 69/69 | 0.3142 | 0.2688 | 0.7370 | 0.7424 | 3.96 / 3.96 | 0.5400 / 0.6896 |
| LSTMAD (verbatim) | 69/69 | 0.2994 | 0.2530 | 0.6917 | 0.6813 | 4.51 / 4.72 | 0.3932 / **0.0477** |
| AutoEncoder | 69/69 | 0.2865 | 0.2548 | 0.6773 | 0.6971 | 5.69 / 5.78 | **1.13e-3** / **4.50e-5** |
| OmniAnomaly | 69/69 | 0.2761 | 0.2347 | 0.6284 | 0.6038 | 5.33 / 5.75 | 0.2365 / **0.0045** |
| USAD | 69/69 | 0.2589 | 0.2244 | 0.6198 | 0.6019 | 5.33 / 5.80 | 0.1816 / **0.0045** |
| TranAD | 69/69 | 0.2120 | 0.1921 | 0.6448 | 0.6446 | 5.52 / 5.54 | **1.58e-3** / **2.20e-3** |
| FITS | 69/69 | 0.2076 | 0.1935 | 0.6525 | 0.6834 | 6.42 / 5.46 | **5.55e-7** / **4.46e-5** |
| CNN (Z-score control) | 69/69 | **0.3597** | 0.3056 | 0.7417 | 0.7560 | 3.74 / 3.48† | 0.7220* / 0.4459* |
| LSTMAD (Z-score control) | 69/69 | 0.3350 | 0.2890 | 0.7250 | 0.7447 | 4.29 / 4.58† | 0.8179* / **0.0311*** |
| PCA (transductive, 180 s cap) | 63/69 | 0.4133 | 0.3609 (15/17) | 0.7989 | 0.7868 | --- | 0.3932 / 0.6896 |
| IForest (transductive, 180 s cap) | 54/69 | 0.3451 | 0.3019 (14/17) | 0.7922 | 0.7904 | --- | 0.2365 / 0.6215 |
| KNN (transductive, 180 s cap) | 63/69 | 0.2286 | 0.2043 (16/17) | 0.6122 | 0.6367 | --- | **1.69e-6** / **8.66e-8** |

*† Ranks from uniform `seed=42` Z-score-substituted 9-inductive Friedman test (OST-Fuse: 3.81 / 3.49; 3-seed dispersion: `0.3542 ± 0.0015`). \* Unadjusted two-sided Wilcoxon $p_{\mathrm{raw}}$ vs. OST-Fuse (`seed=42`). Overall vs. CNN (Z-score): OST-Fuse wins `38/0/31` series. Compute footprint: `21,392` mean params; default chunked-channel mode (`channel_chunk_size=512`): `17.26 s` mean runtime, **`84.3 MB` mean / `247.7 MB` max peak VRAM**; unchunked fast mode: `11.47 s`, `268.6 MB` mean / `1,218.0 MB` max peak VRAM.*

### 2. Primary 20-Series Diagnostic Benchmark (Table 3: OST-Fuse + 15 Official Baselines + Z-Score Controls, Uniform `seed=42`)

| Model | VUS-PR (`s=42`) | VUS-ROC (`s=42`) | Avg Rank | 3-Seed VUS-PR | Regime Note |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **OST-Fuse (core)** | **0.5977** | **0.8961** | **4.40** | **0.5969 ± 0.0013** | Inductive |
| PCA | 0.5447 | 0.8123 | 5.20 | --- | Transductive (`fit(test)`) |
| CATCH | 0.5329 | 0.8317 | 7.00 | --- | Inductive |
| Inductive PCA (integer rank `r`) | 0.5114 | 0.8506 | 5.30 | --- | Inductive |
| AutoEncoder | 0.4459 | 0.8152 | 6.60 | 0.4503 ± 0.0068 | Inductive |
| LSTMAD | 0.4248 | 0.7798 | 7.70 | 0.4254 ± 0.0042 | Inductive (verbatim unscaled) |
| CNN | 0.3967 | 0.8020 | 7.40 | 0.4038 ± 0.0077 | Inductive (verbatim unscaled) |
| IForest | 0.3948 | 0.7789 | 8.00 | 0.3948 ± 0.0000 | Transductive |
| USAD | 0.3595 | 0.6856 | 9.65 | 0.3468 ± 0.0112 | Inductive |
| CNN (Z-score control) | 0.5506 | 0.8730 | --- | 0.5434 ± 0.0125 | Inductive (train-only Z-score; VUS-ROC `p=0.0362` s42 / `0.0400` 3-seed) |
| LSTMAD (Z-score control) | 0.5104 | 0.8562 | --- | 0.5227 ± 0.0242 | Inductive (train-only Z-score; VUS-ROC `p=0.0192` s42 / `0.0094` 3-seed) |

- **Balanced Six-Family Macro-Average (`FamMacro-6`, Table 4, uniform `seed=42`)**: OST-Fuse **0.5393 VUS-PR / 0.8860 VUS-ROC** vs. CNN (Z-score) (`0.4918 / 0.8589`), CATCH (`0.4855 / 0.8200`), and PCA (`0.4641 / 0.7757`).
- **Exathlon-Excluded 15-Series Subset (`NoEx-15`, uniform `seed=42`)**: OST-Fuse **0.4655 / 0.8617** vs. CATCH (`0.4658 / 0.8282`), IForest (`0.4153 / 0.8272`), and CNN (Z-score) (`0.4020 / 0.8308`).
- **Primary-20 `Dedup-18` (removing channel-subset twins `Exathlon_3`, `Exathlon_5`, `seed=42`)**: OST-Fuse `0.5537 / 0.8846` vs. `CNN (Z-score)` `0.5012 / 0.8589` (`p_PR=0.3247`), `CATCH` `0.4943 / 0.8140` (`p_PR=0.3927`), `PCA` `0.4943 / 0.7915`.
- **Uniform `seed=42` Friedman Test (`N=20, K=16`)**: VUS-PR $\chi^2_F = 77.94, p = 1.662 \times 10^{-10}$; VUS-ROC $\chi^2_F = 98.00, p = 3.121 \times 10^{-14}$; Standard-F1 $\chi^2_F = 91.06, p = 6.290 \times 10^{-13}$.
- **Compute Footprint**: `20,220` mean stored params (`20,179` effective DOF); default chunked-channel mode (`channel_chunk_size=512`): `9.11 s` (`7.48 + 1.63 s`, `65x` faster than CATCH), **`90.7 MB` mean / `145.8 MB` max peak VRAM** (`seed=42` VUS-PR `0.5978` vs. `0.5977` unchunked, pass `--channel-chunk-size 0` for unchunked mode); unchunked fast mode (`seed=42`): `5.06 s` (`3.85 + 1.21 s`, `118x` faster than CATCH), `462.1 MB` mean / `934.5 MB` max peak VRAM (3-seed mean: `5.35 s`, max `934.6 MB`). Training basis update via Householder dynamic trivialization costs $O(D^2 r / B) = O(D^3 / B)$ per sample; inference complexity is $O(D L_{\mathrm{h}} d_m^2 + Dr)$ ($O(D L_{\mathrm{h}} d_m^2 + D^2)$ under proportional rank $r = \lfloor 0.25 D \rfloor$). Z-score controls: `CNN (Z-score)` `6.76 s` (`21.8 / 23.1 MB` VRAM; 3-seed `6.47 s`), `LSTMAD (Z-score)` `12.20 s` (`76.0 / 90.6 MB` VRAM; 3-seed `12.72 s`).

### 3. 3-Seed Ablations on Primary-20 & Balanced-69 (`float64` Calibration & Retrained Unprojected Controls)

- **Primary-20 (`0.5969 ± 0.0013`)**:
  - Optional add-ons: `+ rFFT` (`0.5979 ± 0.0042`, `p = 0.8695`, `3.11x` higher s.d.), `+ Hetero. NLL` (`0.5967 ± 0.0012`, `p = 0.2024`).
  - Core components: `Unproj. Temporal (retrained)` (`0.4866 ± 0.0029`, `p = 0.0053`), `Temporal Only` (`0.5268 ± 0.0024`, `p = 0.0446`), `Unproj. Dual Fusion (retrained)` (`0.5794 ± 0.0022`, `p = 0.2753`), `Gaussian RMS (float64)` (`0.5651 ± 0.0069`, `p = 0.8408`), `Frozen PCA` (`0.5498 ± 0.0032`, `Ex19 Med: 0.5335` vs. `0.5716`), `w/o Stop-Grad` (`0.5965 ± 0.0021`, `||sinTheta||_F: 0.4522` vs. `0.3507`).
- **Balanced-69 (`0.3542 ± 0.0015`; `Ex68 = 0.3460`; `D >= 4 = 0.3222`)**:
  - `Unproj. Temporal (retrained)`: `0.3167 ± 0.0009` (`p = 0.0689`; `Ex68: 0.3079`).
  - `Temporal Only`: `0.3160 ± 0.0018` (`p = 0.0057`; `Ex68: p = 0.0057`).
  - `Subspace Only` (`D >= 4`): `0.2712 ± 0.0012` (`VUS-ROC: 0.6929` vs. `0.7372`, `p_ROC = 0.0313`).
  - `Gaussian RMS (float64)`: `0.3390 ± 0.0008` (`Ex68: 0.3307`; Cauchy prevents collapses on `SMAP_23`, `GECCO_1`, and `MSL_13`).
  - `Frozen PCA`: `0.3392 ± 0.0014` (`D >= 4: 0.2997`).
  - `Unproj. Dual Fusion (retrained)`: `0.3538 ± 0.0015` (`p = 0.3129`; `D >= 4: 0.3215`).
  - `Forced r=1` (no $D \le 3$ bypass): `0.3525 ± 0.0023` (`MITDB: 0.1813` vs. `0.2240` with natural $r=0$ bypass).

## License

This project is released under the [MIT License](LICENSE).
