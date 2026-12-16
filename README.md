# OST-Fuse: Orthogonal Subspace-Temporal Energy Fusion for Multivariate Time Series Anomaly Detection

Official reference PyTorch implementation, TSB-AD-M benchmark runners, statistical summary tools, and evaluation logs for **OST-Fuse**.

## Method Overview

OST-Fuse partitions the normalized channel space into a $r$-dimensional principal manifold $\mathcal{S} = \mathrm{span}(U)$ with Stiefel constraint $U^\top U = I_r$ ($r = \max(1, \min(D-1, \lfloor 0.25 D \rfloor))$) and its orthogonal complement $\mathcal{S}^\perp$:

1. **Spatial Subspace Branch ($\mathcal{S}^\perp$)**: Computes off-manifold projections $e_\perp(t) = (I_D - U U^\top)(x_t - \mu)$ initialized via training covariance eigendecomposition (`initialize_global_eigh`).
2. **Causal Spectral-Temporal Branch ($\mathcal{S}$)**: Applies channel-independent left-padded dilated causal convolutions (receptive field $RF = 53$ across dilations $(1, 3, 9)$) paired with normalized `rFFT` spectral features, then projects prediction residuals strictly into $\mathcal{S}$ via $e_\parallel(t) = U_{\mathrm{det}} U_{\mathrm{det}}^\top e_{\mathrm{raw}}(t)$ with stop-gradient $U_{\mathrm{det}}$.
3. **Two-Stage Robust Calibration & Log-Damped Fusion**: Calibrates per-channel heteroscedastic precision streams using strictly chronological training and held-out normal validation IQR statistics, then fuses branch energies with logarithmic heavy-tailed damping ($\nu = 1$):
   $$S_{\mathrm{OST}}(t) = \log(1 + \tilde{z}_\perp(t)^2) + \log(1 + \tilde{z}_\parallel(t)^2).$$

## Repository Layout

```text
OST-Fuse/
├── ost_fuse/
│   ├── __init__.py          # Package exports
│   ├── model.py             # OSTConfig, GlobalOrthonormalSubspace, CausalSpectralTemporal, OSTFuse, initialize_global_eigh
│   ├── calibration.py       # Two-stage train/val robust IQR calibration & log_damped_fusion
│   ├── data.py              # TSB-AD-M downloader, dataset selection, chronological split & causal padding
│   └── metrics.py           # Official TSB-AD VUS-PR/VUS-ROC/AUC-PR/F1 wrapper
├── scripts/
│   ├── run_benchmark.py     # OST-Fuse 3-seed primary 20-series benchmark & single-axis ablations
│   ├── run_baselines.py     # Official TSB-AD & integer-rank PyOD PCA_Inductive baseline runners
│   ├── run_cross_domain.py  # 11 unseen TSB-AD-M domains evaluation
│   ├── run_sensitivity.py   # 14-configuration x 20-series hyperparameter sweep
│   ├── run_decoupling.py    # Orthogonality, homoscedastic control, & calibration decoupling checks
│   ├── analyze_results.py   # Reproduces headline & statistical tables from results/ JSON logs
│   └── plot_figures.py      # Generates architecture and benchmark summary figures
├── results/                 # Verbatim evaluation JSON logs across all 31 TSB-AD-M series (17 domains)
├── requirements.txt
└── LICENSE
```

## Installation

```bash
pip install -r requirements.txt
```

To re-run official baselines end-to-end from scratch, install [TSB-AD](https://github.com/TheDatumOrg/TSB-AD) (and `pyod`, `scikit-learn`, `torch`).

## Reproducing Results & Figures

Inspect all summary statistics directly from the archived `results/` JSON files:

```bash
python scripts/analyze_results.py --results-dir ./results
python scripts/plot_figures.py --results-dir ./results --out-dir ./figures
```

Re-run experiments on TSB-AD-M:

```bash
python scripts/run_benchmark.py --work-dir ./data_cache --output-dir ./results --seeds 42 43 44
python scripts/run_baselines.py --work-dir ./data_cache --output-dir ./results
python scripts/run_cross_domain.py --work-dir ./data_cache --output-dir ./results
python scripts/run_sensitivity.py --work-dir ./data_cache --output-dir ./results
python scripts/run_decoupling.py --work-dir ./data_cache --output-dir ./results
```

## Summary of Headline Results

All evaluations use strictly causal zero-leakage preprocessing and official TSB-AD metrics (`VUS-PR`, `VUS-ROC`, `AUC-PR`, `Standard-F1`, `Affiliation-F1`).

### 1. Primary 20-Series Benchmark (16 Complete Models)

All multi-seed dispersions below report unbiased sample standard deviations (`ddof=1`).

| Model | All-20 VUS-PR | All-20 VUS-ROC | Avg Rank | Regime Note |
| :--- | :---: | :---: | :---: | :--- |
| **OST-Fuse (3-seed mean)** | **0.5984 ± 0.0026** | **0.8946 ± 0.0007** | **4.85** | Inductive |
| PCA | 0.5447 | 0.8123 | 5.25 | Transductive (`fit(test)`) |
| CATCH | 0.5329 | 0.8317 | 7.00 | Inductive |
| PCA_Inductive (`n_components=n_comp`) | 0.5114 | 0.8505 | 5.15 | Inductive |
| AutoEncoder | 0.4459 | 0.8152 | 6.60 | Inductive |
| LSTMAD | 0.4248 | 0.7798 | 7.60 | Inductive |
| CNN (3-seed mean) | 0.4038 | 0.8061 | 7.05 | Inductive |
| IForest (3-seed mean) | 0.3948 | 0.7789 | 8.05 | Transductive |

- **Balanced Six-Family Macro-Average (`FamMacro-6`)**: OST-Fuse **0.5442 VUS-PR / 0.8854 VUS-ROC** vs. CATCH (`0.4855 / 0.8200`), `PCA_Inductive` (`0.4671 / 0.8439`), and PCA (`0.4641 / 0.7757`).
- **Exathlon-Excluded 15-Series Subset (`NoEx-15`)**: OST-Fuse **0.4666 / 0.8596** vs. CATCH (`0.4658 / 0.8282`), IForest (`0.4153 / 0.8272`), PCA (`0.3934 / 0.7498`), and `PCA_Inductive` (`0.3503 / 0.8009`).
- **Statistical & Efficiency Context**: On `All-20`, pairwise VUS-PR differences over the top six baselines do not cross Holm-Bonferroni significance (`p_adj >= 0.0641`); on `Pooled-31`, VUS-ROC gains are statistically significant (`chi2_F = 16.00, p = 0.0069`) while pooled VUS-PR separation is non-significant (`p = 0.6323`). OST-Fuse runs `100x` faster (`5.84 s` vs. `594.59 s`) with `7,619x` fewer parameters than CATCH, while running slower and using higher activation VRAM (`309.7 MB` mean peak) than shallow baselines (`CNN`: `3.44 s`, `21.7 MB`).

### 2. Cross-Domain Stress Test (`Cross-11` & `Pooled-31`, 17 / 17 TSB-AD-M Domains)

| Model | Cross-11 VUS-PR | Cross-11 VUS-ROC | Pooled-31 VUS-PR | Pooled-31 VUS-ROC |
| :--- | :---: | :---: | :---: | :---: |
| **OST-Fuse** | **0.2522** | **0.6833** | **0.4756** | **0.8196** |
| PCA (Transductive, 10/11 & 30/31) | 0.2970 | 0.7189 | 0.4621 | 0.7812 |
| CNN | 0.2203 | 0.7077 | 0.3387 | 0.7712 |
| IForest | 0.2090 | 0.7255 | 0.3289 | 0.7599 |
| LSTMAD | 0.2005 | 0.6579 | 0.3452 | 0.7365 |
| PCA_Inductive | 0.1805 | 0.6173 | 0.3940 | 0.7677 |

### 3. Controlled Single-Axis Ablations (`seed=42`, All-20)

- Full OST-Fuse: `0.6003` VUS-PR (`0.8947` VUS-ROC)
- `ab_NoDilation` (`dilations=(1,1,1)`, 3-layer residual conv): `0.5855` VUS-PR (`Δ = -0.0148`, Wilcoxon `p = 0.0010`)
- `ab_UnprojTemporal`: `0.4891` VUS-PR (`Δ = -0.1112`, Wilcoxon `p = 0.0033`)
- `ab_SubspaceOnly` / `ab_TemporalOnly`: `0.5208` / `0.5339` VUS-PR
- `ab_GaussianRMS` (`ν = ∞`): `0.5373` VUS-PR
- `ab_UnprojFusion`: `0.5810` VUS-PR
- `ab_HomoscedasticMSE`: `0.6026` VUS-PR

## License

This project is released under the [MIT License](LICENSE).
