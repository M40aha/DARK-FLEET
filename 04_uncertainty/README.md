# Uncertainty quantification

Split conformal prediction for reappearance regions (WHERE) and duration intervals (WHEN), calibrated on a vessel-disjoint calibration set inside each training partition.

| Task | Reference | Proposed | Size measure |
|---|---|---|---|
| WHERE | Constant-radius region | Adaptive-radius region | Sea area (km²) |
| WHEN | Unconditional interval | Conformalized quantile regression | Width (hours) |

## Files

| File | Description |
|---|---|
| `../code/uq.py` | Conformal calibration, adaptive scale model, CQR, interval nesting, sea-area computation, coverage diagnostics, paired comparisons and synthetic validation tests (v1.1.2) |
| `uncertainty_quantification.ipynb` | Official cross-validation run: 5 folds × 3 seeds, summaries, diagnostics and the frozen test configuration |

## Method summary

- **Conformal quantile:** $\hat Q_{1-\alpha} = s_{(k)}$, with $k = \lceil (n+1)(1-\alpha) \rceil$.
- **Adaptive regions:** normalized scores $d_H / \hat\sigma(x)$, where $\hat\sigma(x) = \max\{e^{f(x)} - 1,\ 1\ \text{km}\}$ comes from an XGBoost model fitted on out-of-fold errors within the proper-training set.
- **CQR:** quantile pairs (0.10, 0.90) for the 80% level and (0.05, 0.95) for the 90% level, on log duration.
- **Nesting:** each 90% set is extended to the smallest set that contains the corresponding 80% set.

## Inputs and outputs

The notebook reads the frozen data, splits, land mask and the WHERE/WHEN model modules from the project directory. It writes:

- `predictions/uq_*.csv`
- `results/uq_final_manifest.json`
- `results/uq_test_config.json`
- `reports/uq_results.md`
