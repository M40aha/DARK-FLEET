# DarkFleet

**Where and when do vessels reappear after going dark? Reappearance prediction with calibrated uncertainty for AIS gaps in the Red Sea.**

When a vessel disables its Automatic Identification System (AIS) transponder, it disappears from public maritime monitoring until it transmits again. DarkFleet studies the problem that follows: given only what is known at the moment a vessel goes dark, predict **where** it will reappear and **when**, and state how reliable those predictions are.

the study covers suspected intentional AIS disabling events in the Red Sea portion of the Saudi Exclusive Economic Zone (EEZ) from 2017 to 2025. It combines gradient-boosted models with split conformal prediction and evaluates them under a preregistered protocol, with vessel-grouped cross-validation and a sealed temporal test.

<p align="center">
  <img src="docs/assets/workflow.png" width="900" alt="DarkFleet workflow">
</p>

---

## Contents

- [Problem formulation](#problem-formulation)
- [Data](#data)
- [Methodology](#methodology)
- [Evaluation protocol](#evaluation-protocol)
- [Results](#results)
- [Limitations](#limitations)
- [Repository structure](#repository-structure)
- [Reproducibility](#reproducibility)
- [Data availability and attribution](#data-availability-and-attribution)

---

## Problem formulation

Each sample is one AIS gap event. At gap onset, the available information is a single last-known position and a small set of attributes. Two targets are predicted:

| Task | Target | Point metric | Uncertainty output |
|---|---|---|---|
| **WHERE** | First position after the gap | Median Haversine error (km) | Geographic prediction region |
| **WHEN** | Gap duration | Mean absolute error (hours) | Duration prediction interval |

Uncertainty is reported at nominal coverage levels of **80%** and **90%** (primary).

## Data

| | Development | Sealed temporal test |
|---|---|---|
| Period | 2017–2024 | 2025 |
| Gap events | 251 | 91 |
| Vessels | 233 | 88 (none seen in development) |

- **Source:** Global Fishing Watch AIS gap events classified as suspected intentional disabling.
- **Scope:** gaps starting in the Red Sea portion of the Saudi EEZ. By construction, every gap lasts at least 12 hours.
- **Features:** 20 gap-onset features covering position, AIS reception, distance to shore, port and EEZ boundary, region, vessel type and flag, cyclic time, and the vessel's previous gaps.
- **Leakage control:** only information available at gap onset is used. Post-gap attributes and analysis-only columns are excluded from all models.

## Methodology

**Point prediction.** XGBoost is the primary model for both tasks. For WHERE, the target representation (absolute coordinates or displacement) is selected inside each training partition. For WHEN, the model is fitted on log duration with a quantile objective. Each model is compared with simple and learned baselines:

| Task | Baselines |
|---|---|
| WHERE | Last observed position (persistence), k-nearest neighbors, random forest |
| WHEN | Global median, vessel-type median, k-nearest neighbors, random forest |

**Uncertainty quantification.** Split conformal prediction is calibrated on a vessel-disjoint calibration set (75%/25% split by vessel) inside each training partition:

| Task | Reference method | Proposed method |
|---|---|---|
| WHERE | Constant-radius geodesic region | Adaptive-radius region (learned error scale) |
| WHEN | Unconditional interval | Conformalized quantile regression (CQR) |

Region size is measured as **sea area**: the geodesic disk minus land, computed in an equal-area projection.

## Evaluation protocol

<p align="center">
  <img src="docs/assets/data_splits.png" width="820" alt="Data partitioning">
</p>

- **Development:** vessel-grouped cross-validation, 5 folds × 3 seeds. All tuning happens inside the training partitions.
- **Sealed temporal test:** the 2025 labels were held out and used once, after models, settings and analyses were frozen.
- **Inference:** vessel-cluster bootstrap confidence intervals and 10 preregistered comparisons with Holm correction.
- **Coverage rule:** a proposed uncertainty method is preferred only if both methods lie within ±5 percentage points of nominal coverage, the proposed method does not under-cover, and it is significantly smaller.

## Results

<p align="center">
  <img src="docs/assets/results_summary.png" width="900" alt="Results summary">
</p>

**Point accuracy on the sealed 2025 test** (95% vessel-cluster bootstrap CI)

| WHERE | Median error (km) | | WHEN | MAE (h) |
|---|---|---|---|---|
| Random forest | 203.1 (151.9–244.3) | | Vessel-type median | 12.07 (6.58–19.00) |
| Persistence | 238.0 (200.1–269.7) | | Global median | 12.18 (6.49–19.34) |
| kNN | 296.9 (253.8–357.6) | | **XGBoost** | **14.04 (8.40–21.13)** |
| **XGBoost** | **322.9 (253.6–399.9)** | | kNN | 16.43 (10.68–23.06) |
| | | | Random forest | 19.41 (15.34–24.58) |

**Conformal prediction sets at 90%**

| Task | Method | Coverage: development | Coverage: test | Mean size (test) |
|---|---|---|---|---|
| WHERE | Constant radius | 0.910 | 0.974 | 451,865 km² |
| WHERE | Adaptive radius | 0.894 | 0.960 | 1,453,641 km² |
| WHEN | Unconditional | 0.912 | 0.956 | 541.8 h |
| WHEN | CQR | 0.912 | 0.974 | 440.2 h |

### Key findings

1. **Limited predictability from gap-onset information.** On the sealed test, XGBoost did not outperform simple baselines for either task. Only one of ten preregistered comparisons succeeded: XGBoost over random forest for gap duration.
2. **Conformal validity transferred out of period.** All uncertainty methods were calibrated in development and conservative on unseen vessels in 2025. No method under-covered.
3. **Valid but wide.** Constant-radius 90% regions covered roughly 450,000 km² of sea on average, comparable to the entire Red Sea, which limits their direct operational use.
4. **CQR narrows duration intervals.** CQR intervals were significantly narrower than unconditional intervals (−101.6 h on average). The preregistered rule was still not met, because all methods over-covered on the test set.

## Limitations

- Predictions are conditional on gaps of at least 12 hours. The framework therefore applies only once a vessel has been dark for 12 hours, not at the moment it goes dark.
- Only completed gaps are observed, and the intentional-disabling label is inherited from the data provider.
- A single pre-gap position is available, with no trajectory history.
- The test set is small (91 gaps), so statistical power is low. All test vessels are unseen.
- Coverage is marginal. It was clearly lower in some subgroups, for example 69% for gaps of 72 hours or longer.
- 2025 durations appear to differ from development data. This explanation was not tested.

## Repository structure

```
DarkFleet/
├── code/               Python modules imported by the notebooks, with unit tests
├── 01_data/            data_preparation.ipynb, data_freeze_verification.ipynb
├── 02_where/           where_models.ipynb
├── 03_when/            when_models.ipynb
├── 04_uncertainty/     uncertainty_quantification.ipynb
├── 05_evaluation/      development_evaluation.ipynb, sealed_temporal_test.ipynb
├── 06_audit/           leakage_audit.ipynb
├── figures/            result_figures.ipynb, tikz/ diagrams
├── docs/assets/        images used in this README
└── requirements.txt
```
Notebook outputs are cleared; results are reported in this README and the accompanying manuscript.

## Reproducibility

- The notebooks run in Google Colab, with the project directory mounted from Google Drive. They import the modules in `code/` and expect the subdirectories `data/`, `splits/`, `predictions/` and `results/`.
- Every official run records SHA-256 fingerprints of the frozen data, splits, code and land mask, together with library versions.
- Cached cross-validation units are reused only when all fingerprints match.
- Library versions are pinned in `requirements.txt` (Python 3.13); unit tests are in `code/test_*.py`.
- `code/uq.py` corresponds to version 1.1.2 (SHA-256 `8c409428f6753b5c…`).
- `figures/result_figures.ipynb` regenerates the result figures from the reported values, with no data access required.

## Data availability and attribution

Gap events were obtained from the [Global Fishing Watch API](https://globalfishingwatch.org/our-apis/) (`public-global-gaps-events`). Raw data, the frozen dataset and test labels are not redistributed in this repository. They can be retrieved from the API under its terms of use, which permit non-commercial use with attribution: *Powered by Global Fishing Watch*.

Land polygons are from [Natural Earth](https://www.naturalearthdata.com/) (public domain).
