# Source modules

The notebooks import these modules from `code/` in the project directory.

| Module | Purpose |
|---|---|
| `data_build.py` | Builds the development dataset from the original GFW gap-event files |
| `load.py` | Loads frozen data and splits |
| `geo.py` | Geodesic utilities: Haversine distance, displacement conversion, land checks |
| `seeds.py`, `hashing.py` | Seeds and SHA-256 fingerprints |
| `where_model.py` | WHERE models and baselines |
| `when_model.py` | WHEN models, baselines and quantile predictions |
| `uq.py` | Conformal prediction regions and intervals, sea area, diagnostics (v1.1.2) |
| `evaluate.py`, `final_eval.py` | Development evaluation and sealed temporal test |
| `stats.py` | Vessel-cluster bootstrap and Holm correction |
| `uq_metrics.py`, `quantile_metrics.py`, `bucket_metrics.py` | Coverage, interval, quantile and bucket metrics |
| `leakage_checks.py` | Leakage and split-integrity checks |
| `registry.py` | Result registry |
| `standins.py` | Synthetic stand-in predictions for pipeline testing |
| `test_*.py` | Unit tests |

`requirements.txt` and `env_snapshot_2026-11-19.txt` record the library versions used (Python 3.13).
