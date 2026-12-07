"""stats.py -- M5 statistics: vessel-cluster bootstrap, paired comparisons, Holm, Wilcoxon.

Owner: M5. Nobody else edits this file. Follows section 4.1 of the M5 spec.
NOT yet reviewed by the team. Until the pre-registered comparison family is frozen,
every comparison made with this code must be labelled 'exploratory'.

Sign convention: diff = A - B on an ERROR metric, so a NEGATIVE diff means A is better.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sps

__version__ = "0.1.0"

BOOT_B = 10_000     # number of bootstrap resamples (spec 4.1)
BOOT_SEED = 12345   # fixed seed, so anyone re-running gets identical numbers

def _boot_weights(vessel_ids, B=BOOT_B, seed=BOOT_SEED):
    """Resample VESSELS (not gaps) with replacement.
    Returns W with B rows and one column per gap: W[b, g] = how many times gap g appears
    in resample b. All gaps of one vessel share the same count, so they are always drawn
    together -- this is what makes the intervals honest about vessel clustering."""
    uniq, vid = np.unique(np.asarray(vessel_ids), return_inverse=True)  # vid = vessel index of each gap
    vid = vid.reshape(-1)
    n_v = len(uniq)
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(n_v, np.full(n_v, 1.0 / n_v), size=B)      # B x n_vessels
    return counts[:, vid]


def _weighted_stat(x, W, stat):
    """The statistic ('mean' or 'median') of x in EVERY resample at once (one value per row of W)."""
    x = np.asarray(x, dtype=float)
    if stat == "mean":
        return (W @ x) / W.sum(axis=1)
    if stat == "median":
        order = np.argsort(x, kind="stable")          # sort gaps by error once
        xs, cs = x[order], np.cumsum(W[:, order], axis=1)
        total = cs[:, -1]                             # number of gaps in each resample
        lo_rank = (total + 1) // 2                    # middle position(s), same rule as np.median
        hi_rank = total // 2 + 1
        i_lo = (cs >= lo_rank[:, None]).argmax(axis=1)
        i_hi = (cs >= hi_rank[:, None]).argmax(axis=1)
        return (xs[i_lo] + xs[i_hi]) / 2.0
    raise ValueError("stat must be 'mean' or 'median'")


def _stat(x, stat):
    """The same statistic on the original (un-resampled) data."""
    x = np.asarray(x, dtype=float)
    return float(np.mean(x) if stat == "mean" else np.median(x))


def _align(a, b, col):
    """Put two per-gap tables on exactly the same gaps in the same order, or stop."""
    a = a[["gap_id", "ssvid", col]].sort_values("gap_id").reset_index(drop=True)
    b = b[["gap_id", "ssvid", col]].sort_values("gap_id").reset_index(drop=True)
    if len(a) != len(b) or not (a["gap_id"].values == b["gap_id"].values).all():
        raise ValueError("the two models are not scored on exactly the same gaps")
    return a, b

def vessel_bootstrap_ci(per_gap, col, stat="mean", B=BOOT_B, seed=BOOT_SEED, alpha=0.05):
    """95% confidence interval for ONE model's metric (percentile method, resampling vessels).
    per_gap: table with gap_id, ssvid and the error column `col` (one row per gap)."""
    d = per_gap[["gap_id", "ssvid", col]].sort_values("gap_id").reset_index(drop=True)
    W = _boot_weights(d["ssvid"].values, B, seed)
    boot = _weighted_stat(d[col].values, W, stat)
    lo, hi = np.percentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"value": _stat(d[col], stat), "ci_lo": float(lo), "ci_hi": float(hi),
            "n_gaps": int(len(d)), "n_vessels": int(d["ssvid"].nunique())}


def vessel_bootstrap_diff(per_gap_a, per_gap_b, col, stat="mean", B=BOOT_B, seed=BOOT_SEED, alpha=0.05):
    """Paired comparison A vs B on the same gaps. The CI and the p-value both come from the
    SAME bootstrap and test the SAME thing: the difference in the summary metric (A - B)."""
    a, b = _align(per_gap_a, per_gap_b, col)
    W = _boot_weights(a["ssvid"].values, B, seed)          # same resamples used for A and B
    boot = _weighted_stat(a[col].values, W, stat) - _weighted_stat(b[col].values, W, stat)
    stat_a, stat_b = _stat(a[col], stat), _stat(b[col], stat)
    lo, hi = np.percentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    # two-sided p: 2 x the smaller tail share, floored at 1/B, capped at 1 (spec 4.1)
    p = 2 * min(np.mean(boot <= 0), np.mean(boot >= 0))
    p = float(min(1.0, max(p, 1.0 / B)))
    gap_diff = a[col].values - b[col].values
    return {
        "stat_a": stat_a, "stat_b": stat_b, "diff": stat_a - stat_b,
        "pct_of_baseline": float(100 * (stat_a - stat_b) / stat_b) if stat_b != 0 else float("nan"),
        "ci_lo": float(lo), "ci_hi": float(hi), "p_boot": p,
        "share_a_better": float(np.mean(gap_diff < 0)),    # share of gaps where A has the smaller error
        "share_ties": float(np.mean(gap_diff == 0)),
        "n_gaps": int(len(a)), "n_vessels": int(a["ssvid"].nunique()), "B": int(B),
    }

def wilcoxon_by_vessel(per_gap_a, per_gap_b, col):
    """Sensitivity test (supporting evidence only): Wilcoxon signed-rank on ONE number per vessel
    (the vessel's mean difference). It tests the location of paired differences,
    NOT the difference of medians, so it can disagree with the bootstrap."""
    a, b = _align(per_gap_a, per_gap_b, col)
    d = (a[col] - b[col]).groupby(a["ssvid"]).mean()      # one value per vessel
    n_nonzero = int((d != 0).sum())
    if n_nonzero == 0:                                    # identical models: nothing to test
        return {"p_wilcoxon": 1.0, "n_vessels": int(len(d)), "n_nonzero": 0}
    res = sps.wilcoxon(d.values)                          # zero differences are dropped by default
    return {"p_wilcoxon": float(res.pvalue), "n_vessels": int(len(d)), "n_nonzero": n_nonzero}


def holm_adjust(pvalues):
    """Holm-Bonferroni adjusted p-values (step-down). Compare each result with alpha = 0.05."""
    p = np.asarray(pvalues, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj_sorted = np.minimum(1.0, (m - np.arange(m)) * p[order])   # smallest p is multiplied by m, next by m-1, ...
    adj_sorted = np.maximum.accumulate(adj_sorted)                # adjusted values never decrease
    adj = np.empty(m)
    adj[order] = adj_sorted
    return adj

def ci_table(per_gap_by_model, col, stat, B=BOOT_B, seed=BOOT_SEED):
    """One row per model: its metric with a 95% vessel-cluster CI."""
    rows = []
    for name, pg in per_gap_by_model.items():
        r = vessel_bootstrap_ci(pg, col, stat, B, seed)
        rows.append({"model": name, "metric": f"{stat} {col}", **r, "ci_halfwidth": (r["ci_hi"] - r["ci_lo"]) / 2})
    return pd.DataFrame(rows)


def compare_table(per_gap_by_model, comparisons, B=BOOT_B, seed=BOOT_SEED, alpha=0.05):
    """Run many paired comparisons. Each item of `comparisons` is a dict:
       {'a': model, 'b': baseline model, 'col': error column, 'stat': 'mean'|'median',
        'family': 'prereg' | 'exploratory', 'label': optional text}.
    Holm is applied ONLY across rows marked 'prereg'; exploratory rows get no Holm value."""
    rows = []
    for c in comparisons:
        pa, pb = per_gap_by_model[c["a"]], per_gap_by_model[c["b"]]
        r = vessel_bootstrap_diff(pa, pb, c["col"], c["stat"], B, seed, alpha)
        w = wilcoxon_by_vessel(pa, pb, c["col"])
        rows.append({
            "comparison": c.get("label", f"{c['a']} vs {c['b']}"), "family": c.get("family", "exploratory"),
            "metric": f"{c['stat']} {c['col']}", "a_value": r["stat_a"], "b_value": r["stat_b"],
            "diff": r["diff"], "pct_of_baseline": r["pct_of_baseline"],
            "ci_lo": r["ci_lo"], "ci_hi": r["ci_hi"], "ci_halfwidth": (r["ci_hi"] - r["ci_lo"]) / 2,
            "ci_excludes_0": bool(r["ci_lo"] > 0 or r["ci_hi"] < 0),
            "p_boot": r["p_boot"], "p_holm": np.nan, "p_wilcoxon": w["p_wilcoxon"],
            "share_a_better": r["share_a_better"], "n_gaps": r["n_gaps"], "n_vessels": r["n_vessels"],
        })
    df = pd.DataFrame(rows)
    pre = df["family"] == "prereg"
    if pre.any():
        df.loc[pre, "p_holm"] = holm_adjust(df.loc[pre, "p_boot"].values)
    return df
