"""Aggregation per subject and group comparisons."""

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, permutation_test, wilcoxon


def per_subject_mean(df, value_cols, by=("group", "subject")):
    """Average community-level rows within each subject and day (the unit of the statistics)."""
    return df.groupby(list(by), sort=False)[list(value_cols)].mean().reset_index()


def _clean(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a[~np.isnan(a)], b[~np.isnan(b)]


def mann_whitney(a, b, alternative="two-sided"):
    """Mann-Whitney U test. Returns (U, p). Exact p for small samples without ties."""
    a, b = _clean(a, b)
    if len(a) == 0 or len(b) == 0:
        return np.nan, np.nan
    res = mannwhitneyu(a, b, alternative=alternative)
    return float(res.statistic), float(res.pvalue)


def wilcoxon_paired(a, b, alternative="two-sided"):
    """Wilcoxon signed-rank test of a - b over matched pairs (NaN pairs dropped). Returns (W, p).
    Exact p for small samples without ties (n = 4 pairs: smallest two-sided p is 0.125)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    d = a[ok] - b[ok]
    if len(d) == 0 or np.all(d == 0):
        return np.nan, np.nan
    res = wilcoxon(d, alternative=alternative)
    return float(res.statistic), float(res.pvalue)


def permutation_paired(a, b, alternative="two-sided", statistic="mean_difference", n_resamples=100_000, seed=0):
    """Paired permutation test: the sign of each within-pair difference a - b is flipped at random
    (every flip enumerated for few pairs). Returns (mean or median difference, p)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    a, b = a[ok], b[ok]
    if len(a) < 2:
        return np.nan, np.nan
    f = np.mean if statistic == "mean_difference" else np.median

    def stat(x, y, axis):
        return f(x - y, axis=axis)

    res = permutation_test((a, b), stat, permutation_type="samples", alternative=alternative,
                           n_resamples=n_resamples, vectorized=True, random_state=seed)
    return float(res.statistic), float(res.pvalue)


def permutation(a, b, alternative="two-sided", statistic="mean_difference", n_resamples=100_000, seed=0):
    """Permutation test of the difference between two groups. Returns (statistic, p).

    statistic: "mean_difference" (mean a - mean b) or "median_difference". The group labels are
    shuffled; with few subjects every relabelling is enumerated (exact test). alternative "less"
    tests whether a is smaller than b, as for the Mann-Whitney test.
    """
    a, b = _clean(a, b)
    if len(a) < 2 or len(b) < 2:          # no relabelling possible
        return np.nan, np.nan
    f = np.mean if statistic == "mean_difference" else np.median

    def stat(x, y, axis):
        return f(x, axis=axis) - f(y, axis=axis)

    res = permutation_test((a, b), stat, permutation_type="independent", alternative=alternative,
                           n_resamples=n_resamples, vectorized=True, random_state=seed)
    return float(res.statistic), float(res.pvalue)


def stars(p):
    """* p < 0.05, ** p < 0.005, *** p < 0.0005."""
    if not np.isfinite(p):
        return "n/a"
    if p < 0.0005:
        return "***"
    if p < 0.005:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def is_paired(t):
    """Two developmental days are measured in the same subjects (paired); a day against adults
    compares different animals (independent). A test can force it with `paired: true/false`."""
    if "paired" in t:
        return bool(t["paired"])
    return str(t["a"]) != "Adult" and str(t["b"]) != "Adult"


def run_tests(subject_means, measure, tests, perm=None):
    """Run the comparisons listed in the configuration for one measure, with two tests each.

    tests: list of dicts {a: group, b: group, alternative: two-sided|less|greater[, paired]}.
    Independent groups (a developmental day against adults): Mann-Whitney U test and permutation
    test of the difference of means (group labels shuffled). Paired groups (two developmental days,
    same subjects): only subjects with both days, Wilcoxon signed-rank test and paired permutation
    test (signs of the within-subject differences flipped).
    perm: options of the permutation test (statistic, n_resamples, seed).
    Returns one row per comparison: test used, n per group (paired: number of pairs), rank-test
    statistic (U or W) and p, permutation statistic and p, and the stars of each.
    """
    perm = perm or {}
    rows = []
    for t in tests:
        alt = t.get("alternative", "two-sided")
        sel = lambda g: subject_means.loc[subject_means["group"] == str(g), ["subject", measure]]
        if is_paired(t):
            m = sel(t["a"]).merge(sel(t["b"]), on="subject", suffixes=("_a", "_b")).dropna()
            a, b = m[f"{measure}_a"], m[f"{measure}_b"]
            w, p_rank = wilcoxon_paired(a, b, alt)
            d, p_perm = permutation_paired(a, b, alt, **perm)
            test, n_a, n_b = "Wilcoxon", len(m), len(m)
        else:
            a, b = sel(t["a"])[measure], sel(t["b"])[measure]
            w, p_rank = mann_whitney(a, b, alt)
            d, p_perm = permutation(a, b, alt, **perm)
            test, n_a, n_b = "Mann-Whitney", int(a.notna().sum()), int(b.notna().sum())
        rows.append(dict(measure=measure, a=str(t["a"]), b=str(t["b"]), alternative=alt, test=test,
                         n_a=n_a, n_b=n_b, statistic=w, p_rank=p_rank, sig_rank=stars(p_rank),
                         perm_statistic=d, p_permutation=p_perm, sig_permutation=stars(p_perm)))
    return pd.DataFrame(rows)
