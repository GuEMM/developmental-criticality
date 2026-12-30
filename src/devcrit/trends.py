"""Trends with age tested with the animal as the unit (Supplementary table supp_within_animal_trends).

The days of one animal are related, so they do not count as independent points. Every measure gives one slope with
age per animal (least squares over its analysed days, animals with at least MIN_DAYS of them), and the slopes are
compared with zero with a Wilcoxon signed-rank test and a one-sample t test. For lambda_1/lambda_2 in the communities
against random sets of all cells (Fig. S5), each animal gives its mean log ratio.
"""

import numpy as np
import pandas as pd
from scipy import stats as st

from . import figure2, pipeline, shared

MIN_DAYS = 3
MEASURES = ("chi2", "ipr_max", "mean_corr", "std_corr_corrected", "n_modes")


def animal_level(x, alternative="two-sided"):
    """Wilcoxon signed-rank and t test against zero of one value per animal, with the mean and its 95 % confidence
    interval, the number of animals with the sign of the mean, and the smallest p the Wilcoxon test can give."""
    x = np.asarray(x, float)
    n = len(x)
    if n < MIN_DAYS or np.ptp(x) == 0:
        return dict(n_animals=n, mean=float(x.mean()) if n else np.nan)
    lo, hi = st.t.interval(0.95, n - 1, x.mean(), st.sem(x))
    return dict(n_animals=n, mean=float(x.mean()), ci_low=float(lo), ci_high=float(hi),
                n_same_sign=int((np.sign(x) == np.sign(x.mean())).sum()),
                p_wilcoxon=float(st.wilcoxon(x, alternative=alternative).pvalue),
                p_wilcoxon_min=(2 if alternative == "two-sided" else 1) / 2 ** n,
                p_t=float(st.ttest_1samp(x, 0, alternative=alternative).pvalue))


def animal_slopes(d, col):
    """One row per animal: slope of `col` with age over the developmental days (rows of d: group, subject, col)."""
    d = d[d.group.astype(str) != "Adult"].dropna(subset=[col])
    d = d.assign(age=d.group.astype(int))
    fit = lambda x: float(np.polyfit(x.age, x[col], 1)[0]) if np.ptp(x[col]) > 0 else 0.0     # exactly 0 if constant
    return pd.DataFrame([dict(subject=s, days=len(x), slope=fit(x)) for s, x in d.groupby("subject")
                         if len(x) >= MIN_DAYS], columns=["subject", "days", "slope"])


def trend(d, col):
    """Animal-level test (animal_level) of the slopes of `col` with age."""
    return animal_level(animal_slopes(d, col).slope)


def _spatial_file(cfg):
    return pipeline.figures_dir(cfg, "supplementary") / "supp_spatial_clustering.csv"


def compute(cfg):
    """(tests, slopes). tests: one row per measure, with its part ("communities", "all" or "spatial"). Measures whose
    results are missing (step 9, or the spatial clustering of 06_figures.py --only supp_modularity) are left out."""
    jobs = []
    for part in ("communities", "all"):
        m = figure2.subject_means(cfg, community=part)
        jobs += [(part, q, m, q) for q in MEASURES]
        if part == "communities" and shared.output_file(cfg, shared.windows(cfg)[0]).exists():
            jobs.insert(len(jobs) - 1, (part, "l1_over_l2", shared.subject_means(cfg), "l1_over_l2"))
    if _spatial_file(cfg).exists():
        jobs.append(("spatial", "ratio", pd.read_csv(_spatial_file(cfg), dtype={"group": str}), "ratio"))
    tests = pd.DataFrame([dict(part=part, measure=name, **trend(d, col)) for part, name, d, col in jobs])
    slopes = [animal_slopes(d, col).assign(part=part, measure=name) for part, name, d, col in jobs]
    slopes = pd.concat([x for x in slopes if len(x)] or slopes[:1], ignore_index=True)       # without empty measures
    return tests, slopes


def save(cfg, log=print):
    """Writes the tests and the slopes in results/figures/supplementary; returns the tests."""
    tests, slopes = compute(cfg)
    out = pipeline.figures_dir(cfg, "supplementary")
    tests.to_csv(out / "supp_within_animal_trends.csv", index=False)
    slopes.to_csv(out / "supp_within_animal_slopes.csv", index=False)
    log(f"trends with age, one slope per animal: {out / 'supp_within_animal_trends.csv'}")
    return tests


PARTS = (("communities", r"Communities (analysed groups of Fig.~\ref{fig:2})"),
         ("all", r"All cells (random sets of Fig.~\ref{fig:S_allcells})"),
         ("spatial", r"Accepted communities of any size (Table~\ref{tab:supp_spatial_clustering})"))


def _decimals(ci_low, ci_high):
    """Decimals that show the confidence interval with about two significant digits."""
    half = (ci_high - ci_low) / 2
    return int(np.clip(1 - np.floor(np.log10(half)), 2, 6)) if half > 0 else 3


def _p(p):
    return "$<$0.001" if p < 0.001 else f"{p:.4f}" if abs(p - 0.0625) < 1e-9 else f"{p:.3f}" if p < 0.1 else f"{p:.2f}"


def table(cfg):
    """LaTeX table of compute, or None if step 4 has not been run."""
    from .tables import NAMES, latex_table
    if not pipeline.measures_files(cfg)[0].exists():
        return None
    t, _ = compute(cfg)
    t = t[t.n_animals >= MIN_DAYS]
    if "p_t" not in t or not len(t):
        return None
    names = dict(NAMES, n_modes="Modes above noise", l1_over_l2=r"$\lambda_1/\lambda_2$", ratio="Distance ratio")
    rows = []
    for part, title in PARTS:
        d = t[t.part == part]
        if not len(d):
            continue
        rows.append([rf"\multicolumn{{6}}{{l}}{{\emph{{{title}}}}}"])
        for _, r in d.iterrows():
            if not np.isfinite(r.p_t):
                rows.append([names[r.measure], "--", "--", "--", "--", "--"])
                continue
            k = _decimals(r.ci_low, r.ci_high)
            num = lambda v: ("$-$" if v < 0 else "") + f"{abs(v):.{k}f}"
            rows.append([names[r.measure], num(r["mean"]), f"{num(r.ci_low)} to {num(r.ci_high)}",
                         f"{int(r.n_same_sign)} of {int(r.n_animals)}", _p(r.p_wilcoxon), _p(r.p_t)])
    words = {3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}
    minima = sorted(set(zip(t.n_animals, t.p_wilcoxon_min.dropna())))
    smallest = ", and ".join((f"With {words.get(n, n)} animals the smallest $p$ that the Wilcoxon test can give is {_p(p)}"
                              if i == 0 else f"with {words.get(n, n)} it is {_p(p)}") for i, (n, p) in enumerate(minima))
    ages = [a for v in pipeline.dev_subjects(cfg).values() for a in v]
    cap = (rf"\textbf{{Trends with age between P{min(ages)} and P{max(ages)}, with the animal as the unit.}} One slope per "
           r"animal, fitted by least squares over all its analysed days (at least three). The table gives the mean slope "
           r"per day over animals with its 95\% confidence interval, the number of animals whose slope has the sign of the "
           r"mean, and the two-sided $p$ of a Wilcoxon signed-rank test and of a one-sample $t$ test of the slopes against "
           rf"zero. {smallest}. The $p$-values are not corrected for multiple comparisons.")
    return latex_table(rows, ["Measure", "Mean slope per day", r"95\% interval", "Same sign", "$p$ (Wilcoxon)",
                              "$p$ ($t$ test)"], cap, "tab:supp_within_animal_trends")
