"""LaTeX tables of the statistical comparisons (Supplementary), from the test tables written by
scripts/06_figures.py and notebooks/01_data.ipynb (results/figures/*_tests*.csv)."""


import numpy as np
import pandas as pd

NAMES = {"chi2": r"$\chi^2$", "ipr_max": "IPR", "mean_corr": r"$\bar{c}$", "std_corr": r"$\delta c$",
         "std_corr_corrected": r"$\delta c^{*}$", "n_modes": "Modes above noise",
         "Red": "Red", "UN": "Un", "Syn": "Syn", "Joint": "MI"}
ALT = {"two-sided": "two-sided", "less": "$<$", "greater": "$>$"}


def _p(p):
    if not np.isfinite(p):
        return "--"
    return f"{p:.3f}" if p >= 0.001 else f"{p:.1e}".replace("e-0", r"\times10^{-").replace("e-", r"\times10^{-") + "}"


def _num(v):
    """A value for the tables: three decimals, a typeset minus sign."""
    if v is None or not np.isfinite(v):
        return "--"
    s = f"{abs(v):.3f}" if abs(v) >= 0.0005 or v == 0 else f"{abs(v):.1e}"
    return ("$-$" if v < 0 else "") + s


def _medians(means, r, paired):
    """Medians of the two groups compared in row r, over the subjects used by the test (paired
    days: the subjects recorded on both days), and their difference; None if not available."""
    if means is None or r.measure not in means:
        return None
    g = means.assign(group=means["group"].astype(str))
    sel = lambda x: g.loc[g.group == str(x), ["subject", r.measure]].dropna()
    a, b = sel(r.a), sel(r.b)
    if paired:
        m = a.merge(b, on="subject", suffixes=("_a", "_b"))
        a, b = m[f"{r.measure}_a"], m[f"{r.measure}_b"]
    else:
        a, b = a[r.measure], b[r.measure]
    if len(a) == 0 or len(b) == 0:
        return None
    ma, mb = float(np.median(a)), float(np.median(b))
    return ma, mb, ma - mb


def _group(g):
    g = str(g)
    return g if g in ("Adult",) or g.startswith("P") else f"P{g}"


def _rows(t, extra=None, with_perm=False, means=None):
    rows = []
    for _, r in t.iterrows():
        alt = r.alternative
        comp = f"{_group(r.a)} {ALT.get(alt, alt)} {_group(r.b)}" if alt != "two-sided" else f"{_group(r.a)} vs {_group(r.b)}"
        paired = r.test == "Wilcoxon"
        p_r = _p(float(r.p_rank))
        p_r = f"${p_r}$" if "times" in p_r else p_r
        sym = "W" if paired else "U"
        stat = "--" if pd.isna(r.statistic) else f"${sym}={r.statistic:g}$"
        cells = ([extra] if extra is not None else []) + [
            NAMES.get(r.measure, r.measure), comp, "W" if paired else "MW",
            f"{int(r.n_a)} pairs" if paired else f"{int(r.n_a)}, {int(r.n_b)}"]
        if means is not None:
            med = _medians(means, r, paired)
            cells += [_num(v) for v in med] if med else ["--"] * 3
        cells += [stat, p_r]
        if with_perm:
            pp = _p(float(r.p_permutation)) if pd.notna(r.get("p_permutation", np.nan)) else "--"
            cells.append(f"${pp}$" if "times" in pp else pp)
        rows.append(cells)
    return rows


PERM_TEXT = (" Permutation test as a check: group labels shuffled (independent groups) or signs of the "
             "within-subject differences flipped (paired days), statistic the difference of means.")
TESTS_TEXT = ("A developmental day against adults (different animals): Mann--Whitney $U$ test (MW), $n$ subjects "
              "per group. Two developmental days (same animals): Wilcoxon signed-rank test (W) over the subjects "
              "recorded on both days. One-sided tests in the direction shown, two-sided tests marked vs.")
MEDIAN_TEXT = (" Medians are over subjects (for paired days, over the subjects recorded on both days), as in the "
               "box plots; the difference is the first median minus the second.")
MEDIAN_HEADER = ["Median 1", "Median 2", "Difference"]


def _read_means(path):
    """The subject means written next to a test table (one value per subject and day), or None."""
    return pd.read_csv(path, dtype={"group": str}) if path.exists() else None


def latex_table(rows, header, caption, label):
    cols = "l" * len(header)
    lines = [r"\begin{table}", r"\centering", r"\small", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             rf"\begin{{tabular}}{{{cols}}}", r"\hline", " & ".join(header) + r" \\", r"\hline"]
    lines += [" & ".join(c) + r" \\" for c in rows]
    lines += [r"\hline", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def write_all(cfg, log=print):
    """Writes results/figures/tables/*.tex for every test table found; returns the files written."""
    from .pipeline import figures_dir
    root = figures_dir(cfg)
    out = root / "tables"
    out.mkdir(parents=True, exist_ok=True)
    written = []
    perm = ["$p$ (permutation)"]

    for suffix, what in (("", "analysed groups of neurons"), ("_allcells", "random sets of all cells (no community detection)")):
        f = root / f"fig2_tests{suffix}.csv"
        if f.exists():
            t = pd.read_csv(f)
            t = t[t.n_a.fillna(0).astype(int).gt(0) & t.n_b.fillna(0).astype(int).gt(0)]
            has_perm = "p_permutation" in t and t.p_permutation.notna().any()
            means = _read_means(root / f"fig2_subject_means{suffix}.csv")
            header = (["Measure", "Comparison", "Test", "$n$"] + (MEDIAN_HEADER if means is not None else [])
                      + ["Statistic", "$p$"] + (perm if has_perm else []))
            cap = (f"Statistical comparisons of Fig.~2 ({what}), one value per subject and day. " + TESTS_TEXT
                   + (MEDIAN_TEXT if means is not None else "") + (PERM_TEXT if has_perm else ""))
            dst = out / f"fig2_tests{suffix}.tex"
            dst.write_text(latex_table(_rows(t, with_perm=has_perm, means=means), header, cap, f"tab:fig2_tests{suffix}"))
            written.append(dst)

    for stem, fig, what in (("fig6_data_tests", "Fig.~6", "P14 and adults"), ("supp_pid_tests", "the supplementary PID figure", "ages")):
        parts = []
        for S in cfg["pid"]["source_sizes"]:
            f = root / f"{stem}_S{S}.csv"
            if f.exists():
                t = pd.read_csv(f)
                t = t[t.n_a.fillna(0).astype(int).gt(0) & t.n_b.fillna(0).astype(int).gt(0)]
                means = _read_means(root / f"{stem.replace('_tests', '_subject_means')}_S{S}.csv")
                parts.append((S, t, means))
        if parts:
            has_perm = any("p_permutation" in t and t.p_permutation.notna().any() for _, t, _ in parts)
            has_means = all(m is not None for _, _, m in parts)
            rows = [r for S, t, m in parts
                    for r in _rows(t, extra=str(S), with_perm=has_perm, means=m if has_means else None)]
            header = (["Source size", "Atom", "Comparison", "Test", "$n$"] + (MEDIAN_HEADER if has_means else [])
                      + ["Statistic", "$p$"] + (perm if has_perm else []))
            cap = (f"Statistical comparisons of {fig}: PID atoms between {what}, one value per subject and day. "
                   + TESTS_TEXT + (MEDIAN_TEXT if has_means else "") + (PERM_TEXT if has_perm else ""))
            dst = out / f"{stem}.tex"
            dst.write_text(latex_table(rows, header, cap, f"tab:{stem}"))
            written.append(dst)
    from . import alternatives, background, shared, trends
    for name, fn in (("supp_shared_windows", shared.window_table),
                     ("supp_network_alone", shared.network_alone_table),
                     ("supp_heterogeneity", shared.heterogeneity_table),
                     ("supp_background_stages", shared.background_table),
                     ("supp_input_only", background.input_only_table),
                     ("supp_background_communities", background.communities_table),
                     ("supp_dominant_mode", alternatives.dominant_mode_table),
                     ("supp_robustness", alternatives.robustness_table),
                     ("supp_families", alternatives.families_table),
                     ("supp_within_animal_trends", trends.table)):
        tex = fn(cfg)                                          # None if the results of its step are missing
        if tex:
            dst = out / f"{name}.tex"
            dst.write_text(tex)
            written.append(dst)
    f = root / "supplementary" / "supp_spatial_clustering.csv"
    if f.exists():
        dst = out / "supp_spatial_clustering.tex"
        dst.write_text(spatial_clustering_table(pd.read_csv(f, dtype={"group": str})))
        written.append(dst)
    for w in written:
        log(f"table: {w}")
    return written


def spatial_clustering_table(sc):
    """Summary per age of the spatial clustering (modularity.spatial_clustering): number of
    recordings and distance ratio (the effect size). The caption gives the age trend of the ratio,
    tested with the animal as the unit (trends.py)."""
    sc = sc.copy()
    sc["group"] = sc.group.astype(str)
    order = sorted(sc.group.unique(), key=lambda g: (g == "Adult", int(g) if g != "Adult" else 0))
    rows = []
    for g in order:
        d = sc[sc.group == g]
        rows.append([_group(g), str(len(d)), f"{d.ratio.median():.2f}", f"{d.ratio.min():.2f}--{d.ratio.max():.2f}"])
    header = ["Age", "Recordings", "Distance ratio (median)", "Range"]
    from . import trends
    tr = trends.trend(sc, "ratio")
    n, k = tr["n_animals"], tr.get("n_same_sign", 0)
    words = {3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}
    trend_text = ""
    if "p_wilcoxon" in tr:
        trend_text = (f" Over development the ratio {'increases' if tr['mean'] > 0 else 'decreases'} with age"
                      f"{' towards 1' if tr['mean'] > 0 else ''} in "
                      + (f"all {words.get(n, n)} animals" if k == n else f"{k} of {n} animals")
                      + f" (Wilcoxon signed-rank test over the slopes of the animals, $p={_p(tr['p_wilcoxon'])}$; "
                      r"Table~\ref{tab:supp_within_animal_trends}).")
    cap = ("Spatial clustering of the functional communities. For each recording with at least two communities, "
           "the mean distance between neurons of the same community was divided by the mean distance between "
           "all pairs of neurons of the communities, which is its expected value if the community labels were "
           "assigned at random (keeping the community sizes). A ratio of 1 means no spatial "
           "clustering; a ratio of 0.8 means that neurons of the same community are 20\\% closer to each other "
           "than expected by chance. Community detection uses only the activity, so the spatial clustering is "
           "independent of the detection." + trend_text + " Adults: one recording per imaging plane.")
    return latex_table(rows, header, cap, "tab:supp_spatial_clustering")
