"""Figure 2 and the other age figures: box plots of subject means across development and in adults
(also the supplementary figure of the PID measures across ages).

Construction:
  - every measure is first averaged over the analysed groups of each subject and day (adults:
    over planes and communities of each subject); only these means are independent, so the
    boxes, points and tests use them;
  - measures are drawn in stacked panels, boxes with matplotlib defaults and the subject means in blue;
  - significance brackets with *, **, *** for p < 0.05, 0.005, 0.0005 of the rank test (Mann-Whitney against
    adults, Wilcoxon signed-rank between developmental days). The tables also give a permutation test.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import plotting, pipeline, stats

CM = 1 / 2.54
FS = 12
STAR_FS = 9

def labels(cfg):
    return {"chi2": cfg["figure1"]["synchrony_label"], "ipr_max": "IPR", "mean_corr": r"$\bar{c}$",
            "std_corr": r"$\delta c$", "std_corr_corrected": r"$\delta c^{*}$", "n_modes": "significant modes",
            "Red": "Red", "UN": "Un", "Syn": "Syn", "Joint": "MI"}


def subject_means(cfg, community="communities"):
    """One row per subject and day (adults: per subject), measures averaged over the analysed
    groups. community="all": the all-cells control instead of the communities."""
    df, _ = pipeline.load_measures(cfg)
    df = df[df.community == pipeline.ALL_CELLS] if community == "all" else df[df.community != pipeline.ALL_CELLS]
    return stats.per_subject_mean(df, [c for c in labels(cfg) if c in df])


def _bracket(ax, data, x1, x2, p, position="up", cc=0.15, floor=None):
    """Significance bracket between boxes x1 and x2 (1-based), above (or below) the higher (lower)
    of the two boxes; the stars sit just beyond the bracket. Returns the y extent
    used, so the axis can be made to include the text."""
    if position == "up":
        s = max(np.max(data[x1 - 1]), np.max(data[x2 - 1]))
        y, h = 1.1 * s, (cc - 0.03) * s
        if floor is not None and y < floor:          # above the brackets already drawn
            y = floor
    else:
        s = min(np.min(data[x1 - 1]), np.min(data[x2 - 1]))
        y, h = 0.9 * s, -(cc / 2 - 0.03) * s
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=1, c="k")
    sig = stats.stars(p)
    ax.annotate(sig, ((x1 + x2) / 2, y + h), xytext=(0, 1 if position == "up" else -1), textcoords="offset points",
                ha="center", va="bottom" if position == "up" else "top",
                fontsize=STAR_FS - (1 if sig == "ns" else 0))
    return y + h


def figure(cfg, spec, means, tests_table=None, section="figure2"):
    """One stacked figure: spec = {name, measures, size_cm}; groups and tests from cfg[section]."""
    sec = cfg[section]
    groups = [str(g) for g in sec["groups"]]
    ticks = sec.get("tick_labels") or [g if g == "Adult" else f"P{g}" for g in groups]
    meas = [q for q in spec["measures"] if q in means]
    if not meas:
        return None
    if sec.get("show_n", False):                          # number of subjects under each tick label
        n = [max(int(means.loc[means.group == g, q].notna().sum()) for q in meas) for g in groups]
        ticks = [f"{t}\n$n={k}$" for t, k in zip(ticks, n)]
    w, h = spec["size_cm"]
    fig, axes = plotting.subplots(len(meas), 1, figsize=(w * CM, h * CM), squeeze=False)
    lab = labels(cfg)
    for k, (ax, q) in enumerate(zip(axes[:, 0], meas)):
        data = [means.loc[means.group == g, q].dropna().values for g in groups]
        for i, d in enumerate(data):
            ax.scatter(np.full(len(d), i + 1), d, color="b", s=spec.get("point_size", 5))
        ax.boxplot([d if len(d) else [np.nan] for d in data])
        lo, hi = ax.get_ylim()
        ends, top = [], None
        tests_cfg = sec.get("tests") or []
        tq = tests_cfg.get(q, []) if isinstance(tests_cfg, dict) else tests_cfg   # per measure, or one list
        todo = [t for t in tq if str(t["a"]) in groups and str(t["b"]) in groups]
        if tests_table is None or not sec.get("brackets", True):                 # no significance bars (p-values in the tables)
            todo = []
        # short brackets first; longer ones stacked above them
        todo.sort(key=lambda t: abs(groups.index(str(t["a"])) - groups.index(str(t["b"]))))
        for t in todo:
            a, b = str(t["a"]), str(t["b"])
            row = tests_table[(tests_table.measure == q) & (tests_table.a == a) & (tests_table.b == b)]
            x1, x2 = sorted((groups.index(a) + 1, groups.index(b) + 1))
            if len(row) and len(data[x1 - 1]) and len(data[x2 - 1]):
                pos = t.get("position", "up")
                e = _bracket(ax, data, x1, x2, row.p_rank.iloc[0], pos, t.get("cc", 0.15),
                             floor=None if top is None else top + 0.12 * (hi - lo))
                ends.append(e)
                if pos == "up":
                    top = e if top is None else max(top, e)
        # room for the brackets and their stars inside the axis
        if ends:
            span = max(max(ends + [hi]) - min(ends + [lo]), 1e-12)
            ax.set_ylim(min(lo, min(ends) - 0.1 * span), max(hi, max(ends) + 0.1 * span))
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=FS)
        ax.set_xticks(range(1, len(groups) + 1), ticks, fontsize=FS)
        ax.set_ylabel(lab[q], fontsize=FS)
        if spec.get("panel_letters"):
            ax.set_title(f"({'abcdefgh'[k]})", fontsize=FS, x=-0.2, y=0.8)
        if k < len(meas) - 1:
            ax.tick_params(axis="x", labelbottom=False)
    axes[-1, 0].set_xlabel(sec.get("xlabel", "Age"), fontsize=FS)
    fig.subplots_adjust(hspace=0.3)
    return fig


def all_tests(cfg, means, measures):
    """The comparisons listed in figure2.tests for `measures`, each with the rank test and the permutation test."""
    rows = [stats.run_tests(means, q, t, cfg["figure2"]["permutation"])
            for q, t in cfg["figure2"]["tests"].items() if q in measures]
    return pd.concat(rows, ignore_index=True)


def panels(cfg, community="communities"):
    """({file name: figure}, tests table, subject means). Communities: fig2_<name>_mwu (results/figures/fig2);
    control without communities: supp_allcells_<name>_mwu (results/figures/supplementary)."""
    from .figures import label_panels
    means = subject_means(cfg, community)
    specs = cfg["figure2"]["figures"]
    tests = all_tests(cfg, means, {q for spec in specs for q in spec["measures"]})
    prefix = "fig2_" if community == "communities" else "supp_allcells_"
    return label_panels({f"{prefix}{s['name']}_mwu": figure(cfg, s, means, tests) for s in specs}), tests, means


# --------------------------------------------------------------------------
# Supplementary: PID measures across ages (section supplementary_pid of the configuration)
# --------------------------------------------------------------------------

PID_ATOMS = ("Red", "UN", "Syn", "Joint")


def pid_subject_means(cfg, S):
    """PID per subject and day (adults: per subject), averaged over the analysed groups."""
    d = pipeline.load_pid(cfg, S)
    est = cfg["figure6"]["estimator"]
    d = d.rename(columns={f"{est}_{k}_mean": k for k in PID_ATOMS})
    return stats.per_subject_mean(d, list(PID_ATOMS))


def pid_panels(cfg, S):
    """({file name: figure}, tests table, subject means) for source size S: Red, Un, Syn and MI
    across ages, with the comparisons of supplementary_pid.tests (both tests)."""
    sec = cfg["supplementary_pid"]
    means = pid_subject_means(cfg, S)
    rows = [stats.run_tests(means, q, sec["tests"], cfg["figure2"]["permutation"]) for q in PID_ATOMS]
    tests = pd.concat(rows, ignore_index=True)
    spec = {"name": f"pid_S{S}", "measures": list(PID_ATOMS), "size_cm": sec["size_cm"]}
    from .figures import label_panels
    return label_panels({f"supp_pid_S{S}_mwu": figure(cfg, spec, means, tests, section="supplementary_pid")}), tests, means


# --------------------------------------------------------------------------
# Supplementary: number of collective modes above the noise level across ages
# --------------------------------------------------------------------------

def modes_trend(cfg):
    """(figure, statistics) of the number of modes above the noise level (n_modes) per subject and day. Development:
    one line per subject, and a least-squares line over all subject-days as a guide. The trend is tested with the
    animal as the unit (trends.trend). Adults: a separate box at the right, not in the fit."""
    from . import trends
    S = cfg["supplementary_modes"]
    m = subject_means(cfg).dropna(subset=["n_modes"])
    dev = m[m.group != "Adult"].copy()
    dev["age"] = dev.group.astype(int)
    slope, icpt = np.polyfit(dev.age, dev.n_modes, 1)
    st = trends.trend(m, "n_modes")

    w, h = S.get("size_cm", [12, 8])
    fig, ax = plotting.subplots(figsize=(w * CM, h * CM))
    labs = cfg["development"]["subject_labels"]
    subjects = sorted(dev.subject.unique())
    cmap = plt.get_cmap(S.get("cmap", "tab10"))
    for i, s in enumerate(subjects):
        d = dev[dev.subject == s].sort_values("age")
        ax.plot(d.age, d.n_modes, "-o", color=cmap(i % 10), ms=4, lw=1, alpha=0.85, label=labs.get(s, s))
    ages = np.arange(dev.age.min(), dev.age.max() + 1)
    ax.plot(ages, slope * ages + icpt, "k--", lw=1.8, zorder=5)
    ticks, tlabels = list(ages), [f"P{a}" for a in ages]
    if (m.group == "Adult").any():
        xa = ages.max() + 1.5
        va = m.loc[m.group == "Adult", "n_modes"].values
        ax.boxplot([va], positions=[xa], widths=0.6, showfliers=False, manage_ticks=False)
        ax.scatter(np.full(len(va), xa), va, s=14, color="0.3", zorder=3)
        ax.axvline(ages.max() + 0.75, color="0.6", ls=":", lw=1)
        ticks.append(xa)
        tlabels.append("Adult")
    ax.set_xticks(ticks, tlabels, fontsize=FS - 1)
    ax.set_xlabel("Age", fontsize=FS)
    ax.set_ylabel("Modes above noise level", fontsize=FS)
    ax.tick_params(labelsize=FS - 1)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=FS - 3, loc="center left", bbox_to_anchor=(1.01, 0.5), title="Subject",
              title_fontsize=FS - 3)
    fig.tight_layout()
    return fig, st


# --------------------------------------------------------------------------
# Supplementary: dominance of the leading mode, communities against all cells
# --------------------------------------------------------------------------

def dominance_table(cfg):
    """lambda_1 / lambda_2 of the averaged spectrum, per subject and day: the all-cells control and the
    mean over the accepted communities (c_*), for the recordings that have them (days analysed as
    one population are identical in both by construction and are left out)."""
    df, arr = pipeline.load_measures(cfg)
    df = df.copy()
    df["ratio"] = [arr[f"eigvals_{i}"][0] / arr[f"eigvals_{i}"][1] for i in df.index]
    key = ["group", "subject"]
    allc = df[df.community == pipeline.ALL_CELLS].groupby(key).ratio.mean().rename("all_cells")
    comm = df[df.community.astype(str).str.startswith("c_")].groupby(key).ratio.mean().rename("communities")
    t = pd.concat([allc, comm], axis=1).dropna().reset_index()
    t["gain"] = t.communities / t.all_cells
    return t


def dominance_figure(cfg, t=None):
    """(figure, statistics): lambda_1/lambda_2 per age, all cells (grey) and communities (blue), the two
    values of each subject-day joined by a line. The statistics count the recordings in which the
    leading mode is more dominant within the communities, and test it with the animal as the unit (one mean log ratio
    per animal, one-sided, trends.animal_level), for the developmental data and for the adults."""
    from . import trends
    t = dominance_table(cfg) if t is None else t
    S = cfg.get("supplementary_dominance", {})
    groups = [str(g) for g in S.get("groups", cfg["figure2"]["groups"]) if str(g) in set(t.group)]
    w, h = S.get("size_cm", [14, 7])
    fig, ax = plotting.subplots(figsize=(w * CM, h * CM))
    off = 0.17
    for i, g in enumerate(groups):
        d = t[t.group == g]
        x = i + 1
        for _, r in d.iterrows():
            ax.plot([x - off, x + off], [r.all_cells, r.communities], "-", color="0.75", lw=0.8, zorder=1)
        ax.scatter(np.full(len(d), x - off), d.all_cells, s=14, color="0.45", zorder=2,
                   label="All cells" if i == 0 else None)
        ax.scatter(np.full(len(d), x + off), d.communities, s=14, color="b", zorder=2,
                   label="Communities" if i == 0 else None)
        for xx, v in ((x - off, d.all_cells), (x + off, d.communities)):
            ax.plot([xx - 0.12, xx + 0.12], [np.median(v)] * 2, "-k", lw=1.5, zorder=3)
    ax.set_yscale("log")
    from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator
    vals = np.r_[t.all_cells, t.communities]
    ticks = [v for v in (1, 1.5, 2, 3, 4, 6, 8, 10, 15, 20, 30) if vals.min() / 1.2 <= v <= vals.max() * 1.2]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_yticklabels([f"{v:g}" for v in ticks])
    ax.set_xticks(range(1, len(groups) + 1), [g if g == "Adult" else f"P{g}" for g in groups], fontsize=FS - 1)
    ax.set_ylabel(r"$\lambda_1/\lambda_2$", fontsize=FS)
    ax.set_xlabel(cfg["figure2"].get("xlabel", "Age"), fontsize=FS)
    ax.tick_params(labelsize=FS - 1)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=FS - 2, loc="upper right")
    st = {}
    for name, d in (("development", t[t.group != "Adult"]), ("adult", t[t.group == "Adult"])):
        if len(d):
            r = trends.animal_level(np.log(d.gain).groupby(d.subject).mean(), "greater")
            st.update({f"{name}_recordings": len(d), f"{name}_more_dominant": int((d.gain > 1).sum()),
                       f"{name}_mean_factor": float(np.exp(r["mean"])), f"{name}_animals": r["n_animals"],
                       f"{name}_animals_same_sign": r.get("n_same_sign"), f"{name}_p_wilcoxon": r.get("p_wilcoxon")})
    fig.tight_layout()
    return fig, st
