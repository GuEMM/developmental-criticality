"""Collective modes within the analysed groups (Supplementary).

On random sets of n neurons of each analysed group (as the measures and the PID), from the correlation matrix R
of the coarse-grained activity: mean and standard deviation of the pairwise correlations, and the two largest
eigenvalues and their ratio. For several coarse-graining windows (robustness).

The model (model_reference) is analysed with the same code, on Gaussian samples of its covariance: the stages of
Figs. 3 and 6 (with the structured background of model.background), their network-intrinsic dynamics (no background), and
the early stage with heterogeneous private noise.
"""

import numpy as np
import pandas as pd

from . import coarse, network, pipeline, pid as pidmod, stats

MEASURES = ("mean_corr", "std_corr", "lambda1", "lambda2", "l1_over_l2")


MIN_EXTRA = 50          # samples required beyond the number of neurons of a set (R singular otherwise)


def _section(cfg):
    S = dict(n_sets=30, windows_s=[1, 2, 3, 5], seed=0, model_samples=1200, model_networks=5,
             model_seed=0, heterogeneity_control={"noise_sD": 1.2, "q": 0.44})
    S.update(cfg.get("shared_structure") or {})
    return S


def set_measures(X):
    """Quantities of one set of neurons, X: (n, T) coarse-grained activity. None if R is not usable (fewer than
    MIN_EXTRA samples beyond the number of neurons, or a silent neuron)."""
    if X.shape[1] < X.shape[0] + MIN_EXTRA:
        return None
    R = np.corrcoef(X)
    if not np.all(np.isfinite(R)):
        return None
    w = np.sort(np.linalg.eigvalsh(R))[::-1]
    off = R[np.triu_indices(R.shape[0], 1)]
    return dict(w=w, cbar=off.mean(), dc=off.std())


def summarize(sets):
    """One row from the list of set_measures outputs of a group (mean over sets)."""
    sets = [s for s in sets if s is not None]
    if not sets:
        return {}
    w = np.array([s["w"] for s in sets])
    return dict(n_sets=len(sets), mean_corr=float(np.mean([s["cbar"] for s in sets])),
                std_corr=float(np.mean([s["dc"] for s in sets])),
                lambda1=float(w[:, 0].mean()), lambda2=float(w[:, 1].mean()), l1_over_l2=float(np.mean(w[:, 0] / w[:, 1])))


def group_measures(series, n, n_sets, rng):
    """Summary of one group: series = list of (n_group, T) coarse-grained segments (adults: several);
    n_sets random sets of n neurons per segment."""
    sets = []
    for xc in series:
        m = xc.shape[0]
        for _ in range(n_sets):
            sel = rng.choice(m, n, replace=False) if m > n else np.arange(m)
            sets.append(set_measures(xc[sel]))
    return summarize(sets)


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------

def output_file(cfg, window):
    return pipeline.results_dir(cfg, "shared") / f"shared_per_day_w{window:g}s.csv"


def windows(cfg):
    """Coarse-graining windows (s): analysis.window_s first (the main analysis), then the others of
    shared_structure.windows_s (robustness)."""
    main = float(cfg["analysis"]["window_s"])
    return [main] + [float(w) for w in _section(cfg)["windows_s"] if float(w) != main]


def run(cfg, overwrite=False, log=print):
    """Collective-mode measures of every analysed group (the groups and the activity of the measures and the
    PID), for each coarse-graining window. One CSV per window; existing files are kept unless overwrite."""
    S = _section(cfg)
    n = int(cfg["analysis"]["n_neurons"])
    for w in windows(cfg):
        f = output_file(cfg, w)
        if f.exists() and not overwrite:
            log(f"shared structure ({w:g} s): up to date ({f.name})")
            continue
        rng = np.random.default_rng([int(S["seed"]), int(round(10 * w))])
        rows = []

        def add(segments, crec, fs, **meta):
            for name, ci in pipeline.analysed(cfg, crec).items():
                series = [coarse.coarse_grain(g[ci], fs, w) for g in segments]
                r = group_measures(series, n, int(S["n_sets"]), rng)
                if r:
                    rows.append(dict(meta, community=name, n_cells=len(ci), n_windows=series[0].shape[1],
                                     n_segments=len(series), **r))
                else:
                    log(f"  {meta['subject']} {meta['group']} {name}: {series[0].shape[1]} windows of {w:g} s, "
                        f"too few for {n} neurons, skipped")

        for s, ages in pipeline.dev_subjects(cfg).items():
            for age in ages:
                add([pipeline.load_dev_activity(cfg, s, age)], pipeline.load_communities(cfg, s, age),
                    cfg["development"]["frame_rate_hz"], group=str(age), subject=s, plane=0)
            log(f"shared structure ({w:g} s): {s}")
        for rec in pipeline.adult_recordings(cfg):
            add(pipeline.adult_segments(cfg, rec), pipeline.load_communities(cfg, rec["subject"], plane=rec["plane"]),
                cfg["adult"]["frame_rate_hz"], group="Adult", subject=rec["subject"], plane=rec["plane"])
            log(f"shared structure ({w:g} s): {pipeline.adult_tag(rec)}")
        pd.DataFrame(rows, columns=None if rows else ["group", "subject"]).to_csv(f, index=False)


def load(cfg, window=None):
    w = windows(cfg)[0] if window is None else float(window)
    return pd.read_csv(output_file(cfg, w), dtype={"group": str})


def subject_means(cfg, window=None):
    """One row per subject and day (adults: per subject), measures averaged over the analysed groups."""
    df = load(cfg, window)
    return stats.per_subject_mean(df, [c for c in MEASURES if c in df])


def _age_key(g):
    return (g == "Adult", int(g) if g != "Adult" else 0)


def age_summary(cfg, measures=("mean_corr", "std_corr", "l1_over_l2")):
    """Median over subjects of each measure, per age and window (rows: window, group)."""
    rows = []
    for w in windows(cfg):
        if not output_file(cfg, w).exists():
            continue
        m = subject_means(cfg, w)
        if not len(m):
            continue
        for g, d in m.groupby("group"):
            rows.append(dict(window_s=w, group=g, n=len(d), **{q: float(d[q].median()) for q in measures if q in d}))
    t = pd.DataFrame(rows)
    if len(t):
        t["_k"] = t.group.map(_age_key)
        t = t.sort_values(["_k", "window_s"]).drop(columns="_k").reset_index(drop=True)
    return t


# --------------------------------------------------------------------------
# Model: the same analysis on Gaussian samples of the model covariance
# --------------------------------------------------------------------------

def model_file(cfg):
    return pipeline.results_dir(cfg, "shared") / "model_reference.csv"


def _model_cases(cfg):
    """Cases of the model reference: dicts (label, g, q, muE_sqrtN, noise_sD, scale).
    The model stages of Figs. 3 and 6 (label = stage; structured background at the stage's strength,
    model.background), their network-intrinsic dynamics ("<stage>, no background", for every stage; identical to the
    stage when it receives no input), and the heterogeneous-noise control at the early stage (no background)."""
    from . import background
    S = _section(cfg)
    cases = []
    for label in background.STAGES:
        p = background.stage_point(cfg, label)
        cases.append(dict(label=label, g=p["g"], q=p["q"], m=p["muE_sqrtN"], sD=0.0,
                          scale=background.stage_scale(cfg, label)))
    for label in background.STAGES:           # every stage, also one without input (Fig. 6 and the tables read all three)
        p = background.stage_point(cfg, label)
        cases.append(dict(label=f"{label}, no background", g=p["g"], q=p["q"], m=p["muE_sqrtN"], sD=0.0, scale=0.0))
    early, hc = background.stage_point(cfg, "Early"), S["heterogeneity_control"]
    cases.append(dict(label="Early, heterogeneous noise", g=early["g"], q=hc["q"], m=early["muE_sqrtN"],
                      sD=float(hc["noise_sD"]), scale=0.0))
    return cases


def model_reference(cfg, overwrite=False, log=print):
    """Collective-mode measures and PID of the model cases (_model_cases): model_networks networks per
    case; on each, n_sets random sets of n_record neurons (from the largest functional community of a field of
    view, detected on the case's own correlations as in the data, background.analysed_pool), T = model_samples
    Gaussian samples of the exact covariance of each
    set, analysed as the data (set_measures); PID of the exact covariance of the same sets. Network r has the same coupling matrix and input structure in every case of
    the same point. One row per case and network."""
    from . import background
    f = model_file(cfg)
    if f.exists() and not overwrite:
        return pd.read_csv(f)
    S, M, P = _section(cfg), cfg["model"], cfg["model"]["network"]
    N, n, T = int(P["N"]), int(P["n_record"]), int(S["model_samples"])
    sizes = [int(x) for x in cfg["pid"]["source_sizes"]]
    bg = background.settings(cfg)
    rows = []
    for c in _model_cases(cfg):
        for r in range(int(S["model_networks"])):
            # the same network for the cases of one point: seed from the point, not from the case
            pseed = int(round(1e4 * abs(c["g"]))), int(round(1e4 * c["q"])), int(round(1e4 * c["m"]))
            rng = np.random.default_rng([int(S["model_seed"]), *pseed, r])
            W = network.build_coupling(N, M["f"], c["g"], c["q"], c["m"], M["sigma_sqrtN"], rng)
            lam = float(np.linalg.eigvals(W).real.max())
            if lam >= 1:
                log(f"{c['label']}: network {r} unstable ({lam:.3f})")
                continue
            d = network.noise_variances(N, c["sD"], np.random.default_rng([int(S["model_seed"]), *pseed, r, 2]))
            inp = background.inputs(cfg, N, seed=None if bg is None else [int(bg.get("seed", 0)), r])
            C = network.long_time_covariance(network.jacobian(W, P["tau"]), P["noise"], d,
                                             inp.matrix(c["scale"]), background.private_variance(cfg))
            pool = background.analysed_pool(cfg, C, np.random.default_rng([int(S["model_seed"]), *pseed, r, 3]))
            srng = np.random.default_rng([int(S["model_seed"]), *pseed, r, 1])
            sets, pids = [], {x: [] for x in sizes}
            for _ in range(int(S["n_sets"])):
                sel = background.choose(srng, N, n, pool)
                Cs = C[np.ix_(sel, sel)]
                X = np.linalg.cholesky(Cs) @ srng.standard_normal((n, T))
                sets.append(set_measures(X))
                for x in sizes:
                    res = pidmod.pid_from_covariance(Cs, x, int(M["pid"]["n_draws"]), srng)
                    pids[x].append({a: float(np.mean(res[a])) for a in ("Red", "UN", "Syn", "Joint")})
            row = dict(case=c["label"], g=abs(c["g"]), q=c["q"], muE_sqrtN=c["m"], noise_sD=c["sD"],
                       background_scale=c["scale"], network=r, max_re_eig=lam, **summarize(sets))
            for x, v in pids.items():
                row.update({f"{a}_S{x}": float(np.mean([e[a] for e in v])) for a in ("Red", "UN", "Syn", "Joint")})
            rows.append(row)
        log(f"model reference: {c['label']}")
    df = pd.DataFrame(rows)
    df.to_csv(f, index=False)
    return df


# --------------------------------------------------------------------------
# Figures and tables
# --------------------------------------------------------------------------

def _fmt(v, d=2):
    if v is None or not np.isfinite(v):
        return "--"
    return f"{(0.0 if abs(v) < 0.5 * 10 ** -d else v):.{d}f}"     # no "-0.00"


def window_table(cfg, ages=("8", "10", "12", "14", "Adult")):
    """LaTeX table: median over subjects of the measures per age and coarse-graining window."""
    from .tables import latex_table
    t = age_summary(cfg)
    if not len(t):
        return None
    cols = [("mean_corr", r"$\bar{c}$", 2), ("std_corr", r"$\delta c$", 2), ("l1_over_l2", r"$\lambda_1/\lambda_2$", 1)]
    rows = []
    for g in ages:
        d = t[t.group == g]
        for _, r in d.iterrows():
            rows.append([("P" + g if g != "Adult" else g) if r.window_s == d.window_s.iloc[0] else "",
                         f"{r.window_s:g}"] + [_fmt(r[c], k) for c, _, k in cols])
    cap = (r"Measures for different coarse-graining windows: median over subjects (one value per subject and day) of "
           r"the mean $\bar{c}$ and standard deviation $\delta c$ of the pairwise correlations and the dominance "
           r"$\lambda_1/\lambda_2$ of the leading mode, on random sets of 100 neurons of the analysed groups (1200 windows of 1~s, 240 of 5~s).")
    return latex_table(rows, ["Age", "Window (s)"] + [h for _, h, _ in cols], cap, "tab:supp_shared_windows")


def data_medians(cfg, group):
    """{measure: median over subjects} of the data at one age group (collective-mode measures and PID). Empty if
    step 9 has not been run on the data."""
    from . import figure2
    if not output_file(cfg, windows(cfg)[0]).exists():
        return {}
    data = subject_means(cfg)
    data = data[data.group == str(group)]
    out = {k: float(data[k].median()) for k in data.columns if k not in ("group", "subject") and len(data)}
    for x in cfg["pid"]["source_sizes"]:
        if pipeline.pid_file(cfg, x).exists():
            pm = figure2.pid_subject_means(cfg, x)
            out.update({f"{a}_S{x}": float(pm.loc[pm.group == str(group), a].median()) for a in ("Red", "UN", "Syn", "Joint")})
    return out


def stage_ages(cfg):
    """{stage: age group of the data} compared with the model stages (figure6.early_age, late_age and the adults)."""
    return {"Early": str(cfg["figure6"]["early_age"]), "Late": str(cfg["figure6"]["late_age"]), "Adult": "Adult"}


def data_clause(cfg, items, prefix="data (median over subjects): "):
    """Caption text with data values, items = [(stage, key, label, decimals)], grouped by stage:
    'data (median over subjects): $\\bar{c}=0.39$, ... at P8; ... in adults' (labels in math mode without $).
    Empty if no value is available."""
    ages = stage_ages(cfg)
    d = {stage: data_medians(cfg, g) for stage, g in ages.items()}
    parts = []
    for stage in ages:
        vals = [f"${lab}={_fmt(d[stage].get(k, np.nan), n)}$" for st, k, lab, n in items
                if st == stage and np.isfinite(d[stage].get(k, np.nan))]
        if vals:
            parts.append(", ".join(vals) + (" in adults" if stage == "Adult" else f" at P{ages[stage]}"))
    return (prefix + "; ".join(parts)) if parts else ""


TABLE_ITEMS = lambda big: [
    ("mean_corr", r"$\bar{c}$", 2), ("std_corr", r"$\delta c$", 2), ("l1_over_l2", r"$\lambda_1/\lambda_2$", 1),
    ("lambda2", r"$\lambda_2$", 2),
    ("Red_S1", "Red, single sources", 3), ("Syn_S1", "Syn, single sources", 3), ("Joint_S1", "MI, single sources", 3),
    (f"Red_S{big}", f"Red, sources of {big}", 2), (f"Syn_S{big}", f"Syn, sources of {big}", 3),
    (f"Joint_S{big}", f"MI, sources of {big}", 2)]


def background_table(cfg):
    """LaTeX table: data at the early age, the late age and in adults against the model stages without and
    with the structured background (model_reference)."""
    from .tables import latex_table
    if not model_file(cfg).exists() or not output_file(cfg, windows(cfg)[0]).exists():
        return None
    ref = model_reference(cfg)
    big = max(int(x) for x in cfg["pid"]["source_sizes"])
    ages = stage_ages(cfg)
    cols, header = [], [""]
    for stage, g in ages.items():
        cols.append(("data", g))
        header.append(f"P{g}" if g != "Adult" else "Adult")
        cols += [("model", f"{stage}, no background"), ("model", stage)]
        header += ["Intrinsic", "+ backgr."]
    data = {g: data_medians(cfg, g) for g in ages.values()}
    rows = []
    for key, name, k in TABLE_ITEMS(big):
        row = [name]
        for kind, c in cols:
            v = data[c].get(key, np.nan) if kind == "data" else \
                (ref.loc[ref.case == c, key].mean() if key in ref else np.nan)
            row.append(_fmt(v, k))
        rows.append(row)
    S = _section(cfg)
    cap = (r"Data (median over subjects) and model stages of Figs.~3 and~6: the network-intrinsic dynamics (Intrinsic: private noise only) and "
           r"with the structured background at the strength of each stage (Sec.~\ref{sec:supp_background}). "
           rf"{int(S['model_networks'])} networks per stage, analysed as the data ({int(S['model_samples'])} samples of the "
           rf"covariance of random sets of 100 neurons; PID of the exact covariance).")
    return latex_table(rows, header, cap, "tab:supp_background_stages")


def _range_text(values, unit=""):
    """'a' or 'a--b' (integers), with an optional unit."""
    lo, hi = int(min(values)), int(max(values))
    return (f"{lo}" if lo == hi else f"{lo}--{hi}") + unit


def _communities_text(counts, sizes):
    """Accepted communities per recording or field of view, and their sizes."""
    if not counts or max(counts) == 0:
        return "none"
    return _range_text(counts) + ", of " + _range_text(sizes, " neurons")


def data_communities(cfg, age):
    """Analysed communities of the developmental recordings at one age: (counts per recording, sizes, cells per
    recording). A recording analysed as a whole population, or excluded, counts as having no communities."""
    counts, sizes, cells = [], [], []
    for s, ages in pipeline.dev_subjects(cfg).items():
        if int(age) not in [int(a) for a in ages]:
            continue
        r = pipeline.load_communities(cfg, s, int(age))
        dec, groups = pipeline.decision(cfg, r)
        groups = list(groups) if dec == "communities" else []
        counts.append(len(groups))
        sizes += [len(r["communities"][k]) for k in groups]
        cells.append(int(r["n_cells"]))
    return counts, sizes, cells


def network_alone_table(cfg):
    """LaTeX table: the early features of the data that the network-intrinsic dynamics miss, against the model
    with the structured background (Supplementary, "Features the network-intrinsic dynamics do not reproduce").
    Data: medians over subjects at the early age (unique information also at the late age); model: model_reference
    (stages with and without background) and the communities of background.communities."""
    from . import background
    from .tables import latex_table
    if not model_file(cfg).exists() or not output_file(cfg, windows(cfg)[0]).exists():
        return None
    ref = model_reference(cfg)
    big = max(int(x) for x in cfg["pid"]["source_sizes"])
    early, late = str(cfg["figure6"]["early_age"]), str(cfg["figure6"]["late_age"])
    data = {g: data_medians(cfg, g) for g in (early, late)}

    def model(case, key):
        return ref.loc[ref.case == case, key].mean() if key in ref else np.nan

    d_counts, d_sizes, d_cells = data_communities(cfg, early)
    comm = {"none": "--", "background": "--"}
    f = background.results_dir(cfg) / "communities.csv"
    if f.exists():
        c = pd.read_csv(f)
        for cond, dc in c.groupby("condition"):
            per_net = [int((d["size"] > 0).sum()) for _, d in dc.groupby("network")]
            comm[cond] = _communities_text(per_net, dc.loc[dc["size"] > 0, "size"].tolist())
    rows = [["(i) Functional communities", _communities_text(d_counts, d_sizes) if d_counts else "--",
             comm["none"], comm["background"]]]
    items = [("(ii) Width of the correlations $\\delta c$", "std_corr", early, "Early", 2),
             ("(iii) $\\lambda_1/\\lambda_2$", "l1_over_l2", early, "Early", 1),
             ("(iv) Synergy", f"Syn_S{big}", early, "Early", 3),
             ("Unique information, early", f"UN_S{big}", early, "Early", 3),
             (f"Unique information, late (P{late})", f"UN_S{big}", late, "Late", 3),
             ("Redundancy, early", f"Red_S{big}", early, "Early", 2),
             ("Mutual information, early", f"Joint_S{big}", early, "Early", 2)]
    for name, key, g, stage, k in items:
        rows.append([name, _fmt(data[g].get(key, np.nan), k), _fmt(model(f"{stage}, no background", key), k),
                     _fmt(model(stage, key), k)])
    fov = int(background._section(cfg)["fov"])
    cells = f"median recording: {int(np.median(d_cells))} neurons" if d_cells else "developmental recordings"
    cap = (rf"\textbf{{Early features of the data and the model.}} Data at P{early} (median over subjects; unique "
           rf"information also at P{late}), the network-intrinsic dynamics (private noise only), and the network with the "
           r"structured background of Sec.~\ref{sec:supp_background} at the corresponding model stage "
           rf"(Table~\ref{{tab:supp_background_stages}}). Information atoms for sources of {big} neurons. Communities: "
           rf"accepted communities per recording and their sizes, in the data ({cells}) and in model fields of view of "
           rf"{fov} neurons (Table~\ref{{tab:supp_background_communities}}).")
    return latex_table(rows, ["", "Data", "Network-intrinsic dynamics", "With background"], cap, "tab:supp_network_alone")


def heterogeneity_table(cfg):
    """LaTeX table: data at the early age against the early model stage with equal and with heterogeneous noise."""
    from .tables import latex_table
    if not model_file(cfg).exists() or not output_file(cfg, windows(cfg)[0]).exists():
        return None
    ref = model_reference(cfg)
    early = str(cfg["figure6"]["early_age"])
    data = data_medians(cfg, early)
    big = max(int(x) for x in cfg["pid"]["source_sizes"])
    items = [("mean_corr", r"$\bar{c}$", 2), ("std_corr", r"$\delta c$", 2), ("l1_over_l2", r"$\lambda_1/\lambda_2$", 1),
             ("lambda2", r"$\lambda_2$", 2),
             (f"Red_S{big}", f"Red, sources of {big}", 2), (f"Joint_S{big}", f"MI, sources of {big}", 2),
             (f"Syn_S{big}", f"Syn, sources of {big}", 3)]
    cases = [("Early, no background", "Network-intrinsic, equal noise"),
             ("Early, heterogeneous noise", "Network-intrinsic, heterogeneous noise")]
    rows = []
    for key, name, k in items:
        rows.append([name, _fmt(data.get(key, np.nan), k)] + [_fmt(ref.loc[ref.case == c, key].mean() if key in ref else np.nan, k)
                                            for c, _ in cases])
    from . import background
    hc = _section(cfg)["heterogeneity_control"]
    cap = (rf"Early stage: data at P{early} (median over subjects) and the network-intrinsic dynamics of the early network "
           rf"(no structured input), with equal private noise and with heterogeneous private noise (lognormal, log-standard deviation {hc['noise_sD']:g}, "
           + (r"at the connection probability of the early stage, " if hc["q"] == background.stage_point(cfg, "Early")["q"] else
              r"connection probability changed so that $\bar{c}$ is similar, ") + rf"$q={hc['q']}$), {int(_section(cfg)['model_networks'])} networks "
           r"each, analysed as the data (1200 samples of the covariance of random sets of 100 neurons; PID of the exact "
           r"covariance). Heterogeneous noise reproduces the width of the correlation distribution and redundancy and "
           r"mutual information of large groups, but not the subleading collective modes ($\lambda_2$ stays at the level "
           r"of the bulk, $\lambda_1/\lambda_2$ remains large), nor large-group synergy.")
    return latex_table(rows, ["", f"Data P{early}"] + [n for _, n in cases], cap, "tab:supp_heterogeneity")
