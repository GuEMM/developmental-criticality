"""Model measures along the developmental trajectory of Fig. 4 (Supplementary).

Points: n points on the trajectory of Fig. 4 (phase_figures._developmental_path), equally spaced in
age within Early-Late and within Late-Adult, so that the three stages are among them.
At each point: n_networks independent networks (N neurons). For each network, the exact long-time
covariance (network.long_time_covariance, with the private-noise variances of model.network.noise_sD and the
structured background of model.background at the strength of the point's age, background.scale_at_age; each
network has its own input structure, the same at every point), and on n_subsets random sets of n_record
neurons (from the largest functional community of a field of view, background.analysed_pool) the
measures of the data (measures.community_measures): the synchrony measure chi^2 (synchrony_chi2 of the covariance), IPR of
the leading eigenvector of the correlation matrix, mean and std of the pairwise correlations
(pooled over the sets). One value per network: the networks play the role of the subjects.
Each network is computed twice (column `condition`): "background" (private noise and structured background, as
above) and "alone" (the network-intrinsic dynamics: homogeneous private noise and no external input), on the same sets of
neurons; supplementary_trajectory.show_network_alone draws the second next to the first.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from . import background, network, phase_figures, spectral

MEASURES = ("chi2", "ipr_max", "mean_corr", "std_corr")


def points(cfg):
    """DataFrame of the trajectory points: label, age, g, q, muE_sqrtN. The stages are among the points, and the
    points are (close to) evenly spaced along the trajectory as drawn in the (g, q) plane of Fig. 4b (arc length
    with g over its axis range, 1-10, and q over 0-1): each stretch between consecutive stages gets a number of
    intervals proportional to its length (at least one), equal in length within the stretch."""
    S = cfg["supplementary_trajectory"]
    n = int(S["n_points"])
    ages = phase_figures.stage_ages(cfg)
    order = sorted(ages, key=ages.get)
    path, _ = phase_figures._developmental_path(cfg, 4000)
    t_path = np.linspace(ages[order[0]], ages[order[-1]], len(path))
    step = np.hypot(np.diff(path[:, 0]) / 9.0, np.diff(path[:, 1]))
    arc = np.concatenate([[0.0], np.cumsum(step)])
    s_st = np.interp([ages[k] for k in order], t_path, arc)
    spans = np.diff(s_st)
    m = n - 1 - len(spans)                              # intervals left after one per stretch
    per = 1 + np.floor(m * spans / spans.sum()).astype(int)
    rem = (n - 1) - per.sum()
    frac = m * spans / spans.sum() - np.floor(m * spans / spans.sum())
    per[np.argsort(-frac)[:rem]] += 1                   # largest remainders
    s_pts = [s_st[0]]
    for (a, b), k in zip(zip(s_st[:-1], s_st[1:]), per):
        s_pts += list(np.linspace(a, b, k + 1)[1:])
    t = np.interp(s_pts, arc, t_path)
    t[[0, -1]] = ages[order[0]], ages[order[-1]]
    rows = []
    for i, ti in enumerate(t):
        g, q, mu = (np.interp(ti, t_path, path[:, j]) for j in range(3))
        name = next((k for k in order if abs(ages[k] - ti) < 1e-6), None)
        if name is not None:
            ti = ages[name]
        rows.append(dict(point=i + 1, label=name or str(i + 1), age=ti, g=g, q=q, muE_sqrtN=mu))
    return pd.DataFrame(rows)


def _largest_real_eig(W):
    """Largest real part of the eigenvalues of W (stability: < 1)."""
    from scipy.sparse.linalg import eigs
    try:
        return float(eigs(W, k=4, which="LR", return_eigenvectors=False, tol=1e-6).real.max())
    except Exception:                                   # no convergence: full computation
        return float(np.linalg.eigvals(W).real.max())


def network_measures(C, n_record, n_subsets, rng, pool=None):
    """Measures of the data (Fig. 2) from the covariance C of all neurons, on random sets of
    n_record neurons (from `pool` if given)."""
    chi2, ipr, pairs = [], [], []
    for _ in range(n_subsets):
        sel = background.choose(rng, C.shape[0], n_record, pool)
        c = C[np.ix_(sel, sel)]
        corr = background.correlation(c)
        w, v = spectral.sorted_eig(corr)
        chi2.append(spectral.synchrony_chi2(c))
        ipr.append(spectral.inverse_participation_ratio(v)[0])
        pairs.append(spectral.offdiag(corr))
    pairs = np.concatenate(pairs)
    return dict(chi2=float(np.mean(chi2)), ipr_max=float(np.mean(ipr)),
                mean_corr=float(np.mean(pairs)), std_corr=float(np.std(pairs)))


def _noise(cfg, p, r):
    """Private-noise variances of network r at point p (own random stream: the same in run() and
    run_pid(), and independent of the network and of the random sets)."""
    P = cfg["model"]["network"]
    return network.noise_variances(int(P["N"]), P.get("noise_sD", 0),
                                   np.random.default_rng([int(cfg["supplementary_trajectory"]["seed"]), int(p.point), r, 2]))


CONDITIONS = ("background", "alone")


def covariance(cfg, p, r, W, condition="background"):
    """Exact long-time covariance of network r at point p and the pool of neurons the recorded sets are drawn
    from (background.analysed_pool: the largest functional community of a field of view, detected on the
    condition's own correlations; None: all). condition "background": private noise (model.network.noise_sD) and structured background at
    the strength of the point's age; "alone": the network-intrinsic dynamics, homogeneous private noise and no external input."""
    P = cfg["model"]["network"]
    N = int(P["N"])
    scale = background.scale_at_age(cfg, p.age)
    S = background.settings(cfg)
    inp = background.inputs(cfg, N, seed=None if S is None else [int(S.get("seed", 0)), r])
    A = network.jacobian(W, P["tau"])
    if condition == "alone":
        C = network.long_time_covariance(A, P["noise"], None, None, background.private_variance(cfg))
    else:
        C = network.long_time_covariance(A, P["noise"], _noise(cfg, p, r), inp.matrix(scale),
                                         background.private_variance(cfg))
    # field of view drawn with its own stream: the same for both conditions, independent of the random sets
    frng = np.random.default_rng([int(cfg["supplementary_trajectory"]["seed"]), int(p.point), r, 3])
    return C, background.analysed_pool(cfg, C, frng)


def _conditions(cfg):
    return CONDITIONS if cfg["supplementary_trajectory"].get("show_network_alone", True) else CONDITIONS[:1]


def _cached(out, overwrite, pts):
    """Rows already computed (empty if overwrite, missing, or from an older version without `condition` or
    `age`); rows of a point whose age or parameters differ from the current points (pts) are dropped and
    recomputed."""
    if overwrite or not out.exists():
        return pd.DataFrame()
    done = pd.read_csv(out)
    if "condition" not in done or "age" not in done:
        return pd.DataFrame()
    # a row is kept only if its point has the same age and the same parameters (g, q, muE_sqrtN) as now
    cur = pts.set_index(pts.point.astype(int))
    keys = ["age"] + [k for k in ("g", "q", "muE_sqrtN") if k in done and k in cur]
    keep = np.array([pt in cur.index and all(np.isclose(float(row[k]), float(cur.at[pt, k])) for k in keys)
                     for pt, (_, row) in zip(done.point.astype(int), done.iterrows())], bool)
    return done[keep].reset_index(drop=True)


def output_file(cfg):
    return Path(cfg["paths"]["results"]) / "model_trajectory" / "measures.csv"


def run(cfg, overwrite=False, log=print):
    """Measures of every network at every point; saved after each point (reruns continue)."""
    S, M = cfg["supplementary_trajectory"], cfg["model"]
    P = M["network"]
    N, f, s = int(P["N"]), M["f"], M["sigma_sqrtN"]
    out = output_file(cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    pts = points(cfg)
    pts.to_csv(out.with_name("points.csv"), index=False)
    done = _cached(out, overwrite, pts)
    rows = done.to_dict("records")
    conds = _conditions(cfg)
    seeds = np.random.SeedSequence(S["seed"]).spawn(len(pts))
    for (_, p), seed in zip(pts.iterrows(), seeds):
        sel = done[done.point == p.point] if len(done) else done
        have = set(zip(sel.network, sel.condition)) if len(sel) else set()
        rngs = [np.random.default_rng(x) for x in seed.spawn(int(S["n_networks"]))]
        new = 0
        for r, rng in enumerate(rngs):
            todo = [c for c in conds if (r, c) not in have]
            if not todo:
                continue
            W = network.build_coupling(N, f, p.g, p.q, p.muE_sqrtN, s, rng)
            lam = _largest_real_eig(W)
            state = rng.bit_generator.state                    # the same random stream in both conditions
            for cond in todo:
                rng.bit_generator.state = state
                row = dict(point=int(p.point), label=p.label, age=p.age, g=p.g, q=p.q, muE_sqrtN=p.muE_sqrtN,
                           network=r, condition=cond, max_re_eig=lam, stable=lam < 1)
                if lam < 1:
                    C, pool = covariance(cfg, p, r, W, cond)
                    row.update(network_measures(C, int(P["n_record"]), int(S["n_subsets"]), rng, pool),
                               background_scale=background.scale_at_age(cfg, p.age) if cond == "background" else 0.0)
                rows.append(row)
            new += 1
        pd.DataFrame(rows).to_csv(out, index=False)
        d = pd.DataFrame(rows)
        d = d[(d.point == p.point) & (d.condition == conds[0])]
        log(f"point {p.point} ({p.label}): g = {p.g:.2f}, q = {p.q:.3f}, muE*sqrt(N) = {p.muE_sqrtN:.2f} | "
            f"{new} new networks, {int((~d.stable.astype(bool)).sum())} unstable of {len(d)}")
    return pd.DataFrame(rows)


def load(cfg):
    return pd.read_csv(output_file(cfg))


# --------------------------------------------------------------------------
# PID along the trajectory
# --------------------------------------------------------------------------

PID_ATOMS = ("Red", "UN", "Syn", "Joint")


def pid_file(cfg):
    return output_file(cfg).with_name("pid.csv")


def run_pid(cfg, overwrite=False, log=print):
    """PID of every network at every point (the same networks as run(): same seeds), for each
    source size of pid.source_sizes. For each network: n_subsets random sets of n_record neurons
    of its exact long-time covariance, and in each set n_draws random pairs of source groups
    (pid.pid_from_covariance, as Fig. 6). One value per network
    and source size: the mean over sets and draws. Saved after each point (reruns continue)."""
    from . import pid
    S, M = cfg["supplementary_trajectory"], cfg["model"]
    SP = S["pid"]
    P = M["network"]
    N, f, s = int(P["N"]), M["f"], M["sigma_sqrtN"]
    sizes = [int(x) for x in cfg["pid"]["source_sizes"]]
    out = pid_file(cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    pts = points(cfg)
    done = _cached(out, overwrite, pts)
    rows = done.to_dict("records")
    conds = _conditions(cfg)
    seeds = np.random.SeedSequence(S["seed"]).spawn(len(pts))
    for (_, p), seed in zip(pts.iterrows(), seeds):
        sel_done = done[done.point == p.point] if len(done) else done
        have = set(zip(sel_done.network, sel_done.S, sel_done.condition)) if len(sel_done) else set()
        new = 0
        for r, sq in enumerate(seed.spawn(int(S["n_networks"]))):
            todo = [(c, x) for c in conds for x in sizes if (r, x, c) not in have]
            if not todo:
                continue
            W = network.build_coupling(N, f, p.g, p.q, p.muE_sqrtN, s, np.random.default_rng(sq))  # as in run()
            if _largest_real_eig(W) >= 1:
                continue
            for cond in conds:
                if not any(c == cond for c, _ in todo):
                    continue
                C, pool = covariance(cfg, p, r, W, cond)
                rng = np.random.default_rng([int(S["seed"]), int(p.point), r, 1])   # same random stream in both conditions
                sets = [background.choose(rng, N, int(P["n_record"]), pool) for _ in range(int(SP["n_subsets"]))]
                for c, x in todo:
                    if c != cond:
                        continue
                    acc = {a: [] for a in PID_ATOMS}
                    for sel in sets:
                        res = pid.pid_from_covariance(C[np.ix_(sel, sel)], x, int(SP["n_draws"]), rng)
                        for a in PID_ATOMS:
                            acc[a].append(np.mean(res[a]))
                    rows.append(dict(point=int(p.point), label=p.label, age=p.age, network=r, S=x, condition=cond,
                                     **{a: float(np.mean(v)) for a, v in acc.items()}))
            new += 1
        pd.DataFrame(rows).to_csv(out, index=False)
        log(f"point {p.point} ({p.label}): PID of {new} networks")
    return pd.DataFrame(rows)


def _overlay_alone(cfg, fig, measures, alone, groups):
    """Network-intrinsic dynamics next to the box plots: median (marker, dashed line) and interquartile range over networks,
    shifted to the right of each box."""
    dx = cfg["supplementary_trajectory"].get("network_alone_offset", 0.3)
    axes = [ax for ax in fig.axes if ax.get_ylabel()][:len(measures)]
    for ax, m in zip(axes, measures):
        if m not in alone:
            continue
        g = alone.groupby("group")[m]
        med = g.median().reindex(groups)
        q1, q3 = g.quantile(0.25).reindex(groups), g.quantile(0.75).reindex(groups)
        x = np.arange(1, len(groups) + 1) + dx
        ax.errorbar(x, med, yerr=[med - q1, q3 - med], fmt="none", ecolor="0.45", elinewidth=0.6, capsize=1.5,
                    zorder=6)
        ax.plot(x, med, "--", color="0.45", lw=0.8, zorder=6)
        ax.scatter(x, med, s=14, facecolor="white", edgecolor="0.25", linewidth=0.9, zorder=7)
        lo, hi = ax.get_ylim()
        v = np.concatenate([q1.values, q3.values])
        v = v[np.isfinite(v)]
        if v.size and ax.get_yscale() == "linear":
            ax.set_ylim(min(lo, v.min() - 0.05 * (hi - lo)), max(hi, v.max() + 0.05 * (hi - lo)))
        elif v.size:
            ax.set_ylim(min(lo, 0.8 * v[v > 0].min()) if (v > 0).any() else lo, max(hi, 1.25 * v.max()))
        ax.set_xlim(ax.get_xlim()[0], max(ax.get_xlim()[1], len(groups) + dx + 0.4))
    if axes:
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch
        from .figures import FS
        h = [Patch(facecolor="none", edgecolor="k", label="with background"),
             Line2D([], [], color="0.45", ls="--", lw=0.8, marker="o", ms=4, mfc="white", mec="0.25",
                    label="network-intrinsic dynamics")]
        axes[0].legend(handles=h, loc=cfg["supplementary_trajectory"].get("legend_loc", "upper right"),
                       fontsize=FS - 4, frameon=False, handlelength=1.4, labelspacing=0.2, borderaxespad=0.1)


def _split(cfg, d):
    """(rows with background, rows of the network-intrinsic dynamics or None)."""
    if "condition" not in d:
        return d, None
    alone = d[d.condition == "alone"] if cfg["supplementary_trajectory"].get("show_network_alone", True) else None
    return d[d.condition == "background"], (alone if alone is not None and len(alone) else None)


def pid_figures(cfg, df=None):
    """{name: figure}: box plots of Red, Un, Syn and MI across the trajectory points, one figure per
    source size, drawn as the supplementary PID figure of the data."""
    import copy
    from . import figure2
    df = pd.read_csv(pid_file(cfg)) if df is None else df
    d = df.copy()
    d["group"] = d.point.astype(str)
    pts = d.drop_duplicates("point").sort_values("point")
    c = copy.deepcopy(cfg)
    sec = c["supplementary_trajectory"]
    sec.update(groups=[str(k) for k in pts.point], tick_labels=list(pts.label), brackets=False, tests=[],
               xlabel="Point of the trajectory")
    out = {}
    d, alone = _split(cfg, d)
    for x in sorted(d.S.unique()):
        spec = {"name": f"pid_S{x}", "measures": list(PID_ATOMS), "size_cm": sec["pid"]["size_cm"]}
        f = figure2.figure(c, spec, d[d.S == x], section="supplementary_trajectory")
        if f is not None:
            if alone is not None:
                _overlay_alone(cfg, f, list(PID_ATOMS), alone[alone.S == x], [str(k) for k in pts.point])
            out[f"supp_trajectory_pid_S{int(x)}"] = f
    from .figures import label_panels
    return label_panels(out)


def figures(cfg, df=None):
    """{name: figure}: box plots across the trajectory points (one value per network), drawn as
    Fig. 2, and the points on the (g, q) plane of Fig. 4b."""
    import copy
    from . import figure2, plotting
    df = load(cfg) if df is None else df
    d = df[df.stable.astype(bool)].copy()
    d["group"] = d.point.astype(str)
    pts = d.drop_duplicates("point").sort_values("point")
    c = copy.deepcopy(cfg)
    sec = c["supplementary_trajectory"]
    sec.update(groups=[str(k) for k in pts.point], tick_labels=list(pts.label), brackets=False, tests=[],
               xlabel="Point of the trajectory")
    out = {}
    d, alone = _split(cfg, d)
    for spec in sec["figures"]:
        f = figure2.figure(c, spec, d, section="supplementary_trajectory")
        if f is not None:
            if alone is not None:
                _overlay_alone(cfg, f, list(spec["measures"]), alone, [str(k) for k in pts.point])
            out[f"supp_trajectory_{spec['name']}"] = f
    # where the points are
    fig, ax = plotting.subplots(figsize=(10 * phase_figures.CM, 10 * phase_figures.CM))
    phase_figures.panel_qg(ax, cfg, alternative=False, label=False)
    for _, p in pts.iterrows():
        if p.label in phase_figures.STAGE_EDGES:
            continue
        ax.scatter(p.g, p.q, s=40, color="white", edgecolor="k", lw=1.5, zorder=8)
        ax.annotate(p.label, (p.g, p.q), xytext=(-5, -5), textcoords="offset points", fontsize=12,
                    ha="right", va="top", zorder=9)
    out["supp_trajectory_points"] = fig
    from .figures import label_panels
    return label_panels(out)
