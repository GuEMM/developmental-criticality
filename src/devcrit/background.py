"""Structured background input of the model (Supplementary, "A structured background in early development").

Besides its private noise, every neuron receives a shared input from a few external sources (in the newborn cortex,
spontaneous peripheral and thalamic activity, organized somatotopically). The noise matrix of the linear network is

    Q = private * diag(d) + s * B B^T,          Sigma = noise^2 A^-1 Q A^-T

with B = [U_G sqrt(s_G / G), U_1 sqrt(s_1 w)], where
  - U_G are G input groups. Each neuron belongs to one, and the columns are the group indicators minus their mean over
    neurons, with unit variance (group_centred: false keeps the mean). The neurons of a group share an input that the
    others lack, which makes the functional communities of the model.
  - U_1 are K input patterns, each a vector of Gaussian weights over neurons with zero mean, of total strength s_1
    (model.background.patterns: [[K, s_1, a, f]]). The relative strengths w of the sources follow
    model.background.pattern_profile, by default a power law k^-a of their rank k. f is the fraction of neurons that
    each source reaches. With equal_input every neuron receives the same total input from the patterns, distributed
    differently across sources.
  - s is the strength of the whole input at one developmental stage (model.background.scale, interpolated linearly in
    age along the trajectory). The structure of the input is the same at every stage, only its strength changes.
The input does not change the coupling matrix, so stability, the spectrum of W and the phase diagram are those of the
network without input. model.background.enabled: false gives the model without input (Q = diag(d)).
"""

import numpy as np

STAGES = ("Early", "Late", "Adult")


def settings(cfg):
    """model.background if enabled, otherwise None."""
    B = cfg["model"].get("background") or {}
    return B if B.get("enabled", False) else None


def private_variance(cfg):
    """Variance of the private noise relative to noise^2 (1 without the background)."""
    B = settings(cfg)
    return 1.0 if B is None else float(B.get("private", 1.0))


PATTERN_PROFILES = ("lognormal", "power", "exponential", "two_level")


def pattern_strengths(profile, K, a, rng=None):
    """Strengths of K input sources, strongest first (relative; normalized by the caller):
    lognormal: random, log-normal with log-SD a (drawn with rng); power: k^-a; exponential: exp(-(k - 1) / a);
    two_level: the K // 10 strongest sources a times stronger than the others. a = 0: all equal."""
    k = np.arange(1, K + 1, dtype=float)
    if profile == "lognormal":                  # drawn even for a = 0 (all equal), as before: same random stream
        return np.sort(rng.lognormal(0.0, a, K))[::-1]
    if not a:
        return np.ones(K)
    if profile == "power":
        return k ** -a
    if profile == "exponential":
        return np.exp(-(k - 1) / a)
    if profile == "two_level":
        w = np.ones(K)
        w[:max(1, K // 10)] = a
        return w
    raise ValueError(f"unknown pattern_profile {profile!r} (one of {', '.join(PATTERN_PROFILES)})")


def input_matrix(S, N, rng):
    """(B, group): input weights (N x n_sources, at strength 1) for the settings S of model.background, and the input
    group of every neuron."""
    G = int(S.get("groups", 0))
    cols = []
    group = rng.integers(0, G, N) if G > 1 else np.zeros(N, int)
    if G > 1:
        UG = np.stack([(group == k).astype(float) for k in range(G)], 1)
        if S.get("group_centred", True):           # indicator minus mean: no input common to all groups
            UG -= UG.mean(0)
            UG /= UG.std(0)
        cols.append(UG * np.sqrt(float(S.get("group_strength", 0.0)) / G))
    for spec in S.get("patterns", []):
        K, s = int(spec[0]), float(spec[1])
        a = float(spec[2]) if len(spec) > 2 else 0.0          # profile parameter (0: all sources equal)
        U = rng.standard_normal((N, K))
        frac = float(spec[3]) if len(spec) > 3 else 1.0       # fraction of neurons each source reaches
        if frac < 1:
            U *= (rng.random((N, K)) < frac) / np.sqrt(frac)
        U -= U.mean(0)
        w = pattern_strengths(S.get("pattern_profile", "power"), K, a, rng)
        Uw = U * np.sqrt(s * w / w.sum())
        if S.get("equal_input", False):            # every neuron receives the same total input from these sources
            Uw *= np.sqrt(s / np.maximum((Uw ** 2).sum(1, keepdims=True), 1e-12))
        cols.append(Uw)
    return (np.hstack(cols) if cols else np.zeros((N, 0))), group


class Inputs:
    """External input of one network: weights of the developmental input (B, unscaled) and input group of
    every neuron."""

    def __init__(self, B, group):
        self.B, self.group = B, group

    def matrix(self, scale):
        """Input weights (N x sources) of the developmental input at strength `scale`; None if there is no input."""
        if self.B is not None and scale and self.B.shape[1]:
            return self.B * np.sqrt(scale)
        return None


def inputs(cfg, N, seed=None):
    """Inputs of a network of N neurons. The same for a given seed (default model.background.seed; the Supplementary
    analyses pass [seed, network])."""
    S = settings(cfg)
    if S is None:
        return Inputs(None, None)
    B, group = input_matrix(S, N, np.random.default_rng(S.get("seed", 0) if seed is None else seed))
    return Inputs(B, group)


def stage_point(cfg, stage):
    """Parameters (g, q, muE_sqrtN) of a stage (Early, Late, Adult), one of model.points."""
    return cfg["model"]["points"][cfg["figure4"]["stages"][stage]]


def stage_scale(cfg, stage):
    """Strength of the input at a stage (Early, Late, Adult); 0 without the background."""
    S = settings(cfg)
    if S is None or stage is None:
        return 0.0
    return float(S.get("scale", {}).get(stage, 0.0))


def scale_at_age(cfg, age):
    """Strength along the developmental trajectory: the stage values, linear in age between stages
    (constant beyond the first and last stage)."""
    S = settings(cfg)
    if S is None:
        return 0.0
    from . import phase_figures
    ages = phase_figures.stage_ages(cfg)
    order = sorted(ages, key=ages.get)
    return float(np.interp(age, [ages[k] for k in order], [stage_scale(cfg, k) for k in order]))


def stage_of_case(cfg, case):
    """Stage name of a model.points key (figure4.stages), or None."""
    if case is None:
        return None
    for name, k in cfg["figure4"]["stages"].items():
        if int(k) == int(case):
            return name
    return None


def correlation(C):
    """Correlation matrix of a covariance matrix."""
    d = np.sqrt(np.diag(C))
    return C / np.outer(d, d)


def detect_model_communities(cfg, corr, seed=None):
    """Communities of a model field of view, detected and accepted as in the data (consensus clustering of the
    correlation matrix with negative correlations set to 0; stability, relative cohesion and minimum size of the
    data). Returns one label per neuron: 0, 1, ... by decreasing community size, -1 for neurons in no community.
    Results are cached on disk (paths.results/model_communities), keyed by the correlation matrix and the
    detection settings, so reruns do not detect again."""
    import hashlib
    import json
    import random
    from pathlib import Path
    from . import communities as com
    Cc = cfg["communities"]
    cc = Cc["consensus_clustering"]
    seed = int(Cc.get("seed", 0) if seed is None else seed)
    key = hashlib.sha1(np.round(np.asarray(corr, float), 8).astype(np.float32).tobytes() + json.dumps(
        [Cc["n_runs"], Cc["resolution"], cc, Cc["min_consistent"],
         int(cfg["analysis"]["min_community_size"]), seed], sort_keys=True, default=str).encode()).hexdigest()
    cache = Path(cfg["paths"]["results"]) / "model_communities" / f"{key}.npy"
    if cache.exists():
        return np.load(cache)
    random.seed(seed)
    comm, info = com.consensus_clustering(np.clip(corr, 0, None), Cc["n_runs"], Cc["resolution"], cc["threshold"],
                                          Cc["min_consistent"])
    coh = com.cohesion(corr, comm)
    ok = [k for k in com.accepted(info, coh, cc["min_stability"], cc["min_relative_cohesion"])
          if len(comm[k]) >= int(cfg["analysis"]["min_community_size"])]
    label = np.full(len(corr), -1)
    for i, k in enumerate(sorted(ok, key=lambda k: -len(comm[k]))):
        label[np.asarray(comm[k])] = i
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, label)
    return label


def largest_community(label, n):
    """Label of the largest community with at least n neurons, or None."""
    sizes = {c: int((label == c).sum()) for c in np.unique(label) if c >= 0}
    big = [c for c, k in sizes.items() if k >= n]
    return max(big, key=lambda c: sizes[c]) if big else None


def choose(rng, N, n, pool=None):
    """n distinct neurons, from `pool` (indices) or from all N."""
    return np.sort(rng.choice(N if pool is None else pool, n, replace=False))


def analysed_pool(cfg, C, rng, within=None, info=False):
    """Neurons from which the recorded sets of a model network are drawn, chosen as in the data: the largest functional
    community, with at least n_record and analysis.min_community_size neurons, of a field of view of
    model.network.fov neurons drawn at random from the whole network, detected on its exact long-time correlations
    (detect_model_communities). None (every neuron) if no community is that large.
    within: neurons the field of view is restricted to (default: all). If they hold no large community, all of them
    are analysed as one group.
    C: exact long-time covariance of all neurons; rng: draws the field of view. With info, also returns
    dict(fov, label): the neurons of the field of view and their community."""
    P = cfg["model"]["network"]
    size = C.shape[0] if within is None else len(within)
    fov = choose(rng, C.shape[0], min(int(P["fov"]), size), within)
    label = detect_model_communities(cfg, correlation(C[np.ix_(fov, fov)]))
    comm = largest_community(label, max(int(P["n_record"]), int(cfg["analysis"]["min_community_size"])))
    pool = within if comm is None else fov[label == comm]
    return (pool, dict(fov=fov, label=label)) if info else pool


# --------------------------------------------------------------------------
# Supplementary analyses (scripts/10_structured_background.py)
# --------------------------------------------------------------------------

SCENARIOS = ("developmental", "fixed", "none")      # strength: stage schedule / early value throughout / 0


def _section(cfg):
    d = dict(n_networks=5, n_sets=10, n_draws=40, samples=1200, fov=400, input_only_scales=[0, 1, 10, 100, 1000],
             community_networks=3, seed=0)
    d.update(cfg.get("supplementary_background") or {})
    return d


def results_dir(cfg):
    from pathlib import Path
    d = Path(cfg["paths"]["results"]) / "background"
    d.mkdir(parents=True, exist_ok=True)
    return d


def read_current(f, columns, log=print):
    """The saved table f, or None if it is missing or was written by an older version (lacks `columns`)."""
    import pandas as pd
    if not f.exists():
        return None
    df = pd.read_csv(f)
    missing = [c for c in columns if c not in df.columns]
    if missing:
        log(f"{f.name} was written by an older version of the code (no {', '.join(missing)}), so it is not used")
        return None
    return df


SCENARIO_COLUMNS = ["scenario", "point", "network", "n_analysed"]


def saved_scenarios(cfg, log=print):
    return read_current(results_dir(cfg) / "scenarios.csv", SCENARIO_COLUMNS, log)


def _network(cfg, g, q, m, rng):
    from . import network, trajectory
    M, P = cfg["model"], cfg["model"]["network"]
    W = network.build_coupling(int(P["N"]), M["f"], g, q, m, M["sigma_sqrtN"], rng)
    if trajectory._largest_real_eig(W) >= 1:
        return None
    return np.linalg.solve(network.jacobian(W, P["tau"]), np.eye(W.shape[0]))     # X = A^-1


def _cov(cfg, X, Bs):
    """noise^2 X Q X^T with the private noise and the input weights Bs (Inputs.matrix; None: no input)."""
    noise = cfg["model"]["network"]["noise"]
    C = private_variance(cfg) * (X @ X.T)
    if Bs is not None:
        XB = X @ Bs
        C = C + XB @ XB.T
    return noise ** 2 * C


def _set_stats(cfg, C, pool, rng, n_sets, samples, n_draws, sizes):
    """Collective-mode measures (Gaussian samples, as the data) and PID (exact covariance) on random sets."""
    from . import pid, shared
    n = int(cfg["model"]["network"]["n_record"])
    sets, acc = [], {x: {a: [] for a in ("Red", "UN", "Syn", "Joint")} for x in sizes}
    for _ in range(n_sets):
        sel = choose(rng, C.shape[0], n, pool)
        Cs = C[np.ix_(sel, sel)]
        sets.append(shared.set_measures(np.linalg.cholesky(Cs) @ rng.standard_normal((n, samples))))
        for x in sizes:
            r = pid.pid_from_covariance(Cs, x, n_draws, rng)
            for a in acc[x]:
                acc[x][a].append(np.mean(r[a]))
    out = shared.summarize(sets)
    for x in sizes:
        out.update({f"{a}_S{x}": float(np.mean(v)) for a, v in acc[x].items()})
    return out


def scenarios(cfg, overwrite=False, log=print):
    """Model along the developmental trajectory (trajectory.points) with the input strength following the
    stage schedule (developmental), kept at its early value (fixed) or absent (none: no external input). The three scenarios share
    the networks, the input structure, the field of view and the random numbers of the recorded sets, so they are
    identical where the strength is the same. Recorded sets from the largest community of each scenario
    (analysed_pool). One row per point, scenario and network."""
    import pandas as pd
    from . import trajectory
    f = results_dir(cfg) / "scenarios.csv"
    if not overwrite:
        df = saved_scenarios(cfg, log)
        if df is not None:
            return df
    S, P = _section(cfg), cfg["model"]["network"]
    N = int(P["N"])
    sizes = [int(x) for x in cfg["pid"]["source_sizes"]]
    bg = settings(cfg)
    if bg is None:
        raise ValueError("model.background.enabled is false")
    early = stage_scale(cfg, "Early")
    rows = []
    for _, p in trajectory.points(cfg).iterrows():
        for r in range(int(S["n_networks"])):
            X = _network(cfg, p.g, p.q, p.muE_sqrtN, np.random.default_rng([int(S["seed"]), int(p.point), r]))
            if X is None:
                log(f"point {p.point}: network {r} unstable")
                continue
            inp = inputs(cfg, N, seed=[int(bg.get("seed", 0)), r])
            for scen in SCENARIOS:
                scale = {"developmental": scale_at_age(cfg, p.age), "fixed": early, "none": 0.0}[scen]
                C = _cov(cfg, X, inp.matrix(scale))
                pool = analysed_pool(cfg, C, np.random.default_rng([int(S["seed"]), int(p.point), r, 10]))
                rng = np.random.default_rng([int(S["seed"]), int(p.point), r, 0])
                rows.append(dict(point=int(p.point), label=p.label, age=p.age, scenario=scen, scale=scale, network=r,
                                 n_analysed=N if pool is None else len(pool),
                                 **_set_stats(cfg, C, pool, rng, int(S["n_sets"]), int(S["samples"]),
                                              int(S["n_draws"]), sizes)))
        log(f"point {p.point} ({p.label}) done")
    df = pd.DataFrame(rows)
    df.to_csv(f, index=False)
    return df


def input_only(cfg, overwrite=False, log=print):
    """Can the input alone decorrelate the early network? The early network fixed, the input at strengths
    input_only_scales (times its early value), as it is and balanced (its component along the network's most
    amplified input direction, the leading right singular vector of A^-1, removed: an input tuned to the
    network); and the late and adult networks with the early input.
    Exact correlations of random sets of the recorded group (analysed_pool): mean and std of the pairwise correlations,
    lambda_1 / lambda_2, and the fraction of each neuron's variance driven by the input."""
    import pandas as pd
    from . import spectral
    f = results_dir(cfg) / "input_only.csv"
    if f.exists() and not overwrite:
        return pd.read_csv(f)
    S, P = _section(cfg), cfg["model"]["network"]
    N, n = int(P["N"]), int(P["n_record"])
    bg = settings(cfg)
    early = stage_scale(cfg, "Early")
    cases = [("Early", k * early, k, False) for k in S["input_only_scales"]]
    cases += [("Early", k * early, k, True) for k in S["input_only_scales"] if k]
    cases += [(st, early, 1, False) for st in ("Late", "Adult")] + [(st, 0.0, 0, False) for st in ("Late", "Adult")]
    rows = []
    for r in range(int(S["n_networks"])):
        inp = inputs(cfg, N, seed=[int(bg.get("seed", 0)), r])
        for st in ("Early", "Late", "Adult"):
            p = stage_point(cfg, st)
            X = _network(cfg, p["g"], p["q"], p["muE_sqrtN"], np.random.default_rng([int(S["seed"]), 99, r, STAGES.index(st)]))
            if X is None:
                continue
            v1 = None
            for stage, scale, rel, balanced in (c for c in cases if c[0] == st):
                Bc = inp.matrix(scale)
                if balanced and Bc is not None:   # input without component along the network's most amplified direction
                    if v1 is None:
                        from scipy.sparse.linalg import svds
                        v1 = svds(X, k=1)[2][0]
                    Bc = Bc - np.outer(v1, v1 @ Bc)
                C = _cov(cfg, X, Bc)
                Cp = private_variance(cfg) * cfg["model"]["network"]["noise"] ** 2 * np.einsum("ij,ij->i", X, X)
                # recorded sets from the largest community of a field of view, detected in each case (analysed_pool)
                pool = analysed_pool(cfg, C, np.random.default_rng([int(S["seed"]), r, 8]))
                rng = np.random.default_rng([int(S["seed"]), r, 7])
                mc, sc, l12, share = [], [], [], []
                for _ in range(int(S["n_sets"])):
                    sel = choose(rng, N, n, pool)
                    Cs = C[np.ix_(sel, sel)]
                    R = correlation(Cs)
                    w = np.sort(np.linalg.eigvalsh(R))[::-1]
                    off = spectral.offdiag(R)
                    mc.append(off.mean()); sc.append(off.std()); l12.append(w[0] / w[1])
                    share.append(np.mean(1 - Cp[sel] / np.diag(Cs)))
                rows.append(dict(stage=stage, relative_strength=rel, balanced=balanced, scale=scale, network=r, mean_corr=np.mean(mc),
                                 std_corr=np.mean(sc), l1_over_l2=np.mean(l12), input_share=np.mean(share)))
        log(f"input only: network {r} done")
    df = pd.DataFrame(rows)
    df.to_csv(f, index=False)
    return df


def communities(cfg, overwrite=False, log=print):
    """Functional communities of the early stage: fov neurons drawn from the whole network (all input groups),
    detected and accepted exactly as in the data (communities section of the configuration), with and
    without the background. For each accepted community: size and purity (fraction of its neurons from its
    most common input group)."""
    import random
    import pandas as pd
    from . import communities as com
    f = results_dir(cfg) / "communities.csv"
    if f.exists() and not overwrite:
        return pd.read_csv(f)
    S, P, Cc = _section(cfg), cfg["model"]["network"], cfg["communities"]
    N = int(P["N"])
    bg = settings(cfg)
    cc = Cc["consensus_clustering"]
    p = stage_point(cfg, "Early")
    rows = []
    for r in range(int(S["community_networks"])):
        X = _network(cfg, p["g"], p["q"], p["muE_sqrtN"], np.random.default_rng([int(S["seed"]), 99, r, 0]))
        if X is None:
            continue
        inp = inputs(cfg, N, seed=[int(bg.get("seed", 0)), r])
        group = inp.group
        fov = choose(np.random.default_rng([int(S["seed"]), r, 11]), N, int(S["fov"]))
        for name, scale in (("background", stage_scale(cfg, "Early")), ("none", 0.0)):
            C = _cov(cfg, X, inp.matrix(scale))[np.ix_(fov, fov)]
            corr = correlation(C)
            random.seed(int(S["seed"]) + r)
            c, info = com.consensus_clustering(np.clip(corr, 0, None), Cc["n_runs"], Cc["resolution"], cc["threshold"],
                                               Cc["min_consistent"])
            coh = com.cohesion(corr, c)
            ok = [k for k in com.accepted(info, coh, cc["min_stability"], cc["min_relative_cohesion"])
                  if len(c[k]) >= int(cfg["analysis"]["min_community_size"])]
            for k in ok:
                gk = group[fov[c[k]]]
                rows.append(dict(network=r, condition=name, community=str(k), size=len(c[k]),
                                 purity=float(np.bincount(gk).max() / len(gk)), stability=float(info["stability"][k])))
            if not ok:
                rows.append(dict(network=r, condition=name, community="", size=0, purity=np.nan, stability=np.nan))
        log(f"communities: network {r} done")
    df = pd.DataFrame(rows)
    df.to_csv(f, index=False)
    return df


# --------------------------------------------------------------------------
# Figure and tables
# --------------------------------------------------------------------------

SCENARIO_STYLE = {"developmental": dict(color="r", ls="-", label="Input fading (model)"),
                  "fixed": dict(color="b", ls="--", label="Input kept at its early strength"),
                  "none": dict(color="0.45", ls=":", label="Network-intrinsic dynamics (no input)")}
PANELS = (("mean_corr", r"$\bar{c}$", False), ("std_corr", r"$\delta c$", False),
          ("l1_over_l2", r"$\lambda_1/\lambda_2$", True), ("Red_S{big}", "Red, sources of {big}", False),
          ("Syn_S{big}", "Syn, sources of {big}", False), ("Joint_S{big}", "MI, sources of {big}", False))


def scenario_panels(cfg, df=None):
    """{name: figure}: the measures along the trajectory in the three scenarios (mean +- std over networks),
    with the data (median over subjects) at the early age, the late age and in adults placed at the stages."""
    from matplotlib.ticker import NullFormatter, ScalarFormatter
    from . import plotting, shared
    from .figures import CM, FS, _style, label_panels
    df = scenarios(cfg) if df is None else df
    big = max(int(x) for x in cfg["pid"]["source_sizes"])
    pts = df.drop_duplicates("point").sort_values("point")
    x = {p: i for i, p in enumerate(pts.point)}
    data = {st: shared.data_medians(cfg, g) for st, g in shared.stage_ages(cfg).items()}
    w, h = _section(cfg).get("size_cm", [16, 10])
    fig, axes = plotting.subplots(2, 3, figsize=(w * CM, h * CM))
    for ax, (key, name, logy) in zip(axes.flat, PANELS):
        key, name = key.replace("{big}", str(big)), name.replace("{big}", str(big))
        for scen, st in SCENARIO_STYLE.items():
            d = df[df.scenario == scen].groupby("point")[key]
            m, s = d.mean().reindex(pts.point), d.std().reindex(pts.point).fillna(0)
            xs = [x[p] for p in m.index]
            ax.plot(xs, m.values, marker="o", ms=3, lw=1.3, **st)
            ax.fill_between(xs, m - s, m + s, color=st["color"], alpha=0.12, lw=0)
        first = True
        for st, vals in data.items():
            row = pts[pts.label == st]
            if len(row) and np.isfinite(vals.get(key, np.nan)):
                ax.scatter(x[int(row.point.iloc[0])], vals[key], marker="D", s=22, color="k", zorder=8,
                           label="Data" if first else None)
                first = False
        if logy:
            ax.set_yscale("log")
            lo, hi = ax.get_ylim()
            ax.set_yticks([t for t in (1, 2, 5, 10, 20, 50, 100, 200) if lo <= t <= hi])
            ax.yaxis.set_major_formatter(ScalarFormatter())
            ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xticks(range(len(pts)))
        ax.set_xticklabels(list(pts.label), fontsize=FS - 2, rotation=90)
        ax.set_ylabel(name, fontsize=FS)
        _style(ax)
    h_, l_ = [], []
    for ax in axes.flat:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l_:
                h_.append(hh)
                l_.append(ll)
    fig.legend(h_, l_, loc="upper center", ncol=4, frameon=False, fontsize=FS - 2)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return label_panels({"supp_background_scenarios": fig})


def input_only_table(cfg, df=None):
    """LaTeX table of input_only."""
    import pandas as pd
    from .shared import _fmt
    from .tables import latex_table
    f = results_dir(cfg) / "input_only.csv"
    if df is None and not f.exists():
        return None
    df = pd.read_csv(f) if df is None else df
    if "balanced" not in df:
        df = df.assign(balanced=False)
    g = df.groupby(["stage", "balanced", "relative_strength"], sort=False)[
        ["mean_corr", "std_corr", "l1_over_l2", "input_share"]].mean()
    rows = []
    for (stage, bal, rel), v in g.iterrows():
        net = {"Early": "Early network", "Late": "Late network", "Adult": "Adult network"}[stage]
        inp = "none" if rel == 0 else (r"early $\times$ " + f"{rel:g}" + (", balanced" if bal else ""))
        rows.append([net, inp, _fmt(v.mean_corr), _fmt(v.std_corr), _fmt(v.l1_over_l2, 1), _fmt(v.input_share)])
    cap = (r"Can the input alone produce the developmental decorrelation? Model networks of the early, late and adult "
           r"stages driven by the input of the early stage at increasing strength (times its early value) or by private "
           r"noise only. Balanced: the input with its component along the network's most amplified input direction "
           r"removed (an input tuned to the network). Exact correlations of random sets of 100 neurons of the analysed "
           rf"community, mean over {int(df.network.nunique())} networks. Input share: fraction of each neuron's variance "
           r"driven by the input.")
    from .shared import data_clause
    dc = data_clause(cfg, [(st, k, lab, n) for st in ("Early", "Late", "Adult")
                           for k, lab, n in (("mean_corr", r"\bar{c}", 2), ("l1_over_l2", r"\lambda_1/\lambda_2", 1))],
                     prefix="For comparison, data (median over subjects): ")
    cap += (" " + dc + ".") if dc else ""
    return latex_table(rows, ["Network", "Input", r"$\bar{c}$", r"$\delta c$", r"$\lambda_1/\lambda_2$", "Input share"],
                       cap, "tab:supp_input_only")


def communities_table(cfg, df=None):
    """LaTeX table of communities (accepted communities per network and their sizes; the purity, fraction of a
    community's neurons from its most common input group, stays in communities.csv)."""
    import pandas as pd
    from .tables import latex_table
    f = results_dir(cfg) / "communities.csv"
    if df is None and not f.exists():
        return None
    df = pd.read_csv(f) if df is None else df
    rows = []
    for (net, cond), d in df.groupby(["network", "condition"]):
        d = d[d["size"] > 0]
        rows.append([str(int(net) + 1), {"background": "with background", "none": "network-intrinsic dynamics"}[cond], str(len(d)),
                     ", ".join(str(int(s)) for s in d["size"]) or "--"])
    S = _section(cfg)
    pur = df.loc[df["size"] > 0, "purity"]
    purity = "" if not len(pur) else (
        " Each accepted community is made of the neurons of one input group." if pur.min() >= 0.995 else
        f" Each accepted community is made almost entirely of the neurons of one input group (at least "
        f"{int(np.floor(100 * pur.min()))}\\% of them).")
    cap = (rf"Functional communities of the early model stage: {int(S['fov'])} neurons drawn from the whole network "
           r"(all input groups), detected and accepted exactly as in the data (consensus clustering, stability and "
           r"cohesion criteria, at least 100 neurons)." + purity)
    return latex_table(rows, ["Network", "Model", "Accepted", "Sizes"], cap, "tab:supp_background_communities")
