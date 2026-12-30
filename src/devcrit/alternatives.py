"""Intrinsic mechanisms against input-based alternatives (Supplementary, "What the network does and what the
input does"; scripts/11_alternatives.py).

For each feature of the data there is an intrinsic explanation (the position of the network relative to the two
critical surfaces) and an input-based alternative. These analyses show which one is needed:
  - fov_simulation, community_separation: a simulated field of view of the early stage (all input groups):
                     functional connectivity and raster ordered by the communities detected as in the data, and
                     the separation of the communities at each stage.
  - dominant_mode, dominant_references: the early dominant mode from Type-I proximity (early network, with each
                     part of its background) or from structured input to networks further from Type-I
                     criticality (same g and mu_E, lower q): a common input, the input patterns, or both;
                     correlations, spectrum, mutual information, the variance share of the common input, and the
                     time scale of the leading mode (Modes) for a common input of increasing correlation time.
  - synergy:         the early synergy of large groups for each part of the background and for input patterns
                     of many profiles.
  - robustness:      the model stages for variations of every detail of the structured background.
"""

import numpy as np
import pandas as pd

from . import background, network, spectral


# Families of input patterns, around the early background. Every entry changes the strengths of the sources and
# keeps the total strength and the fraction of neurons reached; K (optional) changes the number of sources, total
# (optional) the total strength (0: no patterns). kind: "family" (another profile with about the same effective
# number of sources, (sum w)^2 / sum w^2) or "control". name: label (LaTeX and matplotlib); profile and a:
# background.pattern_strengths.
PATTERN_FAMILIES = [
    dict(name=r"power law, $k^{-1}$", profile="power", a=1.0, kind="family"),
    dict(name=r"exponential, $e^{-k/8}$", profile="exponential", a=8.0, kind="family"),
    dict(name="log-normal, log-SD 1.34", profile="lognormal", a=1.34, kind="family"),
    dict(name="two levels: 10 sources\n30 times stronger", profile="two_level", a=30.0, kind="family"),
    dict(name="equal strengths", profile="power", a=0.0, kind="control"),
    dict(name="no patterns", profile="power", a=0.0, total=0.0, kind="control"),
]


def _section(cfg):
    d = dict(seed=0, n_networks=5, n_sets=10, n_draws=40, fov=400, raster_steps=30000,
             common_strengths=[0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0], community_tau=[0.0, 2.0, 10.0, 50.0, 100.0],
             alt_q=[0.30, 0.35, 0.40], dominant_networks=3, dominant_draws=20, pattern_totals=[0.0, 1.0, 2.0, 4.0, 8.0],
             synergy_networks=3, synergy_draws=20,
             synergy_K=[20, 50, 100, 300], synergy_a=[0.0, 0.5, 1.0, 1.5], synergy_frac=[1.0, 0.2],
             synergy_total=[1.0, 2.0, 4.0, 8.0], data_syn_early=0.13, pattern_families=PATTERN_FAMILIES)
    d.update(cfg.get("supplementary_alternatives") or {})
    return d


CURRENT_COLUMNS = {"dominant_mode.csv": ["network", "row", "x", "lambda_out", "common_share", "receive_common_input"],
                   "dominant_references.csv": ["reference", "lambda_out"],
                   "synergy.csv": ["part", "network", "case", "K", "a", "frac", "total"],
                   "families.csv": ["family", "kind", "stage", "profile"]}


def saved(cfg, name, log=print):
    """The saved table results/alternatives/<name>, or None if it is missing or was written by an older version."""
    return background.read_current(results_dir(cfg) / name, CURRENT_COLUMNS[name], log)


def results_dir(cfg):
    from pathlib import Path
    d = Path(cfg["paths"]["results"]) / "alternatives"
    d.mkdir(parents=True, exist_ok=True)
    return d


# --------------------------------------------------------------------------
# Field of view of the early stage
# --------------------------------------------------------------------------

def fov_simulation(cfg, overwrite=False, log=print):
    """Early stage with its structured background: `fov` neurons (all input groups),
    exact long-time covariance and simulated activity; communities detected and accepted as in the data.
    Saved in results/alternatives/fov.npz."""
    f = results_dir(cfg) / "fov.npz"
    if f.exists() and not overwrite:
        z = np.load(f, allow_pickle=True)
        return {k: z[k] for k in z.files}
    S, M, P = _section(cfg), cfg["model"], cfg["model"]["network"]
    N = int(P["N"])
    p = background.stage_point(cfg, "Early")
    seeds = np.random.SeedSequence([int(S["seed"]), 5]).spawn(3)
    W = network.build_coupling(N, M["f"], p["g"], p["q"], p["muE_sqrtN"], M["sigma_sqrtN"], np.random.default_rng(seeds[0]))
    inp = background.inputs(cfg, N)
    Bs = inp.matrix(background.stage_scale(cfg, "Early"))
    private = background.private_variance(cfg)
    fov = background.choose(np.random.default_rng(seeds[1]), N, int(S["fov"]))
    C = network.long_time_covariance(network.jacobian(W, P["tau"]), P["noise"], None, Bs, private)[np.ix_(fov, fov)]
    corr = background.correlation(C)
    label = background.detect_model_communities(cfg, corr, int(S["seed"]))
    n_ok = int(label.max()) + 1
    log(f"field of view: {n_ok} accepted communities, sizes {[int((label == i).sum()) for i in range(n_ok)]}")
    rates = network.simulate(W, fov, P["T"], P["dt"], P["tau"], P["noise"], P["transient"],
                             np.random.default_rng(seeds[2]), B=Bs, private=private)
    out = dict(corr=corr, label=label, group=inp.group[fov], rates=rates[:, -int(S["raster_steps"]):])
    np.savez_compressed(f, **out)
    return out


def fov_panels(cfg, sim=None):
    """{name: figure}: correlation matrix of the field of view ordered by detected community (lines: community
    borders; neurons in no community last), and raster of the simulated activity in the same order with the
    community of each neuron in color (as Fig. 1)."""
    import matplotlib.pyplot as plt
    from . import plotting
    from .figures import CM, FS, label_panels
    sim = fov_simulation(cfg) if sim is None else sim
    corr, label = sim["corr"], sim["label"]
    n_comm = int(label.max()) + 1
    order = np.concatenate([np.flatnonzero(label == i) for i in range(n_comm)] + [np.flatnonzero(label < 0)])
    colors = plt.cm.hsv_r(np.linspace(0, 0.75, max(n_comm, 3)))
    borders = np.cumsum([int((label == i).sum()) for i in range(n_comm)])
    out = {}
    fig, ax = plotting.subplots(figsize=(7 * CM, 6 * CM))
    im = ax.imshow(corr[np.ix_(order, order)], cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
    for b in borders[:-1] if n_comm else []:
        ax.axhline(b - 0.5, color="k", lw=0.6)
        ax.axvline(b - 0.5, color="k", lw=0.6)
    if n_comm:
        ax.axhline(borders[-1] - 0.5, color="k", lw=0.6, ls="--")
        ax.axvline(borders[-1] - 0.5, color="k", lw=0.6, ls="--")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("Neuron (ordered by community)", fontsize=FS - 1)
    ax.set_ylabel("Neuron", fontsize=FS - 1)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.ax.tick_params(labelsize=FS - 2)
    cb.set_label(r"$c_{ij}$", fontsize=FS - 1)
    out["supp_alt_fov_corr"] = fig
    r = sim["rates"][order]
    z = (r - r.mean(1, keepdims=True)) / r.std(1, keepdims=True)
    fig, (axc, ax) = plotting.subplots(1, 2, figsize=(9 * CM, 6 * CM), gridspec_kw=dict(width_ratios=[1, 30], wspace=0.03))
    lab = label[order]
    axc.imshow(np.array([colors[l] if l >= 0 else (0.8, 0.8, 0.8, 1) for l in lab])[:, None, :], aspect="auto",
               interpolation="nearest")
    axc.set_xticks([])
    axc.set_yticks([])
    axc.set_ylabel("Neuron (ordered by community)", fontsize=FS - 1)
    ax.imshow(z, vmin=0, vmax=1, aspect="auto", cmap="gray_r")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("Time", fontsize=FS - 1)
    out["supp_alt_fov_raster"] = fig
    return label_panels(out)


def community_separation(cfg, overwrite=False, log=print):
    """How separated are the communities of a field of view at each stage? For `fov` neurons from all input
    groups (exact correlations), the cohesion of each input group as defined for the data
    ((mean correlation within - mean correlation with all other neurons) / within; communities.cohesion), and
    the mean correlation within and between input groups. One row per stage and network
    (results/alternatives/community_separation.csv)."""
    from . import communities as com
    f = results_dir(cfg) / "community_separation.csv"
    if f.exists() and not overwrite:
        return pd.read_csv(f)
    S, P = _section(cfg), cfg["model"]["network"]
    N = int(P["N"])
    bg = background.settings(cfg) or {}
    G = int(bg.get("groups", 3))
    rows = []
    for stage in ("Early", "Late", "Adult"):
        p = background.stage_point(cfg, stage)
        for r in range(int(S["n_networks"])):
            A, X = _jacobian_inverse(cfg, p, np.random.default_rng([int(S["seed"]), 51, r]))
            inp = background.inputs(cfg, N, seed=[int(bg.get("seed", 0)), r])
            C = _cov(cfg, X, None, inp.matrix(background.stage_scale(cfg, stage)))
            fov = background.choose(np.random.default_rng([int(S["seed"]), 52, r]), N, int(S["fov"]))
            R = background.correlation(C[np.ix_(fov, fov)])
            g = inp.group[fov]
            coh = com.cohesion(R, {f"c_{k}": np.flatnonzero(g == k) for k in range(G)})
            within = np.mean([R[np.ix_(g == k, g == k)][np.triu_indices(int((g == k).sum()), 1)].mean() for k in range(G)])
            between = np.mean([R[np.ix_(g == k, g != k)].mean() for k in range(G)])
            rows.append(dict(stage=stage, network=r, cohesion=float(np.mean(list(coh.values()))),
                             within=float(within), between=float(between)))
        log(f"community separation: {stage} done")
    df = pd.DataFrame(rows)
    df.to_csv(f, index=False)
    return df


# --------------------------------------------------------------------------
# Measures of a covariance matrix (random sets of recorded neurons)
# --------------------------------------------------------------------------

def set_stats(cfg, C, sets, rng, n_draws, pid_sizes=(1, 49)):
    """Mean over the sets of: mean and std of the pairwise correlations, lambda_1/lambda_2, and PID atoms (exact
    covariance)."""
    from . import pid
    rows = []
    for sel in sets:
        Cs = C[np.ix_(sel, sel)]
        R = background.correlation(Cs)
        w, _ = spectral.sorted_eig(R)
        off = spectral.offdiag(R)
        r = dict(mean_corr=off.mean(), std_corr=off.std(), l1_over_l2=w[0] / w[1])
        for x in pid_sizes:
            res = pid.pid_from_covariance(Cs, x, n_draws, rng)
            r.update({f"{a}_S{x}": float(np.mean(res[a])) for a in ("Red", "UN", "Syn", "Joint")})
        rows.append(r)
    return pd.DataFrame(rows).mean().to_dict()


def _jacobian_inverse(cfg, p, rng):
    M, P = cfg["model"], cfg["model"]["network"]
    W = network.build_coupling(int(P["N"]), M["f"], p["g"], p["q"], p["muE_sqrtN"], M["sigma_sqrtN"], rng)
    A = network.jacobian(W, P["tau"])
    return A, np.linalg.solve(A, np.eye(A.shape[0]))


def _cov(cfg, X, d=None, Bs=None):
    """noise^2 X (private diag(d) + Bs Bs^T) X^T."""
    P = cfg["model"]["network"]
    private = background.private_variance(cfg)
    C = private * ((X * d) @ X.T if d is not None else X @ X.T)
    if Bs is not None:
        XB = X @ Bs
        C = C + XB @ XB.T
    return P["noise"] ** 2 * C


# --------------------------------------------------------------------------
# Early dominant mode: Type-I proximity or common input
# --------------------------------------------------------------------------

def _pc_vectors(C, sel, N, k=5):
    """Leading k eigenvectors of the correlation matrix of the neurons `sel`, as projection vectors on the
    z-scored activity (u_i / sigma_i), padded to all N neurons."""
    Cs = C[np.ix_(sel, sel)]
    s = np.sqrt(np.diag(Cs))
    _, v = spectral.sorted_eig(background.correlation(Cs))
    U = np.zeros((N, k))
    U[sel] = v[:, :k] / s[:, None]
    return U


# --------------------------------------------------------------------------
# Time scales of the collective modes (exact, linear dynamics)
# --------------------------------------------------------------------------

class Modes:
    """Exact integrated autocorrelation times of projections u^T r of the stationary linear dynamics
        dr = A r dt + sqrt(d_private) dW + Bs xi dt + sqrt(c) b xi_c dt,
    where the columns of Bs are the shared external sources and b (the last column of B) a common input of
    intensity c. The sources xi are white noise of unit intensity (tau_in = 0) or OU processes of correlation
    time tau_in with the same zero-frequency power (d xi = -xi/tau_in dt + dW/tau_in), so the long-time
    covariance does not depend on tau_in. Through the eigendecomposition of the (augmented) drift,
    A = V diag(l) V^-1, with a = V^T u and M = V^-1 D V^-T:
        tau(u) = sum_ij (a_i / -l_i) a_j M_ij / -(l_i + l_j)  /  sum_ij a_i a_j M_ij / -(l_i + l_j).
    The decomposition is done once; D, and so M, is linear in c."""

    def __init__(self, A, d_private, B, tau_in=0.0, ou=None, scaled=None):
        """ou: boolean mask of the columns of B that are OU processes of correlation time tau_in (default: all
        of them if tau_in > 0, none otherwise); the other sources are white. scaled: boolean mask of the columns
        whose intensity is the factor c of times() (default: the last column); the others have intensity 1."""
        N, K = A.shape[0], B.shape[1]
        self.N = N
        ou = np.full(K, bool(tau_in)) if ou is None else np.asarray(ou, bool) & bool(tau_in)
        if scaled is None:
            scaled = np.zeros(K, bool)
            scaled[-1] = True
        scaled = np.asarray(scaled, bool)
        ok = np.flatnonzero(ou)
        Ko = len(ok)
        Aa = A if not Ko else np.block([[A, B[:, ok]], [np.zeros((Ko, N)), -np.eye(Ko) / tau_in]])
        lam, V = np.linalg.eig(Aa)
        Vi = np.linalg.inv(V)
        Vr = Vi[:, :N]
        cols = np.zeros((Vi.shape[0], K), complex)          # V^-1 times the noise vector of each source
        w = np.flatnonzero(~ou)
        if len(w):
            cols[:, w] = Vr @ B[:, w]
        if Ko:
            cols[:, ok] = Vi[:, N:] / tau_in
        M0 = d_private * (Vr @ Vr.T)
        rest, sc = cols[:, ~scaled], cols[:, scaled]
        M0 = M0 + rest @ rest.T
        self.lam, self.V = lam, V
        self.K = -1.0 / (lam[:, None] + lam[None, :])
        self.MK0 = M0 * self.K
        self.MKc = (sc @ sc.T) * self.K

    def times(self, U, c=0.0):
        a = self.V[: self.N].T @ U if self.V.shape[0] > self.N else self.V.T @ U
        MK = self.MK0 + c * self.MKc if c else self.MK0
        den = np.einsum("ik,ij,jk->k", a, MK, a)
        num = np.einsum("ik,ij,jk->k", a / -self.lam[:, None], MK, a)
        return (num / den).real


DOMINANT_REFERENCES = [
    ("no structured input", dict(group_strength=0.0, patterns=0.0)),
    ("input groups only", dict(patterns=0.0)),
    ("input patterns only", dict(group_strength=0.0)),
    ("full background", dict()),
]


def group_common_variance(cfg):
    """Variance of the input that the input groups give, in common, to the neurons of one group: with G groups
    of strength s and centred indicators, (1 - 1/G)^2 s (balanced by the other groups)."""
    bg = background.settings(cfg) or {}
    G, s = int(bg.get("groups", 0)), float(bg.get("group_strength", 0.0))
    if not G or not s:
        return 0.0
    return (1 - 1 / G) ** 2 * s if bg.get("group_centred", True) else s


def dominant_references(cfg, overwrite=False, log=print):
    """The early network near Type-I criticality with each part of its background (DOMINANT_REFERENCES; private
    noise always): the measures of dominant_mode, on the same networks and neurons."""
    import copy
    f = results_dir(cfg) / "dominant_references.csv"
    if not overwrite:
        df = saved(cfg, f.name, log)
        if df is not None:
            return df
    S, P = _section(cfg), cfg["model"]["network"]
    N, n = int(P["N"]), int(P["n_record"])
    bg0 = background.settings(cfg) or {}
    s_early = background.stage_scale(cfg, "Early")
    big = max(int(x) for x in cfg["pid"]["source_sizes"])
    p = background.stage_point(cfg, "Early")
    acc = {}
    for r in range(int(S["dominant_networks"])):
        A, X = _jacobian_inverse(cfg, p, np.random.default_rng([int(S["seed"]), 31, r]))
        lout = float(np.linalg.eigvals(np.eye(N) + A * P["tau"]).real.max())
        rng = np.random.default_rng([int(S["seed"]), 32, r])
        for name, ch in DOMINANT_REFERENCES:
            c = copy.deepcopy(cfg)
            c["model"]["background"].update(_bg_change(bg0, **ch))
            inp = background.inputs(c, N, seed=[int(bg0.get("seed", 0)), r])
            C = _cov(c, X, None, inp.matrix(s_early))
            # recorded sets from the largest community of the field of view, the same for every case of a network
            pool = background.analysed_pool(cfg, C, np.random.default_rng([int(S["seed"]), 33, r]))
            sets = [background.choose(rng, N, n, pool) for _ in range(int(S["n_sets"]))]
            st = set_stats(cfg, C, sets, rng, int(S["dominant_draws"]), pid_sizes=(big,))
            acc.setdefault(name, []).append(dict(st, lambda_out=lout))
    df = pd.DataFrame([dict(reference=k, q=p["q"], **pd.DataFrame(v).mean().to_dict()) for k, v in acc.items()])
    df.to_csv(f, index=False)
    log("dominant mode: references done")
    return df


COMMON_GROUP = 0        # input group whose neurons receive the common input of dominant_mode

DOMINANT_ROWS = [
    ("common input only", "common", dict(group_strength=0.0, patterns=0.0)),
    ("input patterns only", "patterns", dict(group_strength=0.0)),
    ("patterns and common input", "common", dict(group_strength=0.0)),
]


def dominant_mode(cfg, overwrite=False, log=print):
    """The early dominant mode from proximity to Type-I criticality or from a strong input.
    Reference: the early network near Type-I criticality with its full early background (fixed).
    Alternatives: the early g and mu_E with lower connection probabilities (alt_q), further from Type-I
    criticality, each with private noise plus (DOMINANT_ROWS):
      "common input only":         an input shared by all neurons of one input group, of variance c
                                   (common_strengths); no input groups, no input patterns;
      "input patterns only":       the input patterns of the early background with total strength c
                                   (pattern_totals); no input groups, no common input;
      "patterns and common input": the input patterns of the early background plus the common input of variance c.
    The recorded neurons belong to the group that receives the common input.
    For each: mean and std of the correlations, lambda_1/lambda_2, mutual information of sources of the largest
    PID size, the outlier of the coupling matrix, the share of each recorded neuron's variance driven by
    the common input, and the fraction of the recorded neurons that receive it (1 by construction). With the patterns
    and common input, also the integrated autocorrelation time of the leading correlation mode and of modes 2-5, with the common input white or low-pass filtered with correlation
    time tau_c (community_tau, units of tau; the other inputs white; the same long-time covariance for every
    tau_c); the reference with white input. Mean over dominant_networks networks."""
    import copy
    f = results_dir(cfg) / "dominant_mode.csv"
    if not overwrite:
        df = saved(cfg, f.name, log)
        if df is not None:
            return df
    S, P = _section(cfg), cfg["model"]["network"]
    N, n = int(P["N"]), int(P["n_record"])
    bg0 = background.settings(cfg) or {}
    private = background.private_variance(cfg)
    s_early = background.stage_scale(cfg, "Early")
    big = max(int(x) for x in cfg["pid"]["source_sizes"])
    early = background.stage_point(cfg, "Early")
    nets = [("near Type I", early)] + [(f"q = {q:g}", dict(early, q=float(q))) for q in S["alt_q"]]
    taus = [float(t) for t in S["community_tau"]]
    rows = []
    for label, p in nets:
        todo = ([("reference", "common", {}, [0.0])] if label == "near Type I" else
                [(row, xkind, ch, list(S["pattern_totals"] if xkind == "patterns" else S["common_strengths"]))
                 for row, xkind, ch in DOMINANT_ROWS])
        acc = {}
        for r in range(int(S["dominant_networks"])):
            A, X = _jacobian_inverse(cfg, p, np.random.default_rng([int(S["seed"]), 31, r]))
            lout = float(np.linalg.eigvals(np.eye(N) + A * P["tau"]).real.max())
            XP = private * (X @ X.T)
            rng = np.random.default_rng([int(S["seed"]), 32, r])
            for row, xkind, ch, xs in todo:
                modes = None                           # the drift does not depend on x within a row
                for x in xs:
                    c = copy.deepcopy(cfg)
                    change = _bg_change(bg0, **ch)
                    if xkind == "patterns":
                        change.update(_bg_change(bg0, patterns=float(x)))
                    c["model"]["background"].update(change)
                    inp = background.inputs(c, N, seed=[int(bg0.get("seed", 0)), r])
                    Bs = inp.matrix(s_early)
                    Bs = np.zeros((N, 0)) if Bs is None else Bs
                    u = (inp.group == COMMON_GROUP).astype(float)
                    cc = float(x) if xkind == "common" else 0.0
                    Bc = np.hstack([Bs, u[:, None]])
                    XB = X @ (Bc * np.sqrt(np.r_[np.ones(Bs.shape[1]), cc]))
                    C = XP + XB @ XB.T
                    # Recorded sets from the largest community of a field of view, the same for every case of a network.
                    # In the rows with a common input the field of view lies within the neurons that receive it
                    # (also at c = 0), so that every recorded neuron receives the common input.
                    within = np.flatnonzero(u) if row != "reference" and xkind == "common" else None
                    pool = background.analysed_pool(cfg, C, np.random.default_rng([int(S["seed"]), 33, r]), within)
                    sets = [background.choose(rng, N, n, pool) for _ in range(int(S["n_sets"]))]
                    st = set_stats(cfg, C, sets, rng, int(S["dominant_draws"]), pid_sizes=(big,))
                    d = np.diag(C)
                    sel = np.concatenate(sets)
                    xc = X @ (u * np.sqrt(cc))
                    st.update(lambda_out=lout, common_share=float(np.mean(xc[sel] ** 2 / d[sel])),
                              receive_common_input=np.nan if within is None else float(u[sel].mean()))
                    if row in ("patterns and common input", "reference"):
                        U = _pc_vectors(C, sets[0], N)
                        slow = np.zeros(Bc.shape[1], bool)
                        slow[-1] = True                # the common input
                        if modes is None:
                            modes = {t: Modes(A, private, Bc, t, slow) for t in (taus if row != "reference" else [0.0])}
                        for t, md in modes.items():
                            tt = md.times(U, cc)
                            acc.setdefault((row, x, t), []).append(dict(st, tau_pc1=tt[0], tau_pc2to5=float(np.mean(tt[1:5]))))
                    else:
                        acc.setdefault((row, x, np.nan), []).append(st)
        for (row, x, t), v in acc.items():
            d = pd.DataFrame(v).mean().to_dict()
            if "tau_pc1" in d:
                d["tau_ratio"] = d["tau_pc1"] / d["tau_pc2to5"]
            rows.append(dict(network=label, row=row, x=x, community_tau=t, g=p["g"], q=p["q"], muE_sqrtN=p["muE_sqrtN"], **d))
        log(f"dominant mode: {label} done")
    df = pd.DataFrame(rows)
    df.to_csv(f, index=False)
    return df


# --------------------------------------------------------------------------
# Families of input patterns
# --------------------------------------------------------------------------

def _families(cfg):
    bg = background.settings(cfg) or {}
    K, tot, a, f0 = _pattern_reference(bg)
    out = []
    for fam in _section(cfg)["pattern_families"]:
        fam = dict(fam)
        fam.setdefault("total", tot)
        fam.setdefault("K", K)
        fam.setdefault("kind", "family")
        fam["model"] = (fam["profile"] == bg.get("pattern_profile", "power") and np.isclose(float(fam["a"]), a)
                        and np.isclose(float(fam["total"]), tot) and int(fam["K"]) == K)
        out.append(fam)
    return out, (K, tot, a, f0)


def _pattern_reference(bg):
    pat = [list(x) for x in bg.get("patterns", [[100, 4.0, 1.0]])][0]
    return int(pat[0]), float(pat[1]), float(pat[2]) if len(pat) > 2 else 0.0, float(pat[3]) if len(pat) > 3 else 1.0


def families(cfg, overwrite=False, log=print):
    """Input patterns of different families (pattern_families: profile of the strengths of the sources; number, total
    strength and fraction of neurons reached as in the early background unless stated), at the
    early and late stages, on the same networks and neurons as robustness: the measures of set_stats
    (families.csv) and the mean eigenvalue spectrum of the correlation matrix of the recorded sets, from the exact
    long-time covariance (families_spectra.csv)."""
    import copy
    f = results_dir(cfg) / "families.csv"
    fs = f.with_name("families_spectra.csv")
    if not overwrite:
        df = saved(cfg, f.name, log)
        if df is not None and fs.exists():
            return df, pd.read_csv(fs)
    S, P = _section(cfg), cfg["model"]["network"]
    N, n = int(P["N"]), int(P["n_record"])
    fams, (K, tot, a0, f0) = _families(cfg)
    nets, rows, spec = {}, [], []
    for fam in fams:
        c = copy.deepcopy(cfg)
        c["model"]["background"].update(pattern_profile=fam["profile"],
                                         patterns=[[int(fam["K"]), float(fam["total"]), float(fam["a"]), f0]])
        bg = background.settings(c) or {}
        for stage in ("Early", "Late"):
            p = background.stage_point(c, stage)
            scale = background.stage_scale(c, stage)
            acc, ws = [], []
            for r in range(int(S["n_networks"])):
                key = (stage, r)
                if key not in nets:                  # the networks of robustness
                    nets[key] = _jacobian_inverse(c, p, np.random.default_rng(
                        [int(S["seed"]), 41, ("Early", "Late", "Adult").index(stage), r]))[1]
                X = nets[key]
                inp = background.inputs(c, N, seed=[int(bg.get("seed", 0)), r])
                C = _cov(c, X, None, inp.matrix(scale))
                pool = background.analysed_pool(c, C, np.random.default_rng([int(S["seed"]), 43, r]))
                rng = np.random.default_rng([int(S["seed"]), 42, r])
                sets = [background.choose(rng, N, n, pool) for _ in range(int(S["n_sets"]))]
                for sel in sets:
                    Cs = C[np.ix_(sel, sel)]
                    ws.append(spectral.sorted_eig(background.correlation(Cs))[0])
                acc.append(set_stats(c, C, sets, rng, int(S["n_draws"])))
            rows.append(dict(family=fam["name"], kind=fam["kind"], stage=stage, profile=fam["profile"], a=float(fam["a"]),
                             K=int(fam["K"]), total=float(fam["total"]), model=bool(fam["model"]),
                             **pd.DataFrame(acc).mean().to_dict()))
            w = np.mean(ws, axis=0)
            spec += [dict(family=fam["name"], stage=stage, rank=i + 1, eigenvalue=float(x)) for i, x in enumerate(w)]
        log(f"families: {fam['name']} done")
    df = pd.DataFrame(rows)
    df.to_csv(f, index=False)
    pd.DataFrame(spec).to_csv(fs, index=False)
    return df, pd.DataFrame(spec)


def data_synergy(cfg):
    """Synergy of the largest source groups in the data at the early age (median over subjects), the reference line of
    the synergy figures; supplementary_alternatives.data_syn_early if the data have not been analysed here."""
    from . import shared
    big = max(int(x) for x in cfg["pid"]["source_sizes"])
    v = shared.data_medians(cfg, cfg["figure6"]["early_age"]).get(f"Syn_S{big}", np.nan)
    return float(v) if np.isfinite(v) else float(_section(cfg)["data_syn_early"])


def families_panels(cfg, data=None):
    """{name: figure}. supp_alt_families: (a) eigenvalue spectrum of the correlation matrix of the recorded sets at the
    early stage for every family and control (exact long-time covariance, mean over sets and networks; legend below
    the panels); (b) synergy of
    sources of the largest PID size at the early stage, with the data (dotted: median over subjects at the early age
    when the data results are there, data_syn_early otherwise)."""
    import matplotlib.pyplot as plt
    from . import plotting
    from .figures import CM, FS, _style, label_axes
    df, sp = families(cfg) if data is None else data
    fams, _ = _families(cfg)
    big = max(int(x) for x in cfg["pid"]["source_sizes"])
    pal = iter(plt.cm.tab10(np.arange(10)))
    cols = {}
    for fam in fams:
        cols[fam["name"]] = ((0.2, 0.2, 0.2, 1.0) if fam["model"] else (0.55, 0.55, 0.55, 1.0) if fam["kind"] == "control"
                             else next(pal))
    style = {f["name"]: dict(color=cols[f["name"]], lw=2.0 if f["model"] else 1.2,
                             ls=":" if f["kind"] == "control" and float(f["total"]) == 0 else
                             "--" if f["kind"] == "control" else "-") for f in fams}
    label = {f["name"]: f["name"] + (" (model)" if f["model"] else "") for f in fams}
    fs = FS - 3
    fig, axes = plotting.subplots(1, 2, figsize=(17 * CM, 7 * CM), gridspec_kw=dict(wspace=0.9))
    ax = axes[0]
    for fam in fams:
        e = sp[(sp.family == fam["name"]) & (sp.stage == "Early")]
        ax.plot(e["rank"], e.eigenvalue, label=label[fam["name"]], **style[fam["name"]])
    ax.set(xscale="log", yscale="log")
    ax.set_xlabel("Rank", fontsize=fs)
    ax.set_ylabel("Eigenvalue", fontsize=fs)
    ax.set_title("early stage", fontsize=fs)
    ax.legend(fontsize=fs, frameon=False, loc="upper left", bbox_to_anchor=(-0.25, -0.2), ncol=3,
              handlelength=1.6, columnspacing=1.0, labelspacing=0.3)   # below the panels, clear of the curves
    ax = axes[1]
    e = df[df.stage == "Early"].set_index("family").reindex([f["name"] for f in fams])
    y = np.arange(len(e))[::-1]
    ax.barh(y, e[f"Syn_S{big}"], color=[cols[nm] for nm in e.index], height=0.7)
    ax.axvline(data_synergy(cfg), color="k", ls=":", lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels([label[nm] for nm in e.index])
    ax.set_xlabel(f"Synergy, sources of {big}", fontsize=fs)
    ax.set_title("early stage", fontsize=fs)
    for ax in axes:
        _style(ax)
    for ax in axes:                                  # one font size for titles, labels, ticks and legend
        ax.tick_params(labelsize=fs - 1)
    axes[1].tick_params(axis="y", labelsize=fs)       # names of the sets of patterns, as the legend
    label_axes(fig, axes)
    return {"supp_alt_families": fig}


def families_table(cfg, data=None):
    """LaTeX table of families: early and late measures for each family of input patterns, and the data."""
    from . import shared
    from .tables import latex_table
    from .shared import _fmt
    if data is None and saved(cfg, "families.csv") is None:
        return None
    df = families(cfg)[0] if data is None else data[0]
    big = max(int(x) for x in cfg["pid"]["source_sizes"])
    items = [("Early", "std_corr", r"$\delta c$", 2), ("Early", "l1_over_l2", r"$\lambda_1/\lambda_2$", 1),
             ("Early", f"Syn_S{big}", "Syn", 3), ("Early", f"Joint_S{big}", "MI", 2),
             ("Late", "std_corr", r"$\delta c$", 2), ("Late", "l1_over_l2", r"$\lambda_1/\lambda_2$", 1),
             ("Late", f"Syn_S{big}", "Syn", 3), ("Late", f"Joint_S{big}", "MI", 2)]
    ages = {"Early": str(cfg["figure6"]["early_age"]), "Late": str(cfg["figure6"]["late_age"])}
    rows = []
    data_v = {st: shared.data_medians(cfg, g) for st, g in ages.items()}
    rows.append([f"Data (P{ages['Early']}, P{ages['Late']})"] + [_fmt(data_v[st].get(k, np.nan), d) for st, k, _, d in items])
    for name in dict.fromkeys(df.family):
        r = df[df.family == name].set_index("stage")
        label = name.replace("\n", " ") + (" (model)" if bool(r.model.iloc[0]) else "")
        rows.append([label] + [_fmt(float(r.loc[st, k]), d) if st in r.index else "--" for st, k, _, d in items])
    header = ["Input patterns"] + [f"{h}, {st.lower()}" for st, _, h, _ in items]
    K, tot, a0, f0 = _pattern_reference(background.settings(cfg) or {})
    cap = (rf"Families and cases of input patterns. Unless stated, {K} sources of total strength {tot:g}, each reaching "
           rf"{100 * f0:g}\% of the neurons; families: other profiles of the strengths with about the same effective "
           r"number of sources; input groups, networks and recorded neurons as in the reference. "
           rf"Information atoms of sources of {big} neurons. Exact covariance, mean over "
           rf"{int(_section(cfg)['n_networks'])} networks. Data: median over subjects.")
    return latex_table(rows, header, cap, "tab:supp_families")


# --------------------------------------------------------------------------
# Robustness to the details of the structured background
# --------------------------------------------------------------------------

def robustness_variants(cfg):
    """(name, changes to model.background) for each variant; one ingredient changed at a time."""
    bg = background.settings(cfg) or {}
    pat = [list(x) for x in bg.get("patterns", [[100, 4.0, 1.0]])]
    K, tot, a = int(pat[0][0]), float(pat[0][1]), float(pat[0][2]) if len(pat[0]) > 2 else 0.0
    f0 = float(pat[0][3]) if len(pat[0]) > 3 else 1.0
    lognormal = bg.get("pattern_profile", "power") == "lognormal"

    def P(**kw):
        k, t, e, f = kw.get("K", K), kw.get("tot", tot), kw.get("a", a), kw.get("f", f0)
        return {"patterns": [[k, t, e, f]]}
    if lognormal:
        profile = [(f"{K // 2} sources", P(K=K // 2)), (f"{2 * K} sources", P(K=2 * K)),
                   ("equal strengths", P(a=0.0)), (f"log-SD {a / 2:g}", P(a=a / 2)), (f"log-SD {1.5 * a:g}", P(a=1.5 * a))]
    else:
        profile = [("20 sources", P(K=20)), ("300 sources", P(K=300)),
                   ("equal strengths", P(a=0.0)), ("strengths ~ k^-0.5", P(a=0.5)), ("strengths ~ k^-1.5", P(a=1.5))]
    reach = [(f"sources reach {100 * f:g}% of neurons", P(f=f)) for f in (1.0, 0.2) if not np.isclose(f, f0)]
    return [
        ("reference", {}),
        ("2 input groups", {"groups": 2}), ("5 input groups", {"groups": 5}),
        ("group strength 0.5", {"group_strength": 0.5 * bg.get("group_strength", 1.0)}),
        ("group strength x2", {"group_strength": 2 * bg.get("group_strength", 1.0)}),
        ("no input groups", {"group_strength": 0.0}),
        ("uncentred groups", {"group_centred": False}),
        *profile,
        ("total strength x0.5", P(tot=tot / 2)), ("total strength x2", P(tot=tot * 2)),
        *reach,
        (("unequal input per neuron" if bg.get("equal_input", False) else "equal input per neuron"),
         {"equal_input": not bg.get("equal_input", False)}),
        ("private noise 0.25", {"private": 0.25}), ("private noise 1", {"private": 1.0}),
    ]


def robustness(cfg, overwrite=False, log=print):
    """The three model stages for every variant of robustness_variants: measures of set_stats; mean over
    n_networks networks. One row per variant and stage."""
    import copy
    f = results_dir(cfg) / "robustness.csv"
    if f.exists() and not overwrite:
        return pd.read_csv(f)
    S, P = _section(cfg), cfg["model"]["network"]
    N, n = int(P["N"]), int(P["n_record"])
    rows = []
    nets = {}
    for name, change in robustness_variants(cfg):
        c = copy.deepcopy(cfg)
        c["model"]["background"].update(change)
        bg = background.settings(c) or {}
        for stage in ("Early", "Late", "Adult"):
            p = background.stage_point(c, stage)
            scale = background.stage_scale(c, stage)
            acc = []
            for r in range(int(S["n_networks"])):
                key = (stage, r)
                if key not in nets:                  # the same networks for every variant
                    nets[key] = _jacobian_inverse(c, p, np.random.default_rng([int(S["seed"]), 41, ("Early", "Late", "Adult").index(stage), r]))[1]
                X = nets[key]
                inp = background.inputs(c, N, seed=[int(bg.get("seed", 0)), r])
                C = _cov(c, X, None, inp.matrix(scale))
                pool = background.analysed_pool(c, C, np.random.default_rng([int(S["seed"]), 43, r]))
                rng = np.random.default_rng([int(S["seed"]), 42, r])
                sets = [background.choose(rng, N, n, pool) for _ in range(int(S["n_sets"]))]
                acc.append(set_stats(c, C, sets, rng, int(S["n_draws"])))
            rows.append(dict(variant=name, stage=stage, **pd.DataFrame(acc).mean().to_dict()))
        log(f"robustness: {name} done")
        pd.DataFrame(rows).to_csv(f.with_name("robustness_partial.csv"), index=False)
    df = pd.DataFrame(rows)
    df.to_csv(f, index=False)
    f.with_name("robustness_partial.csv").unlink(missing_ok=True)
    return df


def _variant_tex(name):
    """A variant name of robustness_variants in LaTeX ("strengths ~ k^-0.5", "x2", "20%")."""
    import re
    name = re.sub(r"~ k\^(-?[\d.]+)", r"$\\propto k^{\1}$", name)
    name = re.sub(r"\bx([\d.]+)", r"$\\times\1$", name)
    return name.replace("%", r"\%")


def robustness_table(cfg, df=None):
    """LaTeX table of robustness: per variant, the early structure (lambda_1/lambda_2, large-group synergy), the
    late dip (large-group MI at the early, late and adult stage) and the late unique information of large groups."""
    from .tables import latex_table
    from .shared import _fmt
    f = results_dir(cfg) / "robustness.csv"
    if df is None and not f.exists():
        return None
    df = pd.read_csv(f) if df is None else df
    big = max(int(x) for x in cfg["pid"]["source_sizes"])
    rows = []
    for v in dict.fromkeys(df.variant):
        d = df[df.variant == v].set_index("stage")
        e, l, a = d.loc["Early"], d.loc["Late"], d.loc["Adult"]
        mi = " / ".join(_fmt(x[f"Joint_S{big}"]) for x in (e, l, a))
        rows.append([_variant_tex(v), _fmt(e.l1_over_l2, 1), _fmt(e[f"Syn_S{big}"], 2), mi, _fmt(l[f"UN_S{big}"], 3)])
    from .shared import data_clause
    dc = data_clause(cfg, [("Early", "l1_over_l2", r"\lambda_1/\lambda_2", 1), ("Early", f"Syn_S{big}", r"\mathrm{Syn}", 2),
                           ("Early", f"Joint_S{big}", r"\mathrm{MI}", 2), ("Late", f"Joint_S{big}", r"\mathrm{MI}", 2),
                           ("Late", f"UN_S{big}", r"\mathrm{Un}", 3), ("Adult", f"Joint_S{big}", r"\mathrm{MI}", 2)],
                     prefix="Data (median over subjects): ")
    cap = (r"Robustness of the model to the details of the structured background: one ingredient changed at a time "
           rf"({int(_section(cfg)['n_networks'])} networks per stage, the same networks in every row). Early stage: dominance "
           rf"$\lambda_1/\lambda_2$ and synergy of sources of {big} neurons; mutual information of sources of {big} neurons "
           r"at the early, late and adult stage; unique information at the late stage." + (" " + dc + "." if dc else ""))
    return latex_table(rows, ["Variant", r"$\lambda_1/\lambda_2$", "Syn", "MI E / L / A",
                              "Un (late)"], cap, "tab:supp_robustness")


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------

# --------------------------------------------------------------------------
# Early synergy: which part of the background makes it, and how robust it is
# --------------------------------------------------------------------------

SYNERGY_COMPONENTS = [
    ("none", dict(group_strength=0.0, patterns=0.0)),
    ("input groups", dict(patterns=0.0)),
    ("patterns", dict(group_strength=0.0)),
    ("full background", dict()),
]


def _bg_change(bg, group_strength=None, patterns=None, **pattern_kw):
    """Changes to model.background: switch components off (0.0) or change the pattern profile
    (K, a, frac, total)."""
    ch = {}
    pat = [list(x) for x in bg.get("patterns", [[100, 4.0, 1.0]])][0]
    K, tot, a = int(pat[0]), float(pat[1]), float(pat[2]) if len(pat) > 2 else 0.0
    f = float(pat[3]) if len(pat) > 3 else 1.0
    if group_strength is not None:
        ch["group_strength"] = group_strength
    if patterns is not None or pattern_kw:
        ch["patterns"] = [[int(pattern_kw.get("K", K)), float(pattern_kw.get("total", tot) if patterns is None else patterns),
                           float(pattern_kw.get("a", a)), float(pattern_kw.get("frac", f))]]
    return ch


def synergy(cfg, overwrite=False, log=print):
    """Synergy (and the other atoms) of large groups at the early stage.
    part = "components": each part of the background alone and together (SYNERGY_COMPONENTS), for the early
        network near Type-I criticality.
    part = "profiles": the early network near Type-I criticality with input patterns of different profiles:
        number of sources K (synergy_K), profile parameter of their strengths a (synergy_a: log-SD for
        pattern_profile lognormal, decay exponent for power; 0 = equal strengths), fraction of neurons each
        source reaches (synergy_frac), and total strength (synergy_total; the other three fixed at the reference). Mean over n_networks networks (the same networks for every case)."""
    import copy
    f = results_dir(cfg) / "synergy.csv"
    if not overwrite:
        df = saved(cfg, f.name, log)
        if df is not None:
            return df
    S, P = _section(cfg), cfg["model"]["network"]
    N, n = int(P["N"]), int(P["n_record"])
    bg0 = background.settings(cfg) or {}
    pat = [list(x) for x in bg0.get("patterns", [[100, 4.0, 1.0]])][0]
    s_early = background.stage_scale(cfg, "Early")
    nets = {"near Type I": background.stage_point(cfg, "Early")}
    cases = [("components", "near Type I", name, ch) for name, ch in SYNERGY_COMPONENTS]
    for K in S["synergy_K"]:
        for a in S["synergy_a"]:
            for fr in S["synergy_frac"]:
                cases.append(("profiles", "near Type I", f"K={K:g}, a={a:g}, frac={fr:g}",
                              dict(K=K, a=a, frac=fr, total=float(pat[1]))))
    f0 = float(pat[3]) if len(pat) > 3 else 1.0
    for t in S["synergy_total"]:
        for K in S["synergy_K"]:
            cases.append(("profiles", "near Type I", f"K={K:g}, a={float(pat[2]):g}, frac={f0:g}, total={t:g}",
                          dict(K=K, a=float(pat[2]), frac=f0, total=t)))
        for a in S["synergy_a"]:
            cases.append(("profiles", "near Type I", f"K={int(pat[0])}, a={a:g}, frac={f0:g}, total={t:g}",
                          dict(K=int(pat[0]), a=a, frac=f0, total=t)))
    seen, uniq = set(), []
    for cs in cases:                                       # the reference profile appears in several scans
        k = (cs[0], cs[1], tuple(sorted(_bg_change(bg0, **cs[3]).items(), key=str)) if cs[0] == "profiles" else cs[2])
        k = (cs[0], cs[1], str(k[2]))
        if k not in seen:
            seen.add(k)
            uniq.append(cs)
    cases = uniq
    X_cache, rows = {}, []
    for part, net, name, ch in cases:
        c = copy.deepcopy(cfg)
        c["model"]["background"].update(_bg_change(bg0, **ch))
        bg = background.settings(c) or {}
        acc = []
        for r in range(int(S["synergy_networks"])):
            if (net, r) not in X_cache:
                X_cache[(net, r)] = _jacobian_inverse(c, nets[net], np.random.default_rng([int(S["seed"]), 81, list(nets).index(net), r]))[1]
            X = X_cache[(net, r)]
            inp = background.inputs(c, N, seed=[int(bg.get("seed", 0)), r])
            C = _cov(c, X, None, inp.matrix(s_early))
            pool = background.analysed_pool(c, C, np.random.default_rng([int(S["seed"]), 83, r]))
            rng = np.random.default_rng([int(S["seed"]), 82, r])
            sets = [background.choose(rng, N, n, pool) for _ in range(int(S["n_sets"]))]
            acc.append(set_stats(c, C, sets, rng, int(S["synergy_draws"]), pid_sizes=(max(int(x) for x in cfg["pid"]["source_sizes"]),)))
        p = c["model"]["background"]["patterns"][0]
        rows.append(dict(part=part, network=net, case=name, K=p[0], a=p[2] if len(p) > 2 else 0.0,
                         frac=p[3] if len(p) > 3 else 1.0, total=p[1], **pd.DataFrame(acc).mean().to_dict()))
        log(f"synergy: {part}, {net}, {name} done")
    df = pd.DataFrame(rows)
    df.to_csv(f, index=False)
    return df


def synergy_panels(cfg, df=None):
    """{name: figure}. supp_alt_synergy: synergy of sources of 49 neurons at the early stage (early network near
    Type-I criticality): (a) for each part of the background alone and together; for input patterns of
    different profiles: (b) against the profile parameter of the strengths (log-SD, or decay exponent), one
    line per number of sources and line style per fraction of neurons reached (reference total strength);
    (c) against the total strength of the patterns, one line per number of sources (reference profile and
    fraction); (d) against the total strength, one line per profile parameter (reference number of sources
    and fraction). Dotted line: the data at P8."""
    import matplotlib.pyplot as plt
    from . import plotting
    from .figures import CM, FS, _style, label_axes
    df = synergy(cfg) if df is None else df
    big = max(int(x) for x in cfg["pid"]["source_sizes"])
    key = f"Syn_S{big}"
    data_syn = data_synergy(cfg)
    bg = background.settings(cfg) or {}
    pat = [list(x) for x in bg.get("patterns", [[100, 4.0, 1.0]])][0]
    K0, T0, a0 = int(pat[0]), float(pat[1]), float(pat[2]) if len(pat) > 2 else 0.0
    f0 = float(pat[3]) if len(pat) > 3 else 1.0
    lognormal = bg.get("pattern_profile", "power") == "lognormal"
    par_label = "Log-SD of the strengths" if lognormal else r"Decay exponent of the strengths $a$"
    par_name = (lambda a: f"log-SD {a:g}") if lognormal else (lambda a: rf"$a={a:g}$")
    prof = df[df.part == "profiles"].copy()
    # the reference of each scan from the table itself (the scans of total strength fix the fraction, and either
    # the profile parameter or the number of sources), so the panels do not depend on the config matching it
    scan = prof.groupby(["K", "a", "frac"]).total.nunique().reset_index()
    scan = scan[scan.total > 1]
    if len(scan):
        f0 = float(scan.frac.mode().iloc[0])
        scan = scan[np.isclose(scan.frac, f0)]
        a0 = float(scan.groupby("a").K.nunique().idxmax())
        K0 = int(scan.groupby("K").a.nunique().idxmax())
        T0 = float(prof[np.isclose(prof.frac, f0)].total.value_counts().idxmax())
    Ks = sorted(prof.K.unique())
    As = sorted(prof.a.unique())
    kcol = dict(zip(Ks, plt.cm.viridis(np.linspace(0, 0.85, len(Ks)))))
    acol = dict(zip(As, plt.cm.magma(np.linspace(0.1, 0.8, len(As)))))
    fig, axes = plotting.subplots(1, 4, figsize=(26 * CM, 5.8 * CM), gridspec_kw=dict(wspace=0.5))
    comp = df[(df.part == "components") & (df.network == "near Type I")].drop_duplicates("case")
    ax = axes[0]
    ax.bar(np.arange(len(comp)), comp[key], 0.7, color="b", alpha=0.8)
    ax.set_xticks(np.arange(len(comp)))
    ax.set_xticklabels(list(comp.case), rotation=35, ha="right", fontsize=FS - 3)
    ax.set_title("parts of the background", fontsize=FS - 2)
    axes_prof = axes[1:]
    ax = axes_prof[0]
    g = prof[np.isclose(prof.total, T0)]
    fracs = sorted(prof.frac.unique(), reverse=True)
    styles = dict(zip(fracs, ["-", "--", ":", "-."]))
    for K in Ks:
        for fr in fracs:
            d = g[(g.K == K) & np.isclose(g.frac, fr)].drop_duplicates("a").sort_values("a")
            if len(d) > 1:
                ax.plot(d.a, d[key], "o" + styles[fr], color=kcol[K], ms=3, lw=1.2)
    for K in Ks:
        ax.plot([], [], "-", color=kcol[K], lw=1.2, label=f"{int(K)} sources")
    for fr in fracs:
        ax.plot([], [], styles[fr], color="0.4", lw=1.2, label=f"{100 * fr:g}% of neurons")
    ax.set_xticks(As)
    ax.set_xticklabels([f"{a:g}" for a in As])
    ax.set_xlabel(par_label, fontsize=FS - 1)
    ax.set_title(f"total strength {T0:g}", fontsize=FS - 2)
    ax.legend(fontsize=FS - 5, frameon=False, loc="upper right", ncol=2, columnspacing=0.8, handlelength=1.8)
    ax = axes_prof[1]
    g = prof[np.isclose(prof.a, a0) & np.isclose(prof.frac, f0)]
    for K in Ks:
        d = g[g.K == K].drop_duplicates("total").sort_values("total")
        if len(d) > 1:
            ax.plot(d.total, d[key], "o-", color=kcol[K], ms=3, lw=1.2, label=f"{int(K)} sources")
    ax.set_xlabel("Total strength of the patterns", fontsize=FS - 1)
    ax.set_title(f"{par_name(a0)}, {100 * f0:g}% of neurons", fontsize=FS - 2)
    ax.legend(fontsize=FS - 4, frameon=False, loc="upper left")
    ax = axes_prof[2]
    g = prof[(prof.K == K0) & np.isclose(prof.frac, f0)]
    for a in As:
        d = g[np.isclose(g.a, a)].drop_duplicates("total").sort_values("total")
        if len(d) > 1:
            ax.plot(d.total, d[key], "o-", color=acol[a], ms=3, lw=1.2,
                    label="equal strengths" if a == 0 else par_name(a))
    ax.set_xlabel("Total strength of the patterns", fontsize=FS - 1)
    ax.set_title(f"{K0} sources, {100 * f0:g}% of neurons", fontsize=FS - 2)
    ax.legend(fontsize=FS - 4, frameon=False, loc="upper left")
    top = 1.45 * float(df[key].max())          # room for the legends above the lines
    for ax in axes:
        ax.axhline(data_syn, color="k", ls=":", lw=1)
        ax.set_ylim(0, top)
        ax.set_ylabel(f"Synergy, sources of {big}", fontsize=FS - 1)
        _style(ax)
    label_axes(fig, axes)
    return {"supp_alt_synergy": fig}


DOMINANT_ITEMS = [("mean_corr", r"$\bar{c}$", False), ("std_corr", r"$\delta c$", False),
                  ("l1_over_l2", r"$\lambda_1/\lambda_2$", True), ("Joint_S49", "MI, sources of 49", False)]


def dominant_mode_panels(cfg, df=None):
    """{name: figure}.
    supp_alt_dominant: one row per input of DOMINANT_ROWS (common input only; input patterns only; patterns and
        common input), one column per measure (mean and std of the correlations, lambda_1/lambda_2, mutual
        information of sources of 49 neurons); green lines: networks further from Type-I criticality (one per q,
        labelled with q and the outlier); horizontal lines: the early network near Type-I criticality with no
        structured input, the input groups only, the input patterns only and the full background (the same in
        every panel); blue star: the model (near Type-I criticality, full background), on the full-background
        line at the model's own input on the horizontal axis (the input groups act on the recorded community as a
        common input of variance group_common_variance; the patterns have the total strength of the early
        background).
    The time-scale ratios of dominant_mode (common input white or of correlation time tau_c) are cited in the
    Supplementary text, without a figure."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, NullFormatter
    from . import plotting
    from .figures import CM, FS, _style, label_axes
    df = dominant_mode(cfg) if df is None else df
    ref = df[df.row == "reference"].iloc[0]
    refs = dominant_references(cfg).set_index("reference")
    ref_style = {"no structured input": dict(color="0.55", ls=":"), "input groups only": dict(color="tab:orange", ls="-."),
                 "input patterns only": dict(color="tab:purple", ls=(0, (5, 2))), "full background": dict(color="b", ls="--")}
    # the model's values: the input groups act on the recorded community as a common input of variance c_model;
    # the patterns have total strength p_model
    c_model = group_common_variance(cfg)
    bg = background.settings(cfg) or {}
    p_model = float([list(x) for x in bg.get("patterns", [[100, 4.0, 1.0]])][0][1])
    model_x = {"common input only": c_model, "input patterns only": p_model, "patterns and common input": c_model}
    nets = [c for c in dict.fromkeys(df.network) if c != "near Type I"]
    fmt = FuncFormatter(lambda v, _: f"{v:g}")
    greens = plt.cm.Greens(np.linspace(0.95, 0.45, max(len(nets), 1)))
    out = {}
    fig, axes = plotting.subplots(len(DOMINANT_ROWS), len(DOMINANT_ITEMS), figsize=(20 * CM, 16 * CM),
                                  gridspec_kw=dict(wspace=0.55, hspace=1.0))
    for i, (row, xkind, _) in enumerate(DOMINANT_ROWS):
        for j, (k, lab, log) in enumerate(DOMINANT_ITEMS):
            ax = axes[i, j]
            for net, col in zip(nets, greens):
                d = df[(df.network == net) & (df.row == row)].drop_duplicates("x").sort_values("x")
                ax.plot(d.x, d[k], "o-", color=col, ms=3, lw=1.2,
                        label=rf"$q={d.q.iloc[0]:g}$ ($\lambda_{{\mathrm{{out}}}}={d.lambda_out.iloc[0]:.2f}$)")
            for name, st in ref_style.items():
                ax.axhline(float(refs.loc[name, k]), lw=1, label=f"near Type I, {name}", **st)
            ax.plot([model_x[row]], [float(refs.loc["full background", k])], "*", color="b", ms=9, mec="k", mew=0.4,
                    zorder=5, label="the model (near Type I, full background)" if i == 0 and j == 0 else None)
            if log:
                ax.set_yscale("log")
                top = max(100.0, 10 ** np.ceil(np.log10(df[df.row == row][k].max())))
                ax.set_ylim(1, top)
                ax.set_yticks([v for v in (1, 10, 100, 1000, 10000) if v <= top])
                ax.yaxis.set_major_formatter(fmt)
                ax.yaxis.set_minor_formatter(NullFormatter())
            else:
                ax.set_ylim(0, None)
            ax.set_xlabel("Common input variance $c$" if xkind == "common" else "Total strength of the patterns",
                          fontsize=FS - 2)
            ax.set_ylabel(lab, fontsize=FS - 1)
            _style(ax)
    h, l = axes[0, 0].get_legend_handles_labels()
    h[len(nets):], l[len(nets):] = h[len(nets):], [x.replace("near Type I, ", rf"near Type I ($q={ref.q:g}$, "
                                                              rf"$\lambda_{{\mathrm{{out}}}}={ref.lambda_out:.2f}$): ", 1)
                                                    if x.startswith("near Type I, ") and "model" not in x else x
                                                    for x in l[len(nets):]]
    fig.legend(h, l, fontsize=FS - 3, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.97), ncol=2)
    label_axes(fig, axes.ravel())
    for i, (row, _, _) in enumerate(DOMINANT_ROWS):     # row titles, centred above each row
        top = max(ax.get_position().y1 for ax in axes[i])
        fig.text(0.5, top + 0.035, row[0].upper() + row[1:], ha="center", va="bottom", fontsize=FS - 1,
                 fontweight="bold")
    out["supp_alt_dominant"] = fig

    return out


def dominant_mode_table(cfg, df=None):
    """LaTeX table of dominant_mode for the patterns and common input: static measures, share of variance of the
    common input, and the time-scale ratio for each tau_c; and the reference."""
    from .tables import latex_table
    from .shared import _fmt
    df = saved(cfg, "dominant_mode.csv") if df is None else df
    if df is None:
        return None
    big = max(int(x) for x in cfg["pid"]["source_sizes"])
    sub = df[df.row.isin(["reference", "patterns and common input"])]
    taus = sorted(sub.community_tau.dropna().unique())
    rows = []
    for (net, x), d in sub.groupby(["network", "x"], sort=False):
        r = d.iloc[0]
        ratio = []
        for t in taus:
            v = d[d.community_tau == t].tau_ratio
            ratio.append(_fmt(float(v.iloc[0]), 1) if len(v) else "")
        name = rf"near Type I, $q={r.q:g}$" if net == "near Type I" else rf"$q={r.q:g}$, $c={x:g}$"
        rows.append([name, _fmt(r.lambda_out), _fmt(r.mean_corr), _fmt(r.std_corr), _fmt(r.l1_over_l2, 1),
                     _fmt(r[f"Joint_S{big}"]), _fmt(r.common_share), *ratio])
    private = float((background.settings(cfg) or {}).get("private", 1.0))
    cap = (r"The early dominant mode from proximity to Type-I criticality or from a common input. Near Type I: the "
           r"early network with its full background (white input). The other rows: the early $g$ and $\mu_E$ with a "
           r"lower connection probability $q$, further from Type-I criticality, with private noise, "
           r"the input patterns of the early background and an input common to all neurons of the "
           rf"recorded community, of variance $c$ (private noise: {_fmt(private)}). $\lambda_{{\mathrm{{out}}}}$: "
           rf"outlier of the coupling matrix. MI: sources of {big} neurons. Share: fraction of each neuron's variance "
           r"driven by the common input. Ratio: integrated autocorrelation time of the leading correlation mode over "
           r"the mean of modes 2--5, with the common input white or of correlation time $\tau_c$ (units of the "
           r"neuronal time constant; the other inputs white). Mean over "
           rf"{int(_section(cfg)['dominant_networks'])} networks.")
    header = ["Case", r"$\lambda_{\mathrm{out}}$", r"$\bar{c}$", r"$\delta c$", r"$\lambda_1/\lambda_2$", "MI", "Share"]
    header += ["Ratio, white" if not t else rf"$\tau_c={t:g}$" for t in taus]
    return latex_table(rows, header, cap, "tab:supp_dominant_mode")
