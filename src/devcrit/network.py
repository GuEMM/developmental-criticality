"""Linear rate network with Dale's law: build, check stability, long-time covariance, simulate.

    tau dr/dt = -r + W r + sigma tau sqrt(d_i) xi_i(t)        (Euler-Maruyama)

W has N neurons, a fraction f excitatory (first columns) and the rest inhibitory. Each
connection exists with probability q (Erdos-Renyi mask, diagonal included). Excitatory
weights are |N(muE, s)|, inhibitory ones -|N(g muE, s)|, with muE = muE_sqrtN / sqrt(N) and
s = sigma_sqrtN / sqrt(N). The absolute value enforces Dale's law. It raises the mean of the weights slightly when
muE is not much larger than s (at the early stage the outlier is 0.918, against 0.905 from Eq. S2). g is the inhibition/excitation ratio (its sign is irrelevant).
The Jacobian is A = (W - I) / tau; the network is stable if every eigenvalue of A has a
negative real part (every eigenvalue of W has real part < 1).
Private noise: neuron i receives white noise of variance sigma^2 d_i (noise matrix D = sigma^2 diag(d)),
d_i lognormal with mean 1 and log-standard deviation noise_sD (model.network.noise_sD; 0: d_i = 1, the
same noise for every neuron). The noise does not change W, so stability and spectrum are unaffected.
Structured background (model.background, src/devcrit/background.py): neuron i also receives the shared input
sum_k B_ik eta_k(t) (eta_k independent white noise), and its private noise is scaled by `private`:
noise matrix Q = private diag(d) + B B^T.
"""

import numpy as np

from . import background, model


def build_coupling(N, f, g, q, muE_sqrtN, sigma_sqrtN, rng=None):
    """Coupling matrix W (N x N) of the sparse Dale network."""
    rng = np.random.default_rng(rng)
    NE = int(round(f * N))
    muE, s = muE_sqrtN / np.sqrt(N), sigma_sqrtN / np.sqrt(N)
    mask = rng.random((N, N)) < q
    W = np.empty((N, N))
    W[:, :NE] = np.abs(rng.standard_normal((N, NE)) * s + muE)
    W[:, NE:] = -np.abs(rng.standard_normal((N, N - NE)) * s + abs(g) * muE)
    return W * mask


def jacobian(W, tau=1.0):
    return (W - np.eye(W.shape[0])) / tau


def theory(N, f, g, q, muE_sqrtN, sigma_sqrtN):
    """Predicted spectrum of W: bulk radius r_s and outlier lambda_out (Supplementary, Eqs. S1 and S2).
    Stable if both are below 1."""
    muE, s = muE_sqrtN / np.sqrt(N), sigma_sqrtN / np.sqrt(N)
    rs = float(model.bulk_radius(q, g, muE, N, s, f))
    lo = float(model.outlier(q, g, muE, N, f))
    return dict(bulk_radius=rs, outlier=lo, stable=bool(rs < 1 and lo < 1))


def noise_variances(N, sD, rng=None):
    """Relative private-noise variances d_i of N neurons: lognormal, mean 1, log-standard deviation sD.
    None for sD = 0 (every neuron d_i = 1)."""
    if not sD:
        return None
    d = np.exp(sD * np.random.default_rng(rng).standard_normal(N))
    return d / d.mean()


def long_time_covariance(A, noise=1.0, d=None, B=None, private=1.0):
    """Exact long-time (zero-frequency) covariance of the linear network:
    Sigma = noise^2 A^-1 Q A^-T, Q = private diag(d) + B B^T (d = None: all ones; B = None: no shared
    input). Eq. 14 of the article."""
    X = np.linalg.solve(A, np.eye(A.shape[0]))
    C = private * (X @ X.T if d is None else (X * d) @ X.T)
    if B is not None:
        XB = X @ B
        C += XB @ XB.T
    return noise ** 2 * C


def simulate(W, record, T=10000.0, dt=0.1, tau=1.0, noise=1.0, transient=500.0, rng=None,
             chunk=2000, dtype=np.float32, progress=None, d=None, B=None, private=1.0):
    """Euler-Maruyama simulation of the whole network from r = 0; returns the activity of the
    neurons in `record` after the transient, shape (len(record), n_steps), one column per dt.

    r(t + dt) = r + dt (-r + W r) / tau + sqrt(dt) noise (sqrt(private d) xi + B eta),  xi, eta ~ N(0, 1)
    (d: relative noise variance of each neuron, None = all ones; B: weights of the shared
    input sources, None = no shared input).
    float32 and noise drawn in chunks of `chunk` steps make it fast (~1-2 min for N = 2000,
    T = 10000, dt = 0.1).
    """
    rng = np.random.default_rng(rng)
    N = W.shape[0]
    steps, skip = int(round(T / dt)), int(round(transient / dt))
    M = (np.eye(N) + dt * (W - np.eye(N)) / tau).T.astype(dtype)   # r_next = r @ M + noise
    amp = (np.sqrt(dt * private) * noise * (np.ones(N) if d is None else np.sqrt(d))).astype(dtype)
    Bt = None if B is None else (np.sqrt(dt) * noise * B.T).astype(dtype)   # sources x neurons
    record = np.asarray(record)
    out = np.empty((len(record), steps - skip), dtype=dtype)
    r = np.zeros(N, dtype=dtype)
    t = 0
    while t < steps:
        n = min(chunk, steps - t)
        xi = rng.standard_normal((n, N), dtype=dtype) * amp
        if Bt is not None:
            xi += rng.standard_normal((n, Bt.shape[0]), dtype=dtype) @ Bt
        for i in range(n):
            r = r @ M + xi[i]
            if t + i >= skip:
                out[:, t + i - skip] = r[record]
        t += n
        if progress:
            progress(t, steps)
    return out


def case_name(case, g, q, muE_sqrtN, N, kind):
    """File name of one output (g positive, muE = muE_sqrtN / sqrt(N))."""
    muE = round(muE_sqrtN / np.sqrt(N), 4)
    return f"{kind}_Case_{case}_g_{abs(g)}_q_{q}_muE_{muE}_N_{N}_.npy"


def save_case(out_dir, case, g, q, muE_sqrtN, N, A, C_sub, rates):
    """Save the coupling matrix A, the long-time covariance of the recorded neurons and their
    activity, in the format read by model.simulation_cases (Figs. 3 and 6)."""
    from pathlib import Path
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    for kind, x in (("CouplingMatrix", A), ("Cltw", C_sub), ("FiringSeries", rates)):
        f = out_dir / case_name(case, g, q, muE_sqrtN, N, kind)
        np.save(f, x)
        files[kind] = f
    return files


def run_point(cfg, g, q, muE_sqrtN, case=None, simulate_activity=True, progress=None, log=print,
              background_scale=None):
    """Everything about one point (g, q, muE_sqrtN) with the settings of cfg["model"]:
    network, spectrum and stability; if stable, the exact long-time covariance of n_record
    random neurons and (simulate_activity) their simulated activity. With `case` set, the
    outputs are saved in paths.model_sims as Case_<case> (read by the Fig. 3 and 6 code).
    Structured background (model.background): strength `background_scale`; None: the value of the
    stage of `case` (figure4.stages; 0 for a case that is not a stage). The recorded neurons are drawn from the
    largest functional community of a field of view of model.network.fov neurons, as the data
    (background.analysed_pool).

    With `case` set, the field of view is simulated too and saved with its communities for the Fig. 3 raster
    (fov_file).

    Returns a dict: params {g, q, muE, N}, theory {bulk_radius, outlier, stable}, W, A,
    eig_W, stable, record, C_full, C (recorded neurons), rates (or None), files, background_scale,
    and fov (field of view: fov, label, mark, z) when one is simulated.
    """
    M, P = cfg["model"], cfg["model"]["network"]
    N, f, s = int(P["N"]), M["f"], M["sigma_sqrtN"]
    # one seed per case can be set in model.network.case_seeds (default: model.network.seed)
    seed = (P.get("case_seeds") or {}).get(case, (P.get("case_seeds") or {}).get(str(case), P["seed"]))
    # network, recorded neurons, noise, noise variances, field of view
    seeds = np.random.SeedSequence(seed).spawn(5)
    out = dict(params=dict(g=abs(g), q=q, muE=muE_sqrtN / np.sqrt(N), N=N),
               theory=theory(N, f, g, q, muE_sqrtN, s))
    W = build_coupling(N, f, g, q, muE_sqrtN, s, np.random.default_rng(seeds[0]))
    A = jacobian(W, P["tau"])
    eig = np.linalg.eigvals(W)
    out.update(W=W, A=A, eig_W=eig, stable=bool(eig.real.max() < 1))
    log(f"g = {g}, q = {q}, muE*sqrt(N) = {muE_sqrtN}: bulk radius {out['theory']['bulk_radius']:.3f}, "
        f"outlier {out['theory']['outlier']:.3f} (theory); max Re eig(W) = {eig.real.max():.3f} -> "
        + ("stable" if out["stable"] else "UNSTABLE (activity diverges)"))
    if not out["stable"]:
        return out
    scale = background.stage_scale(cfg, background.stage_of_case(cfg, case)) if background_scale is None \
        else float(background_scale)
    # seed of the input structure of single cases: model.background.case_seeds[case] (default: model.background.seed)
    in_seeds = (background.settings(cfg) or {}).get("case_seeds") or {}
    inp = background.inputs(cfg, N, seed=in_seeds.get(case, in_seeds.get(str(case))))
    Bs, private = inp.matrix(scale), background.private_variance(cfg)
    d = noise_variances(N, P.get("noise_sD", 0), np.random.default_rng(seeds[3]))
    C_full = long_time_covariance(A, P["noise"], d, Bs, private)
    # Recorded neurons: from the largest functional community of a field of view, as the data. A Fig. 3 case also
    # keeps the field of view and its communities for the raster, ordered by community with the analysed one marked.
    pool, view = background.analysed_pool(cfg, C_full, np.random.default_rng(seeds[4]), info=True)
    log("recorded neurons from " + (f"the largest community of the field of view ({len(pool)} neurons)"
                                    if pool is not None else "the whole network (no community large enough)"))
    fov = label = mark = None
    if case is not None:
        fov, label = view["fov"], view["label"]
        mark = np.ones(len(fov), bool) if pool is None else np.isin(fov, pool)
    record = background.choose(np.random.default_rng(seeds[1]), N, P["n_record"], pool)
    out.update(record=record, d=d, C_full=C_full, C=C_full[np.ix_(record, record)], rates=None, files=None,
               background_scale=scale if background.settings(cfg) is not None else 0.0)
    if Bs is not None:
        log(f"structured background: strength {scale:g}, private noise {private:g}")
    if simulate_activity:
        # one simulation for the recorded neurons and the field of view (the noise is drawn for every neuron, so
        # recording more neurons does not change the activity of the recorded ones)
        both = record if fov is None else np.union1d(record, fov)
        rates = simulate(W, both, P["T"], P["dt"], P["tau"], P["noise"], P["transient"],
                         np.random.default_rng(seeds[2]), progress=progress, d=d, B=Bs, private=private)
        out["rates"] = rates[np.searchsorted(both, record)]
        if fov is not None:
            out["fov"] = _save_field_of_view(cfg, case, fov, rates[np.searchsorted(both, fov)], label, mark, log)
    if case is not None and out["rates"] is not None:
        out["files"] = save_case(cfg["paths"]["model_sims"], case, g, q, muE_sqrtN, N, A, out["C"], out["rates"])
    return out


def fov_file(cfg, case):
    """File of the field of view of a Fig. 3 case (written by run_point)."""
    from pathlib import Path
    return Path(cfg["paths"]["model_sims"]) / f"FieldOfView_Case_{case}.npz"


def _save_field_of_view(cfg, case, fov, rates, label, mark, log=print):
    """Saves the field of view of a Fig. 3 case in fov_file(cfg, case): neurons, community labels, the neurons of the
    analysed community (mark: those of the pool the recorded neurons of the other panels are drawn from) and the
    activity of the last model.raster_last_steps steps, z-scored on the whole series as the recorded raster."""
    z = (rates - rates.mean(1, keepdims=True)) / rates.std(1, keepdims=True)
    out = dict(fov=fov, label=label, mark=mark, z=z[:, -int(cfg["model"]["raster_last_steps"]):].astype(np.float16))
    n = int(label.max()) + 1
    log(f"field of view: {len(fov)} neurons, {n} accepted communities, sizes "
        f"{[int((label == i).sum()) for i in range(n)]}; {int(mark.sum())} of them in the analysed community")
    f = fov_file(cfg, case)
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, **out)
    return out
