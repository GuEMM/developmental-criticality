"""Gaussian minimum-mutual-information (MMI) partial information decomposition with bias correction (Methods).
All quantities are in nats.

For one recording of N neurons (coarse-grained activity):
  repeat n_subsamples times:
    draw n_sample neurons; target = neuron with the largest sum of |correlation|;
    draw n_source_draws random pairs of disjoint source groups of size S;
    compute plugin PID, and its shuffle-corrected version (target circularly shifted,
    bias averaged over V replicates and subtracted).
"""

import warnings

import numpy as np

MIN_DOF_RATIO = 2.0
ATOMS = ("I1", "I2", "Joint", "Red", "Syn", "U1", "U2", "UN")


def _check_conditioning(T, d, context=""):
    dof = T - 1
    if dof <= d:
        raise ValueError(f"Singular covariance: T={T} samples for dimension d={d} ({context}).")
    if dof < MIN_DOF_RATIO * d:
        warnings.warn(f"Low degrees of freedom ({context}): T={T}, d={d}.", stacklevel=3)


def gaussian_mi_conditional(var_S, cross_S_R, Cinv_R):
    """I(S;R) = 0.5 ln(var S / (var S - c^T C_R^-1 c)), batched over leading axes."""
    cross_S_R = np.asarray(cross_S_R)
    quad = np.einsum("...i,...ij,...j->...", cross_S_R, Cinv_R, cross_S_R)
    var_b = np.broadcast_to(var_S, quad.shape)
    var_cond = var_b - quad
    bad = (var_cond <= 0) | (var_b <= 0)
    if np.any(bad):
        raise FloatingPointError(f"{int(bad.sum())} non-positive conditional variance(s).")
    return 0.5 * (np.log(var_b) - np.log(var_cond))


def combine_two_blocks(A, B, C):
    top = np.concatenate([A, B], axis=-1)
    bottom = np.concatenate([np.swapaxes(B, -1, -2), C], axis=-1)
    return np.concatenate([top, bottom], axis=-2)


def pid_from_inverses(var_S, cross_S_R1, cross_S_R2, Cinv_R1, Cinv_R2, Cinv_full):
    """Two-source MMI PID from precomputed inverse covariance blocks (batched)."""
    cross_S_R1, cross_S_R2 = np.asarray(cross_S_R1), np.asarray(cross_S_R2)
    batch = np.broadcast_shapes(cross_S_R1.shape[:-1], cross_S_R2.shape[:-1])
    I1 = gaussian_mi_conditional(var_S, cross_S_R1, Cinv_R1)
    I2 = gaussian_mi_conditional(var_S, cross_S_R2, Cinv_R2)
    cross_full = np.concatenate([
        np.broadcast_to(cross_S_R1, batch + cross_S_R1.shape[-1:]),
        np.broadcast_to(cross_S_R2, batch + cross_S_R2.shape[-1:]),
    ], axis=-1)
    Joint = gaussian_mi_conditional(var_S, cross_full, Cinv_full)
    Red = np.minimum(I1, I2)
    Syn = Joint - np.maximum(I1, I2)
    return dict(I1=I1, I2=I2, Joint=Joint, Red=Red, Syn=Syn, U1=I1 - Red, U2=I2 - Red)


def sample_source_partitions(n_candidates, S, n_draws, rng):
    order = np.argsort(rng.random((n_draws, n_candidates)), axis=1)
    return order[:, :S], order[:, S:2 * S]


def batch_submatrix(C, idx_row, idx_col=None):
    idx_col = idx_row if idx_col is None else idx_col
    return C[idx_row[:, :, None], idx_col[:, None, :]]


def prepare_subsample(X_sample, V, rng):
    """Covariances, target choice and shuffled target cross-covariances for one subsample."""
    n_sample, T = X_sample.shape
    C = np.cov(X_sample)
    target = choose_target(C)
    rest = np.array([i for i in range(n_sample) if i != target])
    S_c = X_sample[target] - X_sample[target].mean()
    X_rest_c = X_sample[rest] - X_sample[rest].mean(axis=1, keepdims=True)
    S_shuff = np.array([np.roll(S_c, rng.integers(1, T)) for _ in range(V)])          # circular shifts
    return dict(
        var_S=C[target, target],
        cross_S_all=C[target, rest],
        C_rest=C[np.ix_(rest, rest)],
        cross_shuff=(S_shuff @ X_rest_c.T) / (T - 1),
        n_candidates=len(rest),
        target=target,
        T=T,
    )


def run_draws(prep, S, n_draws, rng):
    """Plugin and shuffle-corrected PID for n_draws random source partitions."""
    idx1, idx2 = sample_source_partitions(prep["n_candidates"], S, n_draws, rng)
    C = prep["C_rest"]
    C11, C22, C12 = batch_submatrix(C, idx1), batch_submatrix(C, idx2), batch_submatrix(C, idx1, idx2)
    Cinv1, Cinv2 = np.linalg.inv(C11), np.linalg.inv(C22)
    Cinvf = np.linalg.inv(combine_two_blocks(C11, C12, C22))
    c1, c2 = prep["cross_S_all"][idx1], prep["cross_S_all"][idx2]

    plugin = pid_from_inverses(prep["var_S"], c1, c2, Cinv1, Cinv2, Cinvf)
    shuff = pid_from_inverses(prep["var_S"], prep["cross_shuff"][:, idx1], prep["cross_shuff"][:, idx2],
                              Cinv1, Cinv2, Cinvf)
    bias = {k: shuff[k].mean(axis=0) for k in ("I1", "I2", "Joint", "Syn")}

    I1 = plugin["I1"] - bias["I1"]
    I2 = plugin["I2"] - bias["I2"]
    Joint = plugin["Joint"] - bias["Joint"]
    Syn = plugin["Syn"] - bias["Syn"]
    corrected = dict(I1=I1, I2=I2, Joint=Joint, Syn=Syn, Red=I1 + I2 + Syn - Joint,
                     U1=(Joint - I2) - Syn, U2=(Joint - I1) - Syn)

    # Unique information of the more informative source, per draw. Under MMI exactly one of
    # U1, U2 is non-zero for the plugin estimate; which one is random, so averaging U1 and U2
    # separately gives about half the actual unique information.
    for res in (plugin, corrected):
        res["UN"] = np.maximum(res["U1"], res["U2"])

    out = {f"plugin_{k}": plugin[k] for k in ATOMS}
    out.update({f"corrected_{k}": corrected[k] for k in ATOMS})
    return out


def run_full_analysis(X, n_sample=100, S=1, n_source_draws=1000, n_subsamples=30, V=20, seed=0):
    """PID over n_subsamples random subsets of n_sample neurons of X (N x T, coarse-grained).

    Returns a dict of arrays of shape (n_subsamples, n_source_draws).
    """
    rng = np.random.default_rng(seed)
    N, T = X.shape
    _check_conditioning(T, d=2 * S + 1, context="target + both sources")
    keys = [f"{p}_{k}" for p in ("plugin", "corrected") for k in ATOMS]
    out = {k: np.empty((n_subsamples, n_source_draws)) for k in keys}
    for o in range(n_subsamples):
        idx = rng.choice(N, size=n_sample, replace=False)
        prep = prepare_subsample(X[idx, :], V, rng)
        draws = run_draws(prep, S=S, n_draws=n_source_draws, rng=rng)
        for k in keys:
            out[k][o, :] = draws[k]
    return out


def choose_target(C):
    """Index of the target neuron, the one with the largest sum of |correlation| with the others (Methods)."""
    d = np.sqrt(np.diag(C))
    return int(np.argmax(np.sum(np.abs(C / np.outer(d, d)), axis=0)))


def pid_from_covariance(C, S, n_draws, rng):
    """PID of a known (exact) covariance matrix, e.g. the model's long-time covariance.

    No sampling bias, so no shuffle correction. Returns per-draw arrays of I1, I2, Joint,
    Red, Syn, U1, U2, UN for n_draws random pairs of disjoint source groups of size S.
    """
    C = np.asarray(C, float)
    t = choose_target(C)
    rest = np.array([i for i in range(C.shape[0]) if i != t])
    idx1, idx2 = sample_source_partitions(len(rest), S, n_draws, rng)
    Cr = C[np.ix_(rest, rest)]
    C11, C22, C12 = batch_submatrix(Cr, idx1), batch_submatrix(Cr, idx2), batch_submatrix(Cr, idx1, idx2)
    res = pid_from_inverses(C[t, t], C[t, rest][idx1], C[t, rest][idx2], np.linalg.inv(C11),
                            np.linalg.inv(C22), np.linalg.inv(combine_two_blocks(C11, C12, C22)))
    res["UN"] = np.maximum(res["U1"], res["U2"])
    res["target"] = t
    return res


def summarize(results):
    """Mean and quartiles of every PID quantity over all subsamples and draws."""
    row = {}
    for k, v in results.items():
        v = np.asarray(v).ravel()
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        row[f"{k}_mean"], row[f"{k}_q1"], row[f"{k}_median"], row[f"{k}_q3"] = np.mean(v), q1, med, q3
    return row
