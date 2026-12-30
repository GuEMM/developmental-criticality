"""Functional communities: consensus clustering of repeated Louvain runs, and which neurons are analysed (Methods)."""

import json
from pathlib import Path

import networkx as nx
import numpy as np


def save(path, **record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(record, fh, indent=1)


def load(path):
    with open(path) as fh:
        return json.load(fh)


# --------------------------------------------------------------------------
# Is there modular structure? (decides which neurons are analysed)
# --------------------------------------------------------------------------

def significant_modes(xc, n_shuffles=20, rng=None):
    """Number of eigenvalues of the correlation matrix above the noise level.

    xc: coarse-grained activity (n_cells, n_windows). The noise level is the largest
    eigenvalue obtained after circularly shifting each neuron's series by an independent
    random lag (keeps each neuron's autocorrelation, destroys correlations between neurons),
    maximum over `n_shuffles` shifts (p < 1/(n_shuffles + 1) for each mode).
      0  no correlation structure beyond noise
      1  a single collective mode (one-mode: all neurons fluctuate together)
      >1 several modes: groups of neurons with their own fluctuations (possible communities)
    Returns (n_modes, noise_edge, top eigenvalues).
    """
    rng = np.random.default_rng(rng)
    ev = np.sort(np.linalg.eigvalsh(np.corrcoef(xc)))[::-1]
    T = xc.shape[1]
    edge = 0.0
    for _ in range(n_shuffles):
        xs = np.array([np.roll(x, rng.integers(1, T)) for x in xc])
        edge = max(edge, np.linalg.eigvalsh(np.corrcoef(xs))[-1])
    return int(np.sum(ev > edge)), float(edge), ev[:10].tolist()


def decide(communities, consensus, n_modes, n_cells, min_size, min_coverage=0.5):
    """Which neurons of a recording are analysed.

      whole_population  fewer than two significant modes (no group structure), or no
                        consensus community: the whole population is one group
      communities       consensus communities of at least `min_size` neurons exist, and those are analysed
      excluded          group structure made of communities smaller than `min_size` that
                        together hold at least `min_coverage` of the cells (if they hold
                        less, most cells belong to no community: whole_population).
    Returns (decision, labels of the analysed communities).
    """
    real = {k: communities[k] for k in (consensus or [])}
    if n_modes < 2 or not real:
        return "whole_population", []
    big = [k for k, v in real.items() if len(v) >= min_size]
    if big:
        return "communities", big
    covered = sum(len(v) for v in real.values()) / n_cells
    return ("whole_population" if covered < min_coverage else "excluded"), []


# --------------------------------------------------------------------------
# Consensus clustering (Lancichinetti & Fortunato 2012, Sci. Rep. 2:336)
# --------------------------------------------------------------------------

def _labels(partition, n):
    lab = np.empty(n, dtype=int)
    for k, m in enumerate(partition):
        lab[list(m)] = k
    return lab


def coassignment(G, n, n_runs, resolution=1.0):
    """Fraction of `n_runs` Louvain runs in which each pair of nodes is in the same community."""
    D = np.zeros((n, n))
    for _ in range(n_runs):
        lab = _labels(nx.community.louvain_communities(G, resolution=resolution, weight="weight"), n)
        D += lab[:, None] == lab[None, :]
    return D / n_runs


def consensus_clustering(corr, n_runs=50, resolution=1.0, threshold=0.5, min_consistent=10, max_iter=20):
    """Communities from consensus clustering of repeated Louvain runs.

    1. Louvain is run `n_runs` times on the correlation matrix.
    2. D[i, j] = fraction of runs in which neurons i and j are in the same community.
    3. Entries below `threshold` are set to 0 and Louvain is run `n_runs` times on D.
    4. Steps 2-3 are repeated on the new partitions until all runs agree (D is 0 or 1).
    Louvain uses Python's global `random` module (seed it once per batch).

    Returns ({label: positions}, info). Communities with at least `min_consistent` neurons are
    labelled c_1, c_2, ... (largest first); all other neurons go to "r_0" (not analysed).
    info: consensus (labels of the communities), stability (mean co-assignment of the
    neurons of each community in the first round, 1 = always together), n_iter.
    """
    n = corr.shape[0]
    G = nx.from_numpy_array(corr)
    D0 = D = coassignment(G, n, n_runs, resolution)
    it = 0
    while it < max_iter:
        it += 1
        W = np.where(D >= threshold, D, 0.0)
        np.fill_diagonal(W, 0.0)
        D = coassignment(nx.from_numpy_array(W), n, n_runs, resolution)
        if np.all((D == 0) | (D == 1)):
            break
    lab = _labels(nx.community.louvain_communities(nx.from_numpy_array(np.where(D >= threshold, D, 0.0)),
                                                   resolution=resolution), n)
    groups = sorted((np.flatnonzero(lab == k) for k in np.unique(lab)), key=len, reverse=True)
    communities, rest = {}, []
    for g in groups:
        if len(g) >= min_consistent:
            communities[f"c_{len(communities) + 1}"] = [int(i) for i in g]
        else:
            rest += [int(i) for i in g]
    if rest:
        communities["r_0"] = sorted(rest)
    stability = {k: float(D0[np.ix_(v, v)].mean()) for k, v in communities.items() if k.startswith("c_")}
    return communities, dict(consensus=[k for k in communities if k.startswith("c_")],
                             stability=stability, n_iter=it)


def cohesion(corr, communities):
    """(mean correlation inside the community - mean correlation with all other cells) divided by
    the mean correlation inside, for every community c_*. High: its neurons share fluctuations the
    rest of the population lacks. Near 0: a group whose neurons are as correlated with everybody
    else as with each other (e.g. neurons that belong to no module, grouped by Louvain)."""
    n = corr.shape[0]
    out = {}
    for k, v in communities.items():
        if not k.startswith("c_") or len(v) < 2:
            continue
        v = np.asarray(v)
        rest = np.setdiff1d(np.arange(n), v)
        within = corr[np.ix_(v, v)][np.triu_indices(len(v), 1)].mean()
        between = corr[np.ix_(v, rest)].mean() if len(rest) else 0.0
        out[k] = float((within - between) / within) if within > 0 else 0.0
    return out


def accepted(info, cohes, min_stability=0.8, min_relative_cohesion=0.5):
    """Communities of a consensus clustering that count as real: stable (neurons together in at
    least `min_stability` of the runs on average) and cohesive (at least `min_relative_cohesion`
    times the cohesion of the most cohesive stable community of the recording)."""
    stable = [k for k in info["consensus"] if info["stability"][k] >= min_stability]
    if not stable:
        return []
    top = max(cohes[k] for k in stable)
    return [k for k in stable if top > 0 and cohes[k] >= min_relative_cohesion * top]
