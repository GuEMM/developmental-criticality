"""Model side: saved simulations, and the spectral theory (Supplementary, Eqs. S1 and S2).

Each simulated case is a set of files in one folder (written by network.save_case), one per kind, with the
parameters in the name:
    <kind>_Case_<k>_g_<g>_q_<q>_muE_<muE>_N_<N>_.npy
Kinds: FiringSeries (activity of the recorded neurons, neurons x time), Cltw (exact long-time
covariance of those neurons) and CouplingMatrix (A = (W - I) / tau).
"""

import re
from pathlib import Path

import numpy as np

KINDS = ("FiringSeries", "Cltw", "CouplingMatrix")
_PARAM = {k: re.compile(rf"_{k}_([-+0-9.eE]+?)_") for k in ("g", "q", "muE", "N")}


def simulation_cases(sim_dir):
    """{case number: {"files": {kind: path}, "params": {g, q, muE, N}}}, sorted by case."""
    sim_dir = Path(sim_dir)
    cases = {}
    # newest first: when a case was re-simulated with other parameters, its latest files are used
    for f in sorted(sim_dir.glob("*.npy"), key=lambda x: -x.stat().st_mtime):
        m = re.search(r"Case_(\d+)_", f.name)
        kind = next((k for k in KINDS if k in f.name), None)
        if not m or kind is None:
            continue
        entry = cases.setdefault(int(m.group(1)), {"files": {}, "params": {}})
        entry["files"].setdefault(kind, f)
        for p, rx in _PARAM.items():
            v = rx.search(f.name)
            if v and p not in entry["params"]:
                entry["params"][p] = float(v.group(1))
    return dict(sorted(cases.items()))


def load(case, kind):
    return np.load(case["files"][kind])


def bulk_radius(q, g, muE, N, sigma, f=0.8):
    """Radius r_s of the bulk of the spectrum of W (Eq. S1)."""
    return np.sqrt(q * N * sigma ** 2 + (1 - q) * q * N * muE ** 2 * (f + g ** 2 * (1 - f)))


def outlier(q, g, muE, N, f=0.8):
    """Outlier eigenvalue lambda_out of W (Eq. S2)."""
    return q * N * muE * (f - np.abs(g) * (1 - f))
