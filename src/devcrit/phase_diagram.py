"""Phase diagram of the model: critical surfaces (Fig. 4) and PID across the (g, q) plane (Fig. 5).

Units: m = muE * sqrt(N) and s = sigma * sqrt(N), as in the figures. With them (Supplementary, Eqs. S1 and S2):

    outlier   lambda_out = q m sqrt(N) (f - g (1 - f))           Type-I surface: lambda_out = 1
    bulk      r_s^2      = q s^2 + q (1 - q) m^2 (f + g^2 (1 - f))  Type-II surface: r_s = 1

The network is stable when both are below 1. Every curve and surface below is one of these two
equations solved for g, q or m.
"""

from pathlib import Path

import numpy as np
import pandas as pd

PID_INDEX = {"Red": 0, "Un": 1, "Syn": 2, "MI": 5}     # rows of the PIDs array of the simulations


# --------------------------------------------------------------------------
# Theory
# --------------------------------------------------------------------------

def outlier(g, q, m, N=2000, f=0.8):
    return q * m * np.sqrt(N) * (f - np.abs(g) * (1 - f))


def bulk_radius(g, q, m, s=0.05, f=0.8):
    return np.sqrt(q * s ** 2 + q * (1 - q) * m ** 2 * (f + g ** 2 * (1 - f)))


def stability(g, q, m, N=2000, s=0.05, f=0.8):
    """max(outlier, bulk radius): the network is stable below 1."""
    return np.maximum(outlier(g, q, m, N, f), bulk_radius(g, q, m, s, f))


def g_type1(q, m, N=2000, f=0.8):
    """g on the Type-I surface (outlier = 1)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return (f - 1 / (N ** 0.5 * q * m)) / (1 - f)


def q_type1(g, m, N=2000, f=0.8):
    """q on the Type-I line at fixed g and m (the solid curves)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return 1 / (N ** 0.5 * m * (f - np.abs(g) * (1 - f)))


def m_type1(q, g, N=2000, f=0.8):
    """m on the Type-I line at fixed g (Fig. 4a, inset P8)."""
    return q_type1(g, q, N, f)            # same expression, q and m exchange roles


def g_type2(q, m, s=0.05, f=0.8):
    """g on the Type-II surface (bulk radius = 1); NaN where it does not exist."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.sqrt(((1 - q * s ** 2) / (q * (1 - q) * m ** 2) - f) / (1 - f))


def m_type2(q, g, s=0.05, f=0.8):
    """m on the Type-II line at fixed g (Fig. 4a, inset P30)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.sqrt((1 - q * s ** 2) / (q * (1 - q) * (f + g ** 2 * (1 - f))))


# --------------------------------------------------------------------------
# Simulations of the phase diagram (Fig. 5): one file per (muE, q, g)
# --------------------------------------------------------------------------

def _params(name):
    """(muE, q, g) from a file name such as <...>_muE_<muE>_<...>_q_<q>_g_<g>_.jld2: the value after
    each key, or tokens 4, 8 and 10 if the keys are not there."""
    t = Path(name).name.split("_")
    try:
        return tuple(float(t[t.index(k) + 1]) for k in ("muE", "q", "g"))
    except (ValueError, IndexError):
        return float(t[4]), float(t[8]), float(t[10])


def _read_pids(path):
    """PIDs array of one simulation, shape (6, number of source sizes, realizations)."""
    path = Path(path)
    if path.suffix == ".npz":                      # synthetic test data
        return np.load(path)["PIDs"].astype(np.float32)
    import h5py                                    # .jld2 files are HDF5
    with h5py.File(path, "r") as fh:
        return np.float32(fh["PIDs"])


def read_simulations(folder, n_sub=100, N=2000, progress=None):
    """Long table: one row per file and source size S, with the mean (and std over realizations)
    of MI, Red, Un and Syn. Source sizes: round(linspace(1, n_sub/2 - 1, number of sizes))."""
    files = sorted(p for p in Path(folder).iterdir() if p.suffix in (".jld2", ".npz"))
    if not files:
        raise FileNotFoundError(f"no .jld2 files in {folder}")
    rows = []
    for k, p in enumerate(files):
        muE, q, g = _params(p.name)
        P = _read_pids(p)
        sizes = np.round(np.linspace(1, n_sub // 2 - 1, P.shape[1])).astype(int)
        mean, std = P.mean(-1), P.std(-1)
        for j, S in enumerate(sizes):
            r = dict(muE=muE, muE_sqrtN=round(muE * np.sqrt(N), 3), q=q, g=abs(g), S=int(S))
            for atom, i in PID_INDEX.items():
                r[atom], r[f"{atom}_std"] = mean[i, j], std[i, j]
            rows.append(r)
        if progress and (k + 1) % 500 == 0:
            progress(k + 1, len(files))
    return pd.DataFrame(rows)


def table_file(cfg):
    return Path(cfg["paths"]["results"]) / "phase_diagram" / "pid_phase_diagram.csv"


def table(cfg, overwrite=False, log=print):
    """The table of read_simulations, cached in results/phase_diagram/pid_phase_diagram.csv
    (reading the ~7000 files takes a few minutes; afterwards the figures read the CSV)."""
    P = cfg["phase_diagram"]
    out = table_file(cfg)
    if out.exists() and not overwrite:
        return pd.read_csv(out)
    log(f"reading {cfg['paths']['phase_diagram_sims']} ...")
    df = read_simulations(cfg["paths"]["phase_diagram_sims"], P["n_sub"], P["N"],
                          progress=lambda k, n: log(f"  {k}/{n} files"))
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    log(f"saved {out} ({len(df)} rows)")
    return df


def select_muE(df, m):
    """Rows of the muE*sqrt(N) closest to m."""
    vals = np.unique(df.muE_sqrtN)
    v = vals[np.argmin(np.abs(vals - m))]
    return df[df.muE_sqrtN == v], float(v)
