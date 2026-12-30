"""Small synthetic dataset with the same layout as the real data, and a configuration with a small network, to run
the whole code in a few minutes without the data.

    python tools/make_test_data.py            # writes test_data/ and config_test.yaml
    python scripts/01_preprocess_development.py --config config_test.yaml --skip-deconvolution
    python scripts/02_check_adult_data.py --config config_test.yaml
    ...                                       # the other steps, in the order of the README

Developmental part: four subjects, four days each, Suite2p-like folders
(F, Fneu, stat, ops). Neurons belong to three groups driven by shared slow
fluctuations; the shared (global) drive weakens with age, so early days are dominated
by one mode and late days by several. Adult part: two subjects, one plane each,
three segments, with a positions .mat file. The numbers mean nothing biologically.
Step 1 is run with --skip-deconvolution, and the synthetic spikes of each day are used as deconvolved activity
(this script writes them to results_test/ directly).
"""
from pathlib import Path

import numpy as np
import yaml
from scipy.io import savemat

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "test_data"
RES = ROOT / "results_test"
SEGMENT_S = 300          # shorter recordings than the real 1200 s, to run fast

rng = np.random.default_rng(7)


def slow_noise(n, T, fs, tau_s):
    """Ornstein-Uhlenbeck processes, (n, T)."""
    a = np.exp(-1 / (fs * tau_s))
    x = np.zeros((n, T))
    e = rng.standard_normal((n, T)) * np.sqrt(1 - a * a)
    for t in range(1, T):
        x[:, t] = a * x[:, t - 1] + e[:, t]
    return x


def activity(n_cells, T, fs, global_w, group_w, n_groups=3):
    """Spike counts per frame and the group of each cell."""
    groups = rng.integers(0, n_groups, n_cells)
    g = slow_noise(1, T, fs, 2.0)
    m = slow_noise(n_groups, T, fs, 2.0)
    own = slow_noise(n_cells, T, fs, 1.0)
    drive = global_w * g + group_w * m[groups] + 0.8 * own
    rate = 0.05 * np.exp(1.2 * drive)                      # spikes per frame
    return rng.poisson(np.minimum(rate, 2.0)).astype(float), groups


def fluorescence(spk, fs, tau_s=0.4):
    k = np.exp(-np.arange(int(5 * tau_s * fs)) / (tau_s * fs))
    calcium = np.apply_along_axis(lambda s: np.convolve(s, k)[: len(s)], 1, spk)
    return 200 + 50 * calcium + 5 * rng.standard_normal(spk.shape)


def development():
    subjects = {"jm031": [7, 9, 10, 13], "jm032": [8, 9, 10, 13], "jm038": [8, 9, 10, 13], "jm039": [8, 9, 10, 13]}
    fs, n_rois, n_dead = 30, 420, 6
    T = SEGMENT_S * fs + 300
    for s, ages in subjects.items():
        pos = rng.uniform(20, 492, (n_rois, 2))
        for k, age in enumerate(ages):
            p = (age - 7) / 6                                   # 0 at P7 .. 1 at P13
            if (s, age) == ("jm031", 7):                        # one global mode, no groups
                spk, _ = activity(n_rois, T, fs, global_w=1.5, group_w=0.0)
            elif (s, age) == ("jm031", 9):                      # many small groups (~50 cells each)
                spk, _ = activity(n_rois, T, fs, global_w=0.2, group_w=1.2, n_groups=8)
            else:
                spk, _ = activity(n_rois, T, fs, global_w=1.2 * (1 - p) + 0.1, group_w=0.4 + 0.9 * p)
            F = fluorescence(spk, fs)
            Fneu = 100 + 3 * rng.standard_normal(F.shape)
            dead = rng.choice(n_rois, n_dead, replace=False)    # ROIs with constant traces on some day
            F[dead] = 200.0
            spk[dead] = 0.0
            d = OUT / "Majnik_data" / s / f"2024-01-{k + 1:02d}_session" / "suite2p" / "plane0"
            d.mkdir(parents=True, exist_ok=True)
            np.save(d / "F.npy", F.astype(np.float32))
            np.save(d / "Fneu.npy", Fneu.astype(np.float32))
            stat = np.array([dict(ypix=np.array([y - 1, y, y + 1]).astype(int), xpix=np.array([x, x, x]).astype(int))
                             for y, x in pos], dtype=object)
            np.save(d / "stat.npy", stat, allow_pickle=True)
            img = rng.gamma(2, 50, (512, 512))
            np.save(d / "ops.npy", dict(meanImg=img), allow_pickle=True)
            r = RES / "development" / "preprocessed" / s
            r.mkdir(parents=True, exist_ok=True)
            np.save(r / f"P{age}_fspk.npy", spk.astype(np.float32))
    return subjects


def adult():
    fs, n_cells = 22, 260
    T = 3 * SEGMENT_S * fs + 100
    d = OUT / "adult_preprocessed"
    d.mkdir(parents=True, exist_ok=True)
    positions = {}
    for s in ["FRLCAG11", "FFXa15"]:
        spk, _ = activity(n_cells, T, fs, global_w=0.1, group_w=0.5, n_groups=4)
        np.save(d / f"dfspk_Sub_{s}_day_55_plane_0_.npy", spk.astype(np.float32))
        positions[f"{s}_day_55_plane_0"] = rng.uniform(0, 700, (n_cells, 2))
    savemat(d / "Adults_cells_position_snr_0.6.mat", positions)


def phase_diagram():
    """Fake phase-diagram simulations (Fig. 5): one .npz per stable (muE, q, g) with a PIDs array
    (6, 30 source sizes, 5 realizations) that grows near either critical surface. The real files
    are .jld2 (HDF5); .npz is read the same way by devcrit.phase_diagram."""
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from devcrit import phase_diagram as pdg
    d = OUT / "phase_diagram"
    d.mkdir(parents=True, exist_ok=True)
    N, s = 2000, 0.25
    sizes = np.round(np.linspace(1, 49, 30))
    for m in (0.3, 0.5):
        for q in np.linspace(0.02, 0.98, 30):
            for g in np.linspace(1, 10, 40):
                lo, rs = pdg.outlier(g, q, m, N), pdg.bulk_radius(g, q, m, s)
                if max(lo, rs) >= 1:
                    continue                      # unstable points are not simulated
                a1, a2 = 1 / (1 - max(lo, 0) + 0.02), 1 / (1 - rs + 0.02)
                P = np.zeros((6, 30, 5))
                frac = sizes / 49
                P[0] = (0.02 * a1 + 0.01 * a2)[None].T * (1 + frac)[:, None] / 3   # Red
                P[1] = (0.005 * (a1 + a2) * (1 - 0.8 * frac))[:, None]           # Un
                P[2] = (0.002 * a1 + 0.004 * a2 * (1 + 3 * frac))[:, None]       # Syn
                P[5] = P[0] + P[1] + P[2]                                         # MI
                P *= 1 + 0.05 * rng.standard_normal(P.shape)
                name = f"PID_N_{N}_muE_{m / np.sqrt(N):.6f}_sE_{s / np.sqrt(N):.6f}_q_{q:.4f}_g_{-g:.4f}_.npz"
                np.savez(d / name, PIDs=P.astype(np.float32))


def config(subjects):
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    cfg["paths"].update(development_raw="test_data/Majnik_data", adult_fspk="test_data/adult_preprocessed",
                        adult_positions="test_data/adult_preprocessed/Adults_cells_position_snr_0.6.mat",
                        model_sims="results_test/model_sims", phase_diagram_sims="test_data/phase_diagram",
                        results="results_test")
    cfg["development"]["subjects"] = subjects
    cfg["development"]["subject_labels"] = {"jm031": "A", "jm032": "B", "jm038": "C", "jm039": "D"}
    cfg["development"]["deconvolution"]["device"] = "cpu"
    cfg["adult"]["subject_labels"] = {"FRLCAG11": "Dd", "FFXa15": "Ad"}
    cfg["analysis"]["segment_s"] = SEGMENT_S
    cfg["communities"]["n_runs"] = 20
    cfg["measures"]["n_subsets"] = 10
    cfg["figure1"]["rows"][0]["age"] = 8
    cfg["pid"].update(ages=[8, 13], n_subsamples=3, n_source_draws=100, n_shuffles=5)
    cfg["figure2"]["groups"] = [7, 8, 9, 10, 13, "Adult"]
    t = cfg["figure2"]["tests"]
    for q in t:
        for c in t[q]:
            c["a"] = {14: 13}.get(c["a"], c["a"])
    cfg["supplementary_pid"].update(groups=[8, 13, "Adult"], tests=[{"a": 8, "b": 13}, {"a": 13, "b": "Adult"}])
    cfg["figure6"].update(early_age=8, late_age=13, tests=[{"a": "P13", "b": "Adult", "alternative": "less"}])
    # a small network and few repetitions
    cfg["model"]["network"].update(N=600, T=300, transient=50, fov=300)
    cfg["model"]["raster_last_steps"] = 1000
    cfg["model"]["pid"]["n_draws"] = 20
    cfg["supplementary_trajectory"].update(n_networks=2, n_subsets=3)
    cfg["supplementary_trajectory"]["pid"].update(n_subsets=3, n_draws=10)
    cfg["shared_structure"].update(n_sets=5, model_networks=2, model_samples=400, windows_s=[1, 2])
    cfg["supplementary_background"].update(n_networks=2, n_sets=3, n_draws=10, samples=400, fov=300, community_networks=2)
    cfg["supplementary_alternatives"].update(
        n_networks=2, n_sets=3, n_draws=10, fov=300, raster_steps=1000, common_strengths=[0.0, 0.5, 2.0],
        community_tau=[0.0, 10.0], alt_q=[0.3, 0.4], dominant_networks=2, dominant_draws=5, pattern_totals=[0.0, 4.0],
        synergy_networks=1, synergy_draws=5, synergy_K=[20, 100], synergy_a=[0.0, 1.0], synergy_frac=[1.0, 0.2],
        synergy_total=[1.0, 4.0])
    (ROOT / "config_test.yaml").write_text(
        "# Configuration for the synthetic test dataset (tools/make_test_data.py)\n"
        + yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")


if __name__ == "__main__":
    s = development()
    adult()
    phase_diagram()
    config(s)
    print("wrote", OUT, "and config_test.yaml")
