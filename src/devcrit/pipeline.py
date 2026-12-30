"""Pipeline steps, shared by the numbered scripts and the notebooks.

  1  preprocessing and cell selection (developmental data)   run_preprocessing
  2  adult data check                                         check_adult_data
  3  functional communities                                   run_communities
  4  correlation and spectral measures                        run_measures
  5  partial information decomposition on data                run_pid

Communities are detected on each recording day of the developmental data and on each adult imaging plane.
"""

import random
from pathlib import Path

import numpy as np
import pandas as pd

from . import coarse, communities as com, io, measures, pid, preprocess, selection

ALL_CELLS = "all"                     # name of the control 'community' made of all cells
POPULATION = "population"             # the whole population analysed as one group (no modules)


# --------------------------------------------------------------------------
# Paths and data access
# --------------------------------------------------------------------------

def results_dir(cfg, *parts):
    p = Path(cfg["paths"]["results"]).joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


def figures_dir(cfg, *parts):
    return results_dir(cfg, "figures", *parts)


def dev_subjects(cfg):
    return {s: list(a) for s, a in sorted(cfg["development"]["subjects"].items())}


def dev_cells(cfg, subject):
    """Cells present on all days (row positions used by every later step)."""
    z = np.load(results_dir(cfg, "development", "selection") / f"{subject}.npz")
    return z["cells_on_all_days"]


def dev_n_frames(cfg):
    return int(round(cfg["analysis"]["segment_s"] * cfg["development"]["frame_rate_hz"]))


def adult_n_frames(cfg):
    return int(round(cfg["analysis"]["segment_s"] * cfg["adult"]["frame_rate_hz"]))


def load_dev_activity(cfg, subject, age):
    """Deconvolved activity of the cells present on all days, first `segment_s` seconds."""
    x = np.load(fspk_file(cfg, subject, age), mmap_mode="r")
    return np.asarray(x[dev_cells(cfg, subject), : dev_n_frames(cfg)])


def fspk_file(cfg, subject, age):
    """Deconvolved activity (all ROIs) of one day: the output of step 1 if it exists, otherwise
    the file dfspk_Sub_<subject>_day_<age>_.npy in paths.development_fspk."""
    f = results_dir(cfg, "development", "preprocessed", subject) / f"P{age}_fspk.npy"
    if f.exists():
        return f
    g = cfg["paths"].get("development_fspk")
    if g is not None and (Path(g) / f"dfspk_Sub_{subject}_day_{age}_.npy").exists():
        return Path(g) / f"dfspk_Sub_{subject}_day_{age}_.npy"
    raise FileNotFoundError(f"no deconvolved activity for {subject} P{age}: expected "
                            f"{Path(g) / f'dfspk_Sub_{subject}_day_{age}_.npy' if g else 'paths.development_fspk'}. "
                            "Put the dfspk_ files there or set paths.development_fspk.")


def adult_recordings(cfg):
    return io.adult_recordings(cfg["paths"]["adult_fspk"])


def adult_tag(rec):
    return f"{rec['subject']}_plane{rec['plane']}"


def adult_segments(cfg, rec):
    """Consecutive segments of `segment_s` seconds of one adult recording (the whole recording if it is shorter)."""
    x = np.load(rec["path"])
    return coarse.segments(x, adult_n_frames(cfg)) or [x]


# --------------------------------------------------------------------------
# Step 1 - developmental preprocessing and cell selection
# --------------------------------------------------------------------------

def preprocess_session(session_dir, cfg, out_prefix, skip_deconvolution=False, overwrite=False):
    """dF/F, noise level, deconvolution of one recording day; returns (noise, kept ids, diagnostics)."""
    dev = cfg["development"]
    fs = dev["frame_rate_hz"]
    F, Fneu = io.load_traces(session_dir)
    Fc = preprocess.neuropil_correct(F, Fneu, dev["neuropil_coefficient"])
    t = np.arange(F.shape[1]) / fs                     # uniform time axis at the nominal rate
    F0 = preprocess.baseline_f0(Fc, t, dev["baseline_f0"]["window_s"], dev["baseline_f0"]["percentile"])
    dff = preprocess.delta_f_over_f(Fc, F0)
    noise = preprocess.noise_level_percent(dff, fs)
    kept = selection.valid_rois(F, noise, dev["noise_threshold_percent"])

    if overwrite or not Path(f"{out_prefix}_dff.npy").exists():
        np.save(f"{out_prefix}_dff.npy", dff)
    if not skip_deconvolution and (overwrite or not Path(f"{out_prefix}_fspk.npy").exists()):
        d = dev["deconvolution"]
        fspk = preprocess.deconvolve_suite2p(
            Fc, fs, dev["indicator_tau_s"][dev["indicator"]], baseline=d["baseline"],
            sig_baseline_frames=d["sig_baseline_frames"], win_baseline_s=d["win_baseline_s"],
            batch_size=d["batch_size"], device=d["device"])
        np.save(f"{out_prefix}_fspk.npy", fspk)

    ts = io.load_timestamps(session_dir)
    diag = dict(
        n_rois=F.shape[0], n_frames=F.shape[1], duration_s=F.shape[1] / fs,
        measured_frame_rate_hz=1.0 / np.median(np.diff(ts)) if ts is not None and len(ts) > 1 else np.nan,
        n_zero_variance=int(np.sum(np.std(F, axis=1) == 0)), n_kept=len(kept),
        noise_median_percent=float(np.nanmedian(noise)),
        n_kept_if_threshold_10=int(len(selection.valid_rois(F, noise, 10.0))),
        snr_median=float(np.nanmedian(preprocess.snr_per_roi(F))),
    )
    return noise, kept, diag


def run_preprocessing(cfg, subjects=None, skip_deconvolution=False, overwrite=False, log=print):
    """Step 1 for the given subjects; writes preprocessed/, selection/<subject>.npz and summary.csv."""
    raw = Path(cfg["paths"]["development_raw"])
    sel_dir = results_dir(cfg, "development", "selection")
    subjects = subjects or list(dev_subjects(cfg))
    rows = []
    for s in subjects:
        ages = dev_subjects(cfg)[s]
        sessions = io.sessions_by_age(raw / s, ages)
        out = results_dir(cfg, "development", "preprocessed", s)
        ids, noises, n_rois, srows = [], [], [], []
        for age, sdir in sessions.items():
            log(f"step 1: {s} P{age}")
            noise, kept, diag = preprocess_session(sdir, cfg, out / f"P{age}", skip_deconvolution, overwrite)
            ids.append(kept)
            noises.append(noise)
            n_rois.append(diag["n_rois"])
            srows.append(dict(subject=s, age=age, session=sdir.name, **diag))
        selection.check_tracked_alignment(n_rois, s)
        common = selection.cells_on_all_days(ids, order=cfg["development"].get("cell_order", "set"))
        for r in srows:
            r["n_on_all_days"] = len(common)
        rows += srows
        np.savez(sel_dir / f"{s}.npz", ages=np.array(ages), cells_on_all_days=common,
                 cell_order=cfg["development"].get("cell_order", "set"),
                 **{f"kept_P{a}": i for a, i in zip(ages, ids)},
                 **{f"noise_percent_P{a}": n for a, n in zip(ages, noises)})
        log(f"step 1: {s}: {len(common)} cells on all {len(ages)} days")
    summary = pd.DataFrame(rows)
    f = sel_dir / "summary.csv"
    if f.exists():
        old = pd.read_csv(f)
        summary = pd.concat([old[~old["subject"].isin(subjects)], summary], ignore_index=True)
    summary = summary.sort_values(["subject", "age"]).reset_index(drop=True)
    summary.to_csv(f, index=False)
    return summary


def read_selected_cells(path):
    """Kept ROI ids per subject and day from Selected_data_Majnik.m (fields ASub_Age, SubID,
    AllCellsID). Returns {subject: (ages, [ids of day 1, ids of day 2, ...])}."""
    from scipy.io import loadmat
    path = Path(path)
    if not path.exists() and Path(str(path) + ".mat").exists():
        path = Path(str(path) + ".mat")                     # savemat may have appended .mat
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Put Selected_data_Majnik.m there, or set "
                                "paths.selected_cells in the configuration file to where it is.")
    data = loadmat(path)
    sub_ids = [str(x).strip() for x in data["SubID"]]
    ages, cell_ids = data["ASub_Age"][0], data["AllCellsID"][0]
    out = {}
    for i, sub in enumerate(sub_ids):
        days = cell_ids[i][0] if len(cell_ids[i]) == 1 else cell_ids[i]
        ids = [np.ravel(d[0] if len(d) == 1 else d).astype(int) for d in days]
        out[sub] = ([int(a) for a in np.ravel(ages[i])], ids)
    return out


def select_from_files(cfg, subjects=None, log=print):
    """Step 1 from the preprocessed files (no raw data): cells kept on each day from
    Selected_data_Majnik.m, cells present on all days, and the dfspk_ files as deconvolved
    activity (read in place, not copied)."""
    sel = read_selected_cells(cfg["paths"]["selected_cells"])
    sel_dir = results_dir(cfg, "development", "selection")
    rows = []
    for s in subjects or list(dev_subjects(cfg)):
        if s not in sel:
            raise KeyError(f"{s} not in {cfg['paths']['selected_cells']}")
        ages, ids = sel[s]
        if ages != dev_subjects(cfg)[s]:
            raise ValueError(f"{s}: ages in the selection file {ages} differ from config {dev_subjects(cfg)[s]}")
        common = selection.cells_on_all_days(ids, order=cfg["development"].get("cell_order", "set"))
        for a, kept in zip(ages, ids):
            x = np.load(fspk_file(cfg, s, a), mmap_mode="r")
            if kept.max() >= x.shape[0]:
                raise ValueError(f"{s} P{a}: kept ROI ids exceed the {x.shape[0]} rows of the dfspk file")
            rows.append(dict(subject=s, age=a, source=fspk_file(cfg, s, a).name, n_rois=x.shape[0],
                             n_frames=x.shape[1], duration_s=x.shape[1] / cfg["development"]["frame_rate_hz"],
                             n_kept=len(kept), n_on_all_days=len(common),
                             enough_frames=bool(x.shape[1] >= dev_n_frames(cfg))))
        np.savez(sel_dir / f"{s}.npz", ages=np.array(ages), cells_on_all_days=common,
                 cell_order=cfg["development"].get("cell_order", "set"), source="Selected_data_Majnik.m",
                 **{f"kept_P{a}": i for a, i in zip(ages, ids)})
        log(f"step 1 (from dfspk files): {s}: {len(common)} cells on all {len(ages)} days")
    summary = pd.DataFrame(rows).sort_values(["subject", "age"]).reset_index(drop=True)
    summary.to_csv(sel_dir / "summary.csv", index=False)
    return summary


# --------------------------------------------------------------------------
# Step 2 - adult data: cell selection from the public dataset, and check
# --------------------------------------------------------------------------

def _adult_subject_name(folder):
    """Subject name from a dataset folder name: the date and what follows it removed, then the
    underscores (F_RL_CAG11_2025_06_05 -> FRLCAG11)."""
    import re
    return re.sub(r"_\d{4}_\d{2}_\d{2}.*$", "", folder).replace("_", "")


def preprocess_adult(cfg, overwrite=False, log=print):
    """Adult cell selection from the public dataset (Pachitariu et al. 2026,
    doi:10.25378/janelia.27854448). paths.adult_raw holds one folder per subject with the files of
    the dataset: sp.npy (deconvolved activity, cells x frames), snr.npy, iplane.npy (imaging plane
    of each cell), xpos.npy and ypos.npy. For every subject and plane, keeps the cells with
    snr > adult.snr_threshold and writes
      paths.adult_fspk/dfspk_Sub_<subject>_day_55_plane_<plane>_.npy   (selected cells x frames)
      paths.adult_positions                                            ((x, y) of the selected cells,
                                                                        key <subject>_day_55_plane_<plane>)
    ("day_55" only marks the adult recordings in the file names.) Existing files are kept unless
    overwrite. Returns a table with the number of cells per subject and plane."""
    from scipy.io import loadmat, savemat
    raw = Path(cfg["paths"]["adult_raw"])
    out_dir = Path(cfg["paths"]["adult_fspk"])
    pos_file = Path(cfg["paths"]["adult_positions"])
    thr = cfg["adult"]["snr_threshold"]
    out_dir.mkdir(parents=True, exist_ok=True)
    pos_file.parent.mkdir(parents=True, exist_ok=True)
    positions = {}
    if pos_file.exists() and not overwrite:
        positions = {k: v for k, v in loadmat(pos_file).items() if not k.startswith("__")}
    rows = []
    for folder in sorted(f for f in raw.iterdir() if (f / "sp.npy").exists()):
        name = _adult_subject_name(folder.name)
        plane_of = np.load(folder / "iplane.npy")
        snr = np.load(folder / "snr.npy")
        sp = np.load(folder / "sp.npy", mmap_mode="r")             # large: rows read when needed
        x, y = np.load(folder / "xpos.npy"), np.load(folder / "ypos.npy")
        for plane in np.unique(plane_of):
            cells = np.where(plane_of == plane)[0]
            keep = cells[snr[cells] > thr]
            key = f"{name}_day_55_plane_{int(plane)}"
            f = out_dir / f"dfspk_Sub_{key}_.npy"
            if overwrite or not f.exists():
                np.save(f, np.asarray(sp[keep]))
            positions[key] = np.vstack([x[keep], y[keep]]).T
            rows.append(dict(folder=folder.name, subject=name, plane=int(plane), rois=len(cells),
                             cells_selected=len(keep), frames=sp.shape[1], file=f.name))
        log(f"{folder.name} -> {name}: {len(np.unique(plane_of))} planes")
    savemat(pos_file, positions)
    df = pd.DataFrame(rows)
    out = results_dir(cfg, "adult") / "selection.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    log(f"selection: {out}; positions: {pos_file}")
    return df


def check_adult_data(cfg):
    """Adult recordings: cells, duration, number of segments, positions found."""
    fs = cfg["adult"]["frame_rate_hz"]
    rows = []
    for rec in adult_recordings(cfg):
        x = np.load(rec["path"], mmap_mode="r")
        try:
            n_pos = len(io.load_adult_positions(cfg["paths"]["adult_positions"], rec["subject"],
                                                rec["plane"], rec["day"]))
        except (KeyError, FileNotFoundError):
            n_pos = np.nan
        rows.append(dict(subject=rec["subject"], label=cfg["adult"]["subject_labels"].get(rec["subject"]),
                         plane=rec["plane"], n_cells=x.shape[0], duration_s=x.shape[1] / fs,
                         n_segments=x.shape[1] // adult_n_frames(cfg), n_positions=n_pos,
                         positions_match=bool(n_pos == x.shape[0])))
    df = pd.DataFrame(rows)
    df.to_csv(results_dir(cfg, "adult") / "recordings.csv", index=False)
    return df


# --------------------------------------------------------------------------
# Step 3 - functional communities
# --------------------------------------------------------------------------

def community_file(cfg, subject, age=None, plane=None):
    """File of the communities of a developmental day (age) or of an adult plane."""
    if age is None:
        return results_dir(cfg, "communities", "adult") / f"{subject}_plane{plane}.json"
    return results_dir(cfg, "communities", "per_day") / f"{subject}_P{age}.json"


def load_communities(cfg, subject, age=None, plane=None):
    return com.load(community_file(cfg, subject, age, plane))


def _detect(cfg, x, fs):
    """Communities of one recording and the record saved with them: accepted communities (`consensus`), their
    stability and cohesion, the number of modes above the noise level, and which neurons are analysed."""
    C, a = cfg["communities"], cfg["analysis"]
    _, corr, xc = coarse.long_time_covariance(x, fs, a["window_s"])
    cc, st = C["consensus_clustering"], C["structure"]
    # Louvain's modularity is defined for non-negative weights: negative correlations are set to 0
    c, info = com.consensus_clustering(np.clip(corr, 0, None), C["n_runs"], C["resolution"], cc["threshold"],
                                       C["min_consistent"])
    coh = com.cohesion(corr, c)
    ok = com.accepted(info, coh, cc["min_stability"], cc["min_relative_cohesion"])
    rejected = [k for k in info["consensus"] if k not in ok]
    n_modes, edge, top = com.significant_modes(xc, st["n_shuffles"], st["seed"])
    dec, groups = com.decide(c, ok, n_modes, corr.shape[0], a["min_community_size"], st["min_coverage"])
    return c, dict(n_cells=int(corr.shape[0]), sizes=[len(v) for v in c.values()], consensus=ok, rejected=rejected,
                   stability=info["stability"], cohesion=coh, n_iter=info["n_iter"], n_modes=n_modes,
                   noise_edge=edge, top_eigenvalues=top, decision=dec, groups=groups)


def _log_detection(name, info):
    what = {"communities": "analysed: " + ", ".join(info["groups"]),
            "whole_population": "analysed: whole population as one group",
            "excluded": "excluded (only small communities)"}[info["decision"]]
    no = f"  not accepted (unstable or not cohesive): {', '.join(info['rejected'])}" if info["rejected"] else ""
    return f"communities: {name}  sizes {info['sizes']}{no}  | modes {info['n_modes']} -> {what}"


def decision(cfg, crec):
    """(decision, analysed community labels) of one stored detection, computed with the current thresholds
    (analysis.min_community_size, communities.structure.min_coverage), so changing them needs no new
    detection. See communities.decide."""
    return com.decide(crec["communities"], crec["consensus"], crec["n_modes"], crec["n_cells"],
                      cfg["analysis"]["min_community_size"], cfg["communities"]["structure"]["min_coverage"])


def analysed(cfg, crec):
    """Groups of neurons analysed for one stored detection, {name: positions}: the large accepted communities,
    the whole population as one group, or nothing (excluded)."""
    dec, groups = decision(cfg, crec)
    if dec == "communities":
        return {k: crec["communities"][k] for k in groups}
    return {POPULATION: list(range(crec["n_cells"]))} if dec == "whole_population" else {}


def run_communities(cfg, overwrite=False, log=print):
    """Detect communities for every developmental day and every adult plane. If any file of a dataset is
    missing the whole dataset is detected again, because Louvain uses Python's global random numbers with one
    seed per dataset. Returns (and saves) one row per recording."""
    seed = cfg["communities"]["seed"]
    days = [(s, a) for s, ages in dev_subjects(cfg).items() for a in sorted(ages)]
    if overwrite or not all(community_file(cfg, s, a).exists() for s, a in days):
        random.seed(seed)
        for s, age in days:
            c, info = _detect(cfg, load_dev_activity(cfg, s, age), cfg["development"]["frame_rate_hz"])
            com.save(community_file(cfg, s, age), subject=s, age=int(age), communities=c, **info)
            log(_log_detection(f"{s} P{age}", info))
    recs = adult_recordings(cfg)
    if overwrite or not all(community_file(cfg, r["subject"], plane=r["plane"]).exists() for r in recs):
        random.seed(seed)
        for rec in recs:
            c, info = _detect(cfg, np.load(rec["path"]), cfg["adult"]["frame_rate_hz"])
            com.save(community_file(cfg, rec["subject"], plane=rec["plane"]), subject=rec["subject"],
                     plane=rec["plane"], age="Adult", communities=c, **info)
            log(_log_detection(adult_tag(rec), info))

    items = [(s, str(a), 0, load_communities(cfg, s, a)) for s, a in days]
    items += [(r["subject"], "Adult", r["plane"], load_communities(cfg, r["subject"], plane=r["plane"])) for r in recs]
    table = pd.DataFrame([dict(subject=s, group=g, plane=p, n_cells=r["n_cells"], sizes=r["sizes"],
                               n_modes=r["n_modes"], decision=decision(cfg, r)[0], n_analysed=len(analysed(cfg, r)))
                          for s, g, p, r in items])
    table.to_csv(results_dir(cfg, "communities") / "summary_per_day.csv", index=False)
    return table


# --------------------------------------------------------------------------
# Step 4 - correlation and spectral measures (Figs. 1-2)
# --------------------------------------------------------------------------

def measures_files(cfg):
    d = results_dir(cfg, "measures")
    return d / "measures_per_day.csv", d / "spectra_per_day.npz"


def _groups_to_measure(cfg, crec):
    """Analysed groups of one recording, plus the control made of all cells."""
    g = analysed(cfg, crec)
    if crec["n_cells"] >= cfg["analysis"]["n_neurons"]:
        g[ALL_CELLS] = list(range(crec["n_cells"]))
    return g


def run_measures(cfg, overwrite=False, log=print):
    """Measures of every analysed group (and the all-cells control), for every subject and day and every adult
    plane. Writes one CSV (one row per group) and one NPZ (spectra, IPR and correlation histograms, indexed by
    the row of the CSV)."""
    a, M = cfg["analysis"], cfg["measures"]
    csv, npz = measures_files(cfg)
    if csv.exists() and npz.exists() and not overwrite:
        log(f"measures: up to date ({csv.name})")
        return load_measures(cfg)[0]
    rng = np.random.default_rng(M["seed"])
    noise_rng = np.random.default_rng([M["seed"], 1])      # own stream: the sets do not depend on the shifts
    bins = {k: np.linspace(*cfg["figure1"][f"hist_bins_{k}"]) for k in ("development", "adult")}
    rows, arrays = [], {}

    def add(segments, crec, fs, kind, **meta):
        for name, ci in _groups_to_measure(cfg, crec).items():
            m = measures.community_measures(segments, ci, a["n_neurons"], M["n_subsets"], fs, a["window_s"], rng,
                                            M["noise_shuffles"], noise_rng)
            i = len(rows)
            for k in ("eigvals", "ipr", "null_eigvals"):
                arrays[f"{k}_{i}"] = m[k]
            arrays[f"corr_hist_fig_{i}"] = np.histogram(m["pair_corr"], bins=bins[kind])[0]
            rows.append(dict(meta, community=name, n_cells=len(ci), **{q: v for q, v in m.items() if np.isscalar(v)}))

    dev = dev_subjects(cfg)
    for age in sorted({x for ages in dev.values() for x in ages}):
        for s in (s for s, ages in dev.items() if age in ages):
            add([load_dev_activity(cfg, s, age)], load_communities(cfg, s, age), cfg["development"]["frame_rate_hz"],
                "development", group=str(age), subject=s, label=cfg["development"]["subject_labels"][s], plane=0)
            log(f"measures: {s} P{age}")
    for rec in adult_recordings(cfg):
        s, plane = rec["subject"], rec["plane"]
        add(adult_segments(cfg, rec), load_communities(cfg, s, plane=plane), cfg["adult"]["frame_rate_hz"], "adult",
            group="Adult", subject=s, label=cfg["adult"]["subject_labels"][s], plane=plane)
        log(f"measures: {adult_tag(rec)}")

    df = pd.DataFrame(rows)
    df.to_csv(csv, index=False)
    np.savez_compressed(npz, fig_bins_development=bins["development"], fig_bins_adult=bins["adult"], **arrays)
    return df


def load_measures(cfg):
    csv, npz = measures_files(cfg)
    return pd.read_csv(csv, dtype={"group": str}), np.load(npz)


# --------------------------------------------------------------------------
# Step 5 - partial information decomposition on data (Fig. 6)
# --------------------------------------------------------------------------

def pid_file(cfg, S):
    return results_dir(cfg, "pid") / f"pid_per_day_S{S}.csv"


def run_pid(cfg, source_sizes=None, overwrite=False, log=print):
    """PID of every analysed group, for the days in pid.ages ("all": every day) and the adult planes.
    Incremental: recordings already in the output file are kept and only the missing ones are computed. The file
    is written after each recording, so a long run can be resumed."""
    a, P = cfg["analysis"], cfg["pid"]
    kw = dict(n_sample=a["n_neurons"], n_source_draws=P["n_source_draws"], n_subsamples=P["n_subsamples"],
              V=P["n_shuffles"], seed=P["seed"])
    items = [dict(group=str(age), subject=s, label=cfg["development"]["subject_labels"][s], plane=0)
             for s, ages in dev_subjects(cfg).items() for age in ages if P["ages"] == "all" or age in P["ages"]]
    paths = {}
    for rec in adult_recordings(cfg):
        items.append(dict(group="Adult", subject=rec["subject"], label=cfg["adult"]["subject_labels"][rec["subject"]],
                          plane=rec["plane"]))
        paths[rec["subject"], rec["plane"]] = rec
    for S in source_sizes or P["source_sizes"]:
        out = pid_file(cfg, S)
        parts = [pd.read_csv(out, dtype={"group": str})] if out.exists() and not overwrite else []
        done = set(zip(parts[0].group, parts[0].subject, parts[0].plane)) if parts else set()
        for it in items:
            s, plane = it["subject"], it["plane"]
            if (it["group"], s, plane) in done:
                continue
            adult = it["group"] == "Adult"
            crec = load_communities(cfg, s, plane=plane) if adult else load_communities(cfg, s, it["group"])
            groups = analysed(cfg, crec)
            if groups:
                segs = adult_segments(cfg, paths[s, plane]) if adult else [load_dev_activity(cfg, s, it["group"])]
                fs = cfg["adult" if adult else "development"]["frame_rate_hz"]
                new = []
                for name, ci in groups.items():
                    per = [pid.summarize(pid.run_full_analysis(coarse.coarse_grain(g[ci], fs, a["window_s"]), S=S, **kw))
                           for g in segs]                                   # adults: mean over segments
                    new.append(dict(it, community=name, n_cells=len(ci), source_size=S, n_segments=len(segs),
                                    **pd.DataFrame(per).mean().to_dict()))
                parts.append(pd.DataFrame(new))
                pd.concat(parts, ignore_index=True).to_csv(out, index=False)
            log(f"pid S{S}: {adult_tag(it) if adult else s + ' P' + it['group']}" + ("" if groups else " (excluded)"))


def load_pid(cfg, S):
    return pd.read_csv(pid_file(cfg, S), dtype={"group": str})
