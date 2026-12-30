"""Readers for the raw datasets (Suite2p output organized by subject and session)."""

import re
from pathlib import Path

import numpy as np


# --------------------------------------------------------------------------
# Developmental dataset (Majnik et al., Track2p)
# --------------------------------------------------------------------------

def session_dirs(subject_dir):
    """Session folders of one subject, sorted by name (chronological in this dataset)."""
    subject_dir = Path(subject_dir)
    dirs = [p for p in subject_dir.iterdir() if p.is_dir() and ".ipynb" not in p.name]
    return sorted(dirs)


def sessions_by_age(subject_dir, ages):
    """Map each postnatal age to its session folder.

    The dataset does not encode the age in folder names, so sessions are sorted
    and matched one to one with the ages listed in the configuration.
    """
    dirs = session_dirs(subject_dir)
    if len(dirs) != len(ages):
        raise ValueError(
            f"{subject_dir.name}: {len(dirs)} session folders but {len(ages)} ages in config"
        )
    return dict(zip(ages, dirs))


def _plane0(session_dir):
    return Path(session_dir) / "suite2p" / "plane0"


def load_traces(session_dir):
    """Raw fluorescence F and neuropil Fneu, each (n_rois, n_frames)."""
    p = _plane0(session_dir)
    return np.load(p / "F.npy"), np.load(p / "Fneu.npy")


def load_mean_image(session_dir):
    ops = np.load(_plane0(session_dir) / "ops.npy", allow_pickle=True).item()
    return ops["meanImg"]


def load_centroids(session_dir, roi_ids=None):
    """(y, x) centroid of each ROI, shape (n, 2). All ROIs if roi_ids is None."""
    stat = np.load(_plane0(session_dir) / "stat.npy", allow_pickle=True)
    ids = range(len(stat)) if roi_ids is None else roi_ids
    return np.array([[stat[i]["ypix"].mean(), stat[i]["xpix"].mean()] for i in ids])


def load_timestamps(session_dir):
    """Frame timestamps in seconds, or None if the file is absent."""
    f = Path(session_dir) / "move_deve" / "tstamps.npy"
    return np.load(f) if f.exists() else None


# --------------------------------------------------------------------------
# Adult dataset (Pachitariu et al.), already deconvolved and selected
# --------------------------------------------------------------------------

_ADULT_PATTERN = re.compile(r"dfspk_Sub_(?P<subject>[^_]+)_day_(?P<day>\d+)_plane_(?P<plane>\d+)")


def adult_recordings(fspk_dir):
    """Adult recordings found in `fspk_dir`, one per subject and imaging plane.

    Files are named dfspk_Sub_<subject>_day_<day>_plane_<plane>_*.npy (one row per
    selected cell). Sorted by subject and plane.
    """
    recs = []
    for f in Path(fspk_dir).glob("dfspk_Sub_*.npy"):
        m = _ADULT_PATTERN.match(f.name)
        if m:
            recs.append(dict(subject=m["subject"], day=m["day"], plane=int(m["plane"]), path=f))
    return sorted(recs, key=lambda r: (r["subject"], str(r["plane"])))


def load_adult_positions(positions_file, subject, plane, day="55"):
    """(y, x) positions of the selected cells of one adult recording, (n_cells, 2), as the
    developmental centroids. The file stores (x, y) (vstack([xpos, ypos]).T, step 2)."""
    from scipy.io import loadmat
    return loadmat(positions_file)[f"{subject}_day_{day}_plane_{plane}"][:, ::-1]
