"""Choice of the neurons analysed: valid on each day, and present on all days."""

import numpy as np


def valid_rois(F, noise_percent, threshold_percent):
    """ROIs kept on one session: non-constant traces whose noise level is below threshold.

    Returns sorted ROI indices (as np.where would).
    """
    nonconstant = np.std(F, axis=1) > 0
    below = np.nan_to_num(noise_percent, nan=np.inf) < threshold_percent
    return np.where(nonconstant & below)[0]


def check_tracked_alignment(n_rois_per_session, subject=""):
    """Intersecting ROI indices across days is only valid if ROI i is the same neuron
    on every day (Track2p-aligned sessions). Equal ROI counts are a necessary condition."""
    counts = set(n_rois_per_session)
    if len(counts) != 1:
        raise ValueError(
            f"{subject}: sessions have different numbers of ROIs {sorted(counts)}; "
            "ROI indices cannot be matched across days."
        )


def cells_on_all_days(ids_per_session, order="set"):
    """Indices of ROIs kept on every session.

    order="set": order of Python's set intersection (not ascending; the order used by the
    community files of a run, so keep it fixed within a project). order="sorted": ascending.
    """
    common = set(ids_per_session[0]).intersection(*ids_per_session[1:])
    if order == "set":
        return np.array(list(common))
    if order == "sorted":
        return np.array(sorted(common))
    raise ValueError(f"unknown order: {order}")
