"""Temporal coarse-graining and long-time covariance (Methods)."""

import numpy as np


def coarse_grain(x, frame_rate, window_s=1.0):
    """Sum activity over non-overlapping windows of `window_s` seconds.

    x: (n_neurons, n_frames), sampled uniformly at `frame_rate`.
    Returns (n_neurons, n_windows). Frames beyond the last full window are dropped.
    The scaling 1 / (frame_rate * sqrt(window_s)) is the one used in this
    analysis; it does not affect correlations or PID (scale invariant).
    """
    x = np.asarray(x)
    w = int(np.round(frame_rate * window_s))
    n_windows = x.shape[1] // w
    xw = x[:, : n_windows * w].reshape(x.shape[0], n_windows, w)
    return xw.sum(axis=2) / (frame_rate * np.sqrt(window_s))


def long_time_covariance(x, frame_rate, window_s=1.0, min_windows=30):
    """Covariance and correlation of coarse-grained activity, plus the coarse series.

    For uniformly sampled data.
    """
    xc = coarse_grain(x, frame_rate, window_s)
    n = xc.shape[1]
    if n <= min_windows:
        raise ValueError(f"only {n} coarse-grained samples; correlations are unreliable")
    if n <= 100:
        import warnings
        warnings.warn(f"few coarse-grained samples ({n}); 30 < n <= 100", stacklevel=2)
    return np.cov(xc), np.corrcoef(xc), xc


def segments(x, n_frames_per_segment):
    """Split (n, T) into consecutive (n, n_frames_per_segment) blocks (remainder dropped)."""
    k = x.shape[1] // n_frames_per_segment
    return [x[:, i * n_frames_per_segment:(i + 1) * n_frames_per_segment] for i in range(k)]
