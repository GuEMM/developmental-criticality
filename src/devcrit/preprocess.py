"""From raw fluorescence to dF/F, noise level and deconvolved activity."""

import numpy as np
import pandas as pd


def neuropil_correct(F, Fneu, coefficient=0.8):
    return F - coefficient * Fneu


def baseline_f0(F, timestamps, window_s=20, percentile=8):
    """Running percentile baseline over a time window, robust to gaps in time.

    Note: pandas time-based rolling windows look backward in time (the window
    ends at the current frame).
    """
    index = pd.to_timedelta(timestamps, unit="s")
    df = pd.DataFrame(np.asarray(F).T, index=index)
    f0 = df.rolling(window=f"{window_s}s", min_periods=1).quantile(percentile / 100.0)
    return f0.to_numpy().T


def delta_f_over_f(Fc, F0):
    """dF/F as a fraction (not percent), float32."""
    return np.float32((Fc - F0) / F0)


def noise_level_percent(dff, frame_rate):
    """Standardized noise level nu (Rupprecht et al. 2021), in % dF/F per sqrt(Hz).

    nu = median(|dF/F[t+1] - dF/F[t]|) / sqrt(frame_rate), with dF/F in percent.
    `dff` is a fraction, hence the factor 100.
    """
    return 100.0 * np.nanmedian(np.abs(np.diff(dff, axis=1)), axis=1) / np.sqrt(frame_rate)


def snr_per_roi(F):
    """Lag-one SNR proxy per ROI: 1 - var(diff F) / (2 var F).

    It is a diagnostic only and is not used for selection in the developmental data.
    """
    with np.errstate(invalid="ignore", divide="ignore"):   # constant ROIs give NaN
        return 1.0 - np.var(np.diff(F, axis=1), axis=1) / (2.0 * np.var(F, axis=1))


def deconvolve_suite2p(Fc, frame_rate, tau, baseline="maximin", sig_baseline_frames=10,
                       win_baseline_s=60, batch_size=100, device="cuda"):
    """Suite2p OASIS deconvolution of neuropil-corrected fluorescence."""
    import torch
    from suite2p.extraction import dcnv

    dF = dcnv.preprocess(
        F=Fc,
        baseline=baseline,
        win_baseline=win_baseline_s,
        sig_baseline=sig_baseline_frames,
        fs=frame_rate,
        batch_size=batch_size,
        device=torch.device(device),
    )
    return dcnv.oasis(F=dF, batch_size=batch_size, tau=tau, fs=frame_rate)
