"""Figure 1 subplots: one recording per row (e.g. P7, P13 and an adult plane).

For each recording, five separate figures:
  raster  z-scored deconvolved activity (raster_activity) ordered by community, with the fraction of active frames (rho_f)
  fov     field of view with the neurons of each community
  hist    distribution of pairwise correlations of each community
  eigvals eigenvalue spectrum of the correlation matrix of each community
  ipr     IPR of each eigenvector against its eigenvalue, with the synchrony index
Statistics come from step 4 (averages over random subsets of 100 neurons).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter1d

from . import plotting, io, pipeline

CM = 1 / 2.54
FS = 12  # font size of the Fig. 1 panels


def _ax_style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=FS)


def recording(cfg, subject, age=None, plane=0, n_colors=None):
    """Everything Fig. 1 needs for one recording, as a dict."""
    r = _recording(cfg, subject, age, plane)
    r["n_colors"] = n_colors
    r["base_colors"] = _base_colors(r, cfg)
    r["decision"] = pipeline.decision(cfg, r["communities"])[0]
    return r


def _recording(cfg, subject, age, plane):
    a = cfg["analysis"]
    if age is None:                                            # adult plane
        recs = pipeline.adult_recordings(cfg)
        rec = next((r for r in recs if r["subject"] == subject and r["plane"] == plane), None)
        if rec is None:
            raise FileNotFoundError(
                f"no adult recording {subject} plane {plane} in {cfg['paths']['adult_fspk']} (files named "
                f"dfspk_Sub_<subject>_day_55_plane_<p>_*.npy). Found: "
                + (", ".join(pipeline.adult_tag(r) for r in recs) or "none") + ". Check paths.adult_fspk.")
        fs = cfg["adult"]["frame_rate_hz"]
        fspk = np.load(rec["path"])[:, : pipeline.adult_n_frames(cfg)]
        return dict(
            group="Adult", subject=subject, plane=plane, fs=fs, fspk=fspk,
            positions=io.load_adult_positions(cfg["paths"]["adult_positions"], subject, plane, rec["day"]),
            image=None, communities=pipeline.load_communities(cfg, subject, plane=plane),
            title=f"Subject {cfg['adult']['subject_labels'][subject]}\nAdult",
            tag=f"adult_{subject}_plane{plane}", colormap=cfg["figure1"]["colormap_adult"],
            n_neurons=a["n_neurons"],
        )
    fs = cfg["development"]["frame_rate_hz"]
    ages = pipeline.dev_subjects(cfg)[subject]
    cells = pipeline.dev_cells(cfg, subject)
    fspk = pipeline.load_dev_activity(cfg, subject, age)
    positions, image = _field_of_view(cfg, subject, ages, cells)
    return dict(
        group=str(age), subject=subject, plane=0, fs=fs, fspk=fspk,
        positions=positions, image=image,
        communities=pipeline.load_communities(cfg, subject, age),
        title=f"Subject {cfg['development']['subject_labels'][subject]}\nP{age}",
        tag=f"per_day_{subject}_P{age}", colormap=cfg["figure1"]["colormap_development"],
        n_neurons=a["n_neurons"],
    )


def _field_of_view(cfg, subject, ages, cells):
    """(positions, image) from stat.npy and ops.npy of the subject's first day (same cells every day), in the raw
    Suite2p folders; None for each one that is missing. Session folders are matched to ages in sorted order, so all
    session folders of the subject must exist (they can be empty except for these files)."""
    positions, image = None, None
    subject_dir = Path(cfg["paths"]["development_raw"]) / subject
    if not subject_dir.is_dir():
        return positions, image
    try:
        first = Path(io.sessions_by_age(subject_dir, ages)[ages[0]])
    except ValueError as e:
        print(f"raw data not used in the figure: {e}")
        return positions, image
    if (first / "suite2p" / "plane0" / "stat.npy").exists():
        positions = io.load_centroids(first, cells)
    if (first / "suite2p" / "plane0" / "ops.npy").exists():
        image = io.load_mean_image(first)
    return positions, image


GREY = (0.6, 0.6, 0.6, 1.0)


def _drawn_communities(r):
    """Communities drawn in color: the accepted ones, in file order."""
    real = set(r["communities"]["consensus"])
    return [k for k in r["communities"]["communities"] if k in real]


def _base_colors(r, cfg):
    """Colors hsv_r(linspace(0, 0.75, NumC)) (development) or jet (adults), NumC = communities drawn, each
    taking the color of its position (three communities: red, blue, green)."""
    keys = _drawn_communities(r) or list(r["communities"]["communities"])[:1]
    n = len(keys)
    if r["group"] != "Adult":            # development: same colors for the first communities in every row
        n = r.get("n_colors") or max(n, cfg["figure1"].get("min_colors", 1))
    cols = plt.get_cmap(r["colormap"])(np.linspace(0.0, 0.75, max(n, len(keys), 1)))
    return {k: cols[i] for i, k in enumerate(keys)}


def _colors(r):
    """Colors of the raster bars and field of view, {label: color or None (not drawn)}. They show what the other
    panels analyse: recordings analysed as one population, and excluded ones (whose panels show all cells), have
    every neuron in the first color. Otherwise the accepted communities have their colors, and the other groups are
    grey."""
    base = r["base_colors"]
    keys = list(r["communities"]["communities"])
    if r["decision"] != "communities":
        return dict.fromkeys(keys, next(iter(base.values())))
    return {k: (base[k] if k in base else (GREY if k.startswith("c_") else None)) for k in keys}


def _panel_colors(r, labels):
    """Colors of the histogram, spectrum and IPR panels, by order of the analysed groups.
    Development: the base colors in order. Adult: colormap from 0 to 1 spread over the
    analysed communities of the plane."""
    if r["group"] == "Adult":
        cols = list(plt.get_cmap(r["colormap"])(np.linspace(0.0, 1.0, max(len(labels), 1))))
    else:
        cols = list(r["base_colors"].values()) or [plt.get_cmap(r["colormap"])(0.0)]
    return {k: cols[min(j, len(cols) - 1)] for j, k in enumerate(labels)}


def raster_activity(r, cfg, n_columns=1400):
    """(z, t_end): z-scored deconvolved activity of every neuron to draw, and the time in seconds where it ends.
    Most events last one frame, so taking one frame in many would miss them. For the picture only, the activity is
    smoothed with a Gaussian of figure1.raster_smooth_s seconds and drawn at about n_columns times, the pixels of the
    panel (small panels are smoothed more, 0.35 of the time of a pixel)."""
    x = np.asarray(r["fspk"], float)
    step = int(np.ceil(x.shape[1] / n_columns))
    x = gaussian_filter1d(x, max(cfg["figure1"].get("raster_smooth_s", 0.3) * r["fs"], 0.35 * step), axis=1)
    sd = x.std(1, keepdims=True)
    z = (x - x.mean(1, keepdims=True)) / np.where(sd > 0, sd, 1)
    return z[:, ::step], x.shape[1] / r["fs"]


def panel_raster(r, cfg):
    c = r["communities"]["communities"]
    colors = _colors(r)
    adult = r["group"] == "Adult"
    fig = plotting.figure(figsize=(10 * CM, 5 * CM))
    gs = fig.add_gridspec(1, 2, width_ratios=[4, 1], wspace=0.05)
    ax0, ax1 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])

    z, t_end = raster_activity(r, cfg)
    order = [i for k in c for i in c[k]]                 # communities first, leftover group last
    # first community at the bottom
    ax0.imshow(z[order], aspect="auto", cmap="Greys", vmin=0, vmax=1, interpolation="nearest",
               extent=[0, t_end, -0.5, len(order) - 0.5], origin="lower")
    f = r["fspk"]
    start = 0
    for k, ci in c.items():
        n = len(ci)
        if colors[k] is not None:
            # fraction of frames above the minimum activity (minimum of the community
            # for development, of the whole recording for adults)
            rho = np.mean(f[ci] > (f.min() if adult else f[ci].min()), axis=1)
            ax0.plot([0, 0], [start - 0.5, start + n - 0.5], "-", color=colors[k], lw=5, clip_on=False)
            ax1.barh(start + np.arange(n), rho, height=1, color=colors[k], alpha=0.5 if adult else 0.75)
        start += n
    ax0.set_xlim(0, t_end)
    ax0.set_yticks([])
    ax0.set_xlabel("Time (s)", fontsize=FS)
    ax0.set_ylabel(r["title"], fontsize=FS, labelpad=8)
    ax1.set_ylim(ax0.get_ylim())
    ax1.set_yticks([])
    ax1.set_xlim(0, 1)
    ax1.set_xlabel(r"$\rho_{f}$", fontsize=FS)
    _ax_style(ax0)
    _ax_style(ax1)
    return fig


def panel_fov(r):
    c = r["communities"]["communities"]
    colors = _colors(r)
    fig, ax = plotting.subplots(figsize=(10 * CM, 10 * CM))
    if r["image"] is not None:
        im = r["image"]
        ax.imshow(im, cmap="gray", vmin=np.percentile(im, 5), vmax=np.percentile(im, 99))
    pos = r["positions"]
    for k, ci in c.items():                       # grey (not analysed) first, colored on top
        if colors[k] is GREY:
            ax.scatter(pos[ci, 1], pos[ci, 0], s=5, color=GREY)
    for k, ci in c.items():
        if colors[k] is not None and colors[k] is not GREY:
            ax.scatter(pos[ci, 1], pos[ci, 0], s=5, color=colors[k])
    if r["image"] is None:
        ax.invert_yaxis()
        ax.set_aspect("equal")
    ax.set_axis_off()
    return fig


def _rows(r, df):
    """Measure rows of the analysed groups of this recording, and their colors. If none was
    analysed (recording excluded), the all-cells control, in grey."""
    d = df[(df.group == r["group"]) & (df.subject == r["subject"]) & (df.plane == r["plane"])]
    rows = d[d.community != pipeline.ALL_CELLS]
    if len(rows):
        return rows, _panel_colors(r, list(rows.community))
    rows = d[d.community == pipeline.ALL_CELLS]
    first = next(iter(r["base_colors"].values()), GREY)          # same color as the raster
    return rows, {pipeline.ALL_CELLS: first}


def panel_hist(r, df, arr):
    edges = arr["fig_bins_adult" if r["group"] == "Adult" else "fig_bins_development"]
    mid, dx = 0.5 * (edges[1:] + edges[:-1]), np.median(np.diff(edges))
    fig, ax = plotting.subplots(figsize=(5 * CM, 5 * CM))
    rows, colors = _rows(r, df)
    top, peaks = 0, []
    for j, (i, row) in enumerate(rows.iterrows()):
        h = arr[f"corr_hist_fig_{i}"].astype(float)
        h /= h.sum() * dx
        top = max(top, h.max())
        ax.bar(mid, h, width=dx, align="center", color=colors[row.community], alpha=0.5, edgecolor="k")
        peaks.append(h.max())
    # c-bar and delta-c of each community, two lines (hist_labels of the row):
    #   right / left  stacked on that side, the first community lowest
    #   spread        each above its own distribution, ordered by mean correlation (left: lowest)
    #   hist_text     explicit [x, y] per community, in data coordinates (overrides the above)
    layout = r.get("hist_labels") or "right"
    ymax = r.get("hist_ylim") or (1.36 if layout == "spread" else 1.12) * top
    ax.set_ylim(0, ymax)
    from matplotlib.transforms import blended_transform_factory
    xa_yd = blended_transform_factory(ax.transAxes, ax.transData)      # x: axes fraction, y: data
    order = list(np.argsort(rows.mean_corr.values))
    xs = np.linspace(0.28, 0.82, len(rows)) if len(rows) > 1 else [0.55]
    explicit = r.get("hist_text")
    for j, (i, row) in enumerate(rows.iterrows()):
        txt = rf"$\bar{{c}}={row.mean_corr:.2f}$" + "\n" + rf"$\delta c={row.std_corr:.2f}$"
        kw = dict(fontsize=FS - 1, ha="center", va="center", color=colors[row.community])
        if explicit and j < len(explicit):
            ax.text(*explicit[j], txt, **kw)
        elif layout == "spread":
            ax.text(xs[order.index(j)], peaks[j] + 0.14 * ymax, txt, transform=xa_yd, **kw)
        else:
            step = 0.30 if len(rows) <= 3 else 0.62 / (len(rows) - 1)  # more communities: closer
            ax.text(0.25 if layout == "left" else 0.7, 0.44 + step * j, txt, transform=ax.transAxes, **kw)
    ax.set_xlim(edges[0], 1.05)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xlabel(r"$c_{ij}$", fontsize=FS)
    ax.set_ylabel("PDF", fontsize=FS)
    _ax_style(ax)
    return fig


def panel_eigvals(r, df, arr):
    fig, ax = plotting.subplots(figsize=(5 * CM, 5 * CM))
    rows, colors = _rows(r, df)
    for i, row in rows.iterrows():
        ev = arr[f"eigvals_{i}"]
        rank = np.arange(1, len(ev) + 1)
        ax.scatter(rank, ev, color=colors[row.community], s=3)
        ax.plot(rank, ev, color=colors[row.community], lw=0.5, alpha=0.5)
    if len(rows):
        # spectrum of the same neurons with independent time shifts: finite-sampling noise alone
        nu = np.mean([arr[f"null_eigvals_{i}"] for i in rows.index], axis=0)
        ax.plot(np.arange(1, len(nu) + 1), nu, color="0.5", lw=1, ls="--", zorder=0)
    ax.set(xscale="log", yscale="log", xlim=(0.75, 120), ylim=(1e-2, 1e2))
    ax.set_ylabel(r"$\lambda_{C}$", fontsize=FS)
    ax.set_xlabel("Rank", fontsize=FS)
    _ax_style(ax)
    return fig


def panel_ipr(r, cfg, df, arr):
    rows, colors = _rows(r, df)
    fig, ax = plotting.subplots(figsize=(5 * CM, 5 * CM))
    for i, row in rows.iterrows():
        ax.scatter(arr[f"eigvals_{i}"], arr[f"ipr_{i}"], color=colors[row.community], s=3)
    ax.axhline(1 / r["n_neurons"], color="blue", linestyle="dashed", lw=0.5)
    ax.set(xscale="log", yscale="log", xlim=(1e-2, 1e2), ylim=(4e-3, 1))
    ax.set_ylabel("IPR", fontsize=FS)
    ax.set_xlabel(r"$\lambda_C$", fontsize=FS)
    if len(rows):
        lab = cfg["figure1"]["synchrony_label"]
        ax.text(0.05, 0.075, rf"{lab}=${plotting.pm(rows.chi2.mean(), rows.chi2.std(ddof=0))}$",
                fontsize=FS - 1, va="center", transform=ax.transAxes)
    _ax_style(ax)
    return fig


def panels(cfg, subject, age=None, plane=0, hist_labels="right", n_colors=None, hist_ylim=None, hist_text=None):
    """All Fig. 1 subplots of one recording, {name: figure}."""
    r = recording(cfg, subject, age, plane, n_colors)
    r["hist_labels"] = hist_labels             # right, left or spread: the c and dc labels in the histogram
    r["hist_ylim"] = hist_ylim                 # top of the histogram y axis (default: from the data)
    r["hist_text"] = hist_text                 # explicit [x, y] of each label, data coordinates
    df, arr = pipeline.load_measures(cfg)
    t = r["tag"]
    out = {
        f"fig1_{t}_raster": panel_raster(r, cfg),
        f"fig1_{t}_fov": panel_fov(r) if r["positions"] is not None else None,
        f"fig1_{t}_hist": panel_hist(r, df, arr),
        f"fig1_{t}_eigvals": panel_eigvals(r, df, arr),
        f"fig1_{t}_ipr": panel_ipr(r, cfg, df, arr),
    }
    return {k: v for k, v in out.items() if v is not None}   # no field of view without the raw data


# --------------------------------------------------------------------------
# Supplementary: correlation distributions of every adult community
# --------------------------------------------------------------------------

def adult_histograms(cfg):
    """One panel per analysed adult group (subject, plane, community), ordered by subject, plane and
    community and arranged in supplementary_adult_hist.n_columns columns (default 2): distribution of pairwise correlations (as Fig. 1) with its mean, std and (with
    supplementary_adult_hist.show_corrected) the std corrected for sampling noise. Shows how many
    groups each subject contributes (single-plane subjects: one group each).
    Returns the figure, or None if no adult group was analysed."""
    S = cfg.get("supplementary_adult_hist", {})
    df, arr = pipeline.load_measures(cfg)
    d = df[(df.group == "Adult") & (df.community != pipeline.ALL_CELLS)].copy()
    if not len(d):
        return None
    labels = cfg["adult"].get("subject_labels", {})
    d["label"] = d.subject.map(lambda s: labels.get(s, s))
    nat = d.community.map(_natural)
    d["_k0"], d["_k1"] = nat.map(lambda t: t[0]), nat.map(lambda t: t[1] if t[0] == 0 else -1)
    d = d.sort_values(["label", "plane", "_k0", "_k1"])
    edges = arr["fig_bins_adult"]
    mid, dx = 0.5 * (edges[1:] + edges[:-1]), np.median(np.diff(edges))
    n = len(d)
    w, h_row = S.get("width_cm", 10), S.get("row_height_cm", 1.6)
    n_col = max(1, min(int(S.get("n_columns", 2)), n))
    n_row = int(np.ceil(n / n_col))
    fig, axes = plotting.subplots(n_row, n_col, figsize=(w * n_col * CM, h_row * n_row * CM), sharex=True,
                                  squeeze=False)
    # filled column by column, so the groups read top to bottom, then left to right
    slots = [(k % n_row, k // n_row) for k in range(n)]
    cols = plt.get_cmap(S.get("cmap", "Blues"))(np.linspace(0.45, 0.85, n))
    ymax = S.get("ymax", 10)
    for (r, c), (i, row), col in zip(slots, d.iterrows(), cols):
        ax = axes[r, c]
        hist = arr[f"corr_hist_fig_{i}"].astype(float)
        hist /= hist.sum() * dx
        ax.bar(mid, hist, width=dx, align="center", color=col, alpha=0.8, edgecolor=col)
        ax.axvline(0, color="0.4", ls=":", lw=1.5)
        name = row.community if row.community != pipeline.POPULATION else "whole population"
        text = rf"$\bar{{c}}={row.mean_corr:.3f}$  $\delta c={row.std_corr:.3f}$"
        if S.get("show_corrected", True):
            text += rf"  ($\delta c^{{*}}={row.std_corr_corrected:.3f}$)"
        ax.text(0.99, 0.62, f"{row.label}, plane {int(row.plane)}, {name}\n" + text, transform=ax.transAxes,
                ha="right", va="center", fontsize=FS - 3)
        ax.set_ylim(0, ymax)
        ax.set_yticks([0, ymax])
        if c == 0:
            ax.set_ylabel("PDF", fontsize=FS - 2)
        ax.tick_params(labelsize=FS - 2)
        ax.spines[["top", "right"]].set_visible(False)
    for k in range(n, n_row * n_col):                        # empty slots of the last column
        axes[k % n_row, k // n_row].set_axis_off()
    axes[0, 0].set_xlim(S.get("xlim", [-0.25, 1.05]))
    for c in range(n_col):                                   # x axis under the last group of each column
        r_last = max(r for r, cc in slots if cc == c)
        axes[r_last, c].tick_params(labelbottom=True)
        axes[r_last, c].set_xlabel(r"$c_{ij}$", fontsize=FS)
    fig.subplots_adjust(hspace=0.45, wspace=0.15)
    return fig


def _natural(s):
    """Sort key for community names such as c_2 < c_10 (others after them)."""
    import re
    m = re.match(r"c_(\d+)$", str(s))
    return (0, int(m.group(1))) if m else (1, str(s))
