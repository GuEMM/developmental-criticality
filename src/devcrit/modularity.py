"""Supplementary: spatial and functional modularity of the detected communities, for every subject
and day (one row per subject, one column per age).

  grid(cfg, "fov")     field of view with the neurons of each community in its color
  grid(cfg, "raster")  activity raster with the neurons ordered by community (color bar on the left)
  spatial_clustering   are neurons of the same community closer to each other than expected?
                       Mean distance between neurons of the same community, divided by its exact
                       expected value when the community labels are assigned at random (the
                       mean distance between all pairs of neurons of the communities).

Every accepted consensus community is drawn in color, whatever its size and whatever the decision about
the recording (the decision only sets which groups the measures use); neurons in no
community are grey. Community detection uses only the activity, never the positions, so spatial
clustering is independent evidence that the communities are real modules.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from . import figure1, pipeline, plotting

CM = 1 / 2.54
GREY = (0.75, 0.75, 0.75, 1.0)


def _communities(r):
    """{label: positions} of the accepted communities, in file order (largest first)."""
    c = r["communities"]["communities"]
    return {k: np.asarray(c[k], int) for k in c if k in set(r["communities"]["consensus"])}


def _colors(r, cfg, keys):
    cm = plt.get_cmap(r["colormap"])
    n = max(len(keys), cfg["figure1"]["min_colors"])
    cols = cm(np.linspace(0.0, 0.75, n))
    return {k: cols[i] for i, k in enumerate(keys)}


def _note(r):
    d = r.get("decision")
    return {"whole_population": "one pop.", "excluded": "excluded"}.get(d, "")


def draw_fov(ax, r, cfg, s=1.5):
    comm = _communities(r)
    col = _colors(r, cfg, list(comm))
    if r["image"] is not None:
        im = r["image"]
        ax.imshow(im, cmap="gray", vmin=np.percentile(im, 5), vmax=np.percentile(im, 99))
    pos = r["positions"]
    if pos is None:
        ax.text(0.5, 0.5, "no positions", transform=ax.transAxes, ha="center", va="center", fontsize=6)
        ax.set_axis_off()
        return
    inside = np.concatenate(list(comm.values())) if comm else np.array([], int)
    rest = np.setdiff1d(np.arange(len(pos)), inside)
    ax.scatter(pos[rest, 1], pos[rest, 0], s=s, color=GREY, lw=0)
    for k, ci in comm.items():
        ax.scatter(pos[ci, 1], pos[ci, 0], s=s, color=col[k], lw=0)
    if r["image"] is None:
        ax.invert_yaxis()
        ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def draw_raster(ax, r, cfg):
    comm = _communities(r)
    col = _colors(r, cfg, list(comm))
    z, t_end = figure1.raster_activity(r, cfg, n_columns=450)
    inside = np.concatenate(list(comm.values())) if comm else np.array([], int)
    rest = np.setdiff1d(np.arange(z.shape[0]), inside)
    order = np.concatenate([inside, rest]).astype(int)
    ax.imshow(z[order], aspect="auto", cmap="Greys", vmin=0, vmax=1, interpolation="nearest",
              extent=[0, t_end, -0.5, len(order) - 0.5], origin="lower", rasterized=True)
    start = 0
    for k, ci in comm.items():
        ax.plot([-0.02 * t_end] * 2, [start - 0.5, start + len(ci) - 0.5], "-", color=col[k], lw=3,
                clip_on=False, solid_capstyle="butt")
        start += len(ci)
    if len(rest):
        ax.plot([-0.02 * t_end] * 2, [start - 0.5, start + len(rest) - 0.5], "-", color=GREY, lw=3,
                clip_on=False, solid_capstyle="butt")
    ax.set_xlim(0, t_end)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def grid(cfg, kind="fov", adult=False):
    """One row per subject, one column per age (adults: per imaging plane). kind: "fov" or "raster"."""
    S = cfg.get("supplementary_modularity", {})
    if adult:
        recs = pipeline.adult_recordings(cfg)
        subjects = sorted({r["subject"] for r in recs})
        cols = sorted({r["plane"] for r in recs})
        keys = {(r["subject"], r["plane"]) for r in recs}
        labels = cfg["adult"]["subject_labels"]
        col_title = lambda c: f"Plane {c}"
    else:
        subj = pipeline.dev_subjects(cfg)
        subjects = list(subj)
        cols = sorted({a for ages in subj.values() for a in ages})
        keys = {(s, a) for s, ages in subj.items() for a in ages}
        labels = cfg["development"]["subject_labels"]
        col_title = lambda c: f"P{c}"
    # Every grid is drawn at its printed size (page width, at most max_height_cm tall), so that
    # included at natural size in LaTeX all grids have the same font sizes.
    pad = 0.5                                     # cm added by savefig(bbox_inches="tight") (2 x 0.1 in)
    W, H_max = S.get("width_cm", 17.0) - pad, S.get("max_height_cm", 22.0) - pad
    aspect = S.get("aspect", {"fov": 1.0, "raster": 0.75})[kind]          # panel height / width
    left, top, gap = 0.9, 0.6, (0.15 if kind == "fov" else 0.3)          # cm: subject labels, titles
    cw = (W - left - gap * (len(cols) - 1)) / len(cols)
    ch = cw * aspect
    if top + len(subjects) * ch + gap * (len(subjects) - 1) > H_max:     # too tall: smaller panels
        ch = (H_max - top - gap * (len(subjects) - 1)) / len(subjects)
        cw = ch / aspect
    fw = left + len(cols) * cw + gap * (len(cols) - 1) + 0.05
    fh = top + len(subjects) * ch + gap * (len(subjects) - 1) + 0.05
    fig, axes = plotting.subplots(len(subjects), len(cols), figsize=(fw * CM, fh * CM), squeeze=False)
    fig.subplots_adjust(left=left / fw, right=1 - 0.05 / fw, top=1 - top / fh, bottom=0.05 / fh,
                        wspace=gap / cw, hspace=gap / ch)
    for i, s in enumerate(subjects):
        for j, c in enumerate(cols):
            ax = axes[i, j]
            if i == 0:                            # column titles at the same height for all columns
                b = ax.get_position()
                fig.text(b.x0 + b.width / 2, 1 - 0.45 * top / fh, col_title(c), ha="center", va="center",
                         fontsize=8)
            if (s, c) not in keys:
                ax.set_axis_off()
                continue
            r = figure1.recording(cfg, s, plane=c) if adult else figure1.recording(cfg, s, c)
            (draw_fov if kind == "fov" else draw_raster)(ax, r, cfg)
            note = _note(r)
            if note:
                ax.text(0.98, 0.02, note, transform=ax.transAxes, ha="right", va="bottom", fontsize=5,
                        color="k", bbox=dict(fc="w", ec="none", alpha=0.7, pad=0.5))
        b = axes[i, 0].get_position()             # subject labels at the same distance for all grids
        fig.text(0.45 * left / fw, b.y0 + b.height / 2, f"Subject {labels.get(s, s)}", rotation=90,
                 ha="center", va="center", fontsize=8)
    return fig


def clustering_stats(pos, comm):
    """Distance ratio of one recording. pos: (n, 2) positions; comm: {label: positions in pos}.

    within_distance: mean distance over the pairs of neurons of the same community.
    chance_distance: mean distance over all pairs of neurons of the communities. It is the exact
      expected value of within_distance when the labels are shuffled among these neurons keeping
      the community sizes: the number of same-community pairs is then fixed and every pair is
      equally likely to be one of them, so no shuffling is needed.
    ratio = within / chance: 1 no spatial clustering, below 1 communities spatially compact."""
    from scipy.spatial.distance import pdist
    idx = np.concatenate(list(comm.values()))
    lab = np.concatenate([np.full(len(v), i) for i, v in enumerate(comm.values())])
    dv = pdist(np.asarray(pos, float)[idx])                      # condensed, pairs i < j
    same = pdist(lab[:, None], lambda u, v: float(u[0] == v[0])).astype(bool)
    obs, chance = dv[same].mean(), dv.mean()
    return dict(n_cells=len(idx), within_distance=obs, chance_distance=chance, ratio=obs / chance)


def spatial_clustering(cfg, adult=True, log=print):
    """Distance ratio (clustering_stats) of every recording with at least two accepted communities."""
    rows = []
    items = [(s, a, None) for s, ages in pipeline.dev_subjects(cfg).items() for a in ages]
    if adult:
        items += [(r["subject"], None, r["plane"]) for r in pipeline.adult_recordings(cfg)]
    for s, age, plane in items:
        r = figure1.recording(cfg, s, age) if age is not None else figure1.recording(cfg, s, plane=plane)
        comm = _communities(r)
        pos = r["positions"]
        if pos is None or len(comm) < 2:
            continue
        st = clustering_stats(pos, comm)
        rows.append(dict(group=r["group"], subject=s, plane=r["plane"], n_communities=len(comm),
                         decision=r.get("decision"), **st))
        log(f"spatial clustering {s} {r['group']}: ratio {st['ratio']:.2f}")
    return pd.DataFrame(rows)


def community_cohesion(cfg, adult=True):
    """Cohesion of every accepted community of every recording, as saved by the community detection
    ((mean correlation within - mean correlation with all other neurons) / within). One row per community."""
    rows = []
    items = [(s, a, None) for s, ages in pipeline.dev_subjects(cfg).items() for a in ages]
    if adult:
        items += [(r["subject"], None, r["plane"]) for r in pipeline.adult_recordings(cfg)]
    for s, age, plane in items:
        r = pipeline.load_communities(cfg, s, age) if age is not None else pipeline.load_communities(cfg, s, plane=plane)
        for k in r["consensus"]:
            rows.append(dict(group=str(age) if age is not None else "Adult", subject=s, plane=plane or 0,
                             community=k, cohesion=float(r["cohesion"][k])))
    return pd.DataFrame(rows)
