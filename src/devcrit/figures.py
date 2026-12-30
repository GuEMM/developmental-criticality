"""Subplots of Figs. 3 and 6, each saved as its own file for assembly in Inkscape, and what the figure modules share.

Panel functions (bottom-level, draw into an axis) are shared by the data and the model,
so the two sides of every comparison look the same. Figure functions return a dict
{panel name: matplotlib figure}; `save_panels` writes them as SVG (and PNG).
"""

from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import background, model, plotting, pipeline, spectral, stats

CM = 1 / 2.54
FS = 10                                    # font size of the panels
STAGE_COLORS = ("b", "g", "r")             # early, late, adult


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=FS)


# Panel letters of the Supplementary figures made of several files, as in their captions
# (Supplementary Material). The main figures are assembled in Inkscape and get no letter.
SUPP_PANEL_LABELS = {
    "supp_allcells_sim_ipr": "(a)", "supp_allcells_corr": "(b)",
    "supp_pid_S1": "(a)", "supp_pid_S49": "(b)",
    "supp_trajectory_points": "(a)", "supp_trajectory_sim_ipr": "(b)", "supp_trajectory_corr": "(c)",
    "supp_trajectory_pid_S1": "(a)", "supp_trajectory_pid_S49": "(b)",
    "supp_alt_fov_corr": "(a)", "supp_alt_fov_raster": "(b)",
}
PANEL_LABEL_FS = 12


def panel_label_for(name):
    """Letter of a saved figure (test suffix _mwu ignored), or None."""
    return SUPP_PANEL_LABELS.get(name.removesuffix("_mwu"))


def add_panel_label(fig, text, fontsize=PANEL_LABEL_FS):
    """Writes `text` at the top-left corner of everything drawn in the figure (just above it),
    so it never covers a title or an axis label."""
    r = fig.canvas.get_renderer() if hasattr(fig.canvas, "get_renderer") else fig._get_renderer()
    bb = fig.get_tightbbox(r)                                  # inches
    w, h = fig.get_size_inches()
    # figure-fraction coordinates: they follow the crop of bbox_inches="tight" (inches do not)
    fig.text(bb.x0 / w, (bb.y1 + 0.03) / h, text, transform=fig.transFigure, ha="left", va="bottom",
             fontsize=fontsize)


def label_axes(fig, axes, first="a", fontsize=PANEL_LABEL_FS):
    """Writes (a), (b), ... at the top-left corner of each axis of a multi-panel figure, outside the tick labels
    and the axis label."""
    r = fig.canvas.get_renderer() if hasattr(fig.canvas, "get_renderer") else fig._get_renderer()
    for i, ax in enumerate(axes):
        bb = ax.get_tightbbox(r).transformed(fig.transFigure.inverted())
        top = ax.get_window_extent(r).transformed(fig.transFigure.inverted()).y1
        fig.text(bb.x0, top + 0.01, f"({chr(ord(first) + i)})", transform=fig.transFigure, ha="left", va="bottom",
                 fontsize=fontsize)
    fig._panel_label = "axes"


def label_panels(panels):
    """Adds the panel letter (SUPP_PANEL_LABELS) to each figure that has one, once; returns panels.
    Called where the figures are made, so the notebook previews show the letters too."""
    for name, fig in panels.items():
        label = panel_label_for(name)
        if label and not getattr(fig, "_panel_label", None):
            add_panel_label(fig, label)
            fig._panel_label = label
    return panels


def save_panels(panels, out_dir, formats=("svg", "png"), dpi=600):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    label_panels(panels)
    for name, fig in panels.items():
        for fmt in formats:
            fig.savefig(out_dir / f"{name}.{fmt}", dpi=dpi, bbox_inches="tight")
        plt.close(fig)
    return sorted(panels)


# --------------------------------------------------------------------------
# Panel functions
# --------------------------------------------------------------------------

def panel_raster(ax, z, vmax=1.0, aspect="auto"):
    """Raster of z-scored model activity (rows = neurons, one column per time step).

    Drawn with matplotlib's default (antialiased) interpolation: tens of time steps fall in each
    pixel and are averaged, which removes the fast single-neuron noise and leaves the slow
    collective fluctuations visible as vertical bands. "nearest" would pick one time step per
    pixel and show only the noise.
    """
    ax.imshow(z, vmin=0, vmax=vmax, aspect=aspect, cmap="gray_r")
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.tick_params(labelsize=FS)


def fov_order(label, mark):
    """Order of the neurons of a field of view: the marked neurons (those the other panels are drawn from) first, as
    one block, then the others; within each part by community (largest first, neurons in no community last). When
    every neuron is marked (no community large enough: the other panels use the whole network), the order is kept."""
    label, mark = np.asarray(label), np.asarray(mark, bool)
    if mark.all():
        return np.arange(len(label))
    rank = np.where(label >= 0, label, label.max() + 1 if label.max() >= 0 else 0)
    return np.lexsort((np.arange(len(label)), rank, ~mark))


FOV_COMMUNITY_COLORS = ("tab:orange", "tab:purple", "tab:brown", "tab:pink", "tab:olive", "tab:cyan")


def fov_colors(label, mark, color="k"):
    """Color of each neuron in the bar of a field of view: the marked neurons (the community the other panels are
    drawn from) in `color`, the stage color of the other panels; the other neurons in the color of their community
    (FOV_COMMUNITY_COLORS, one per community) or light grey if they are in none."""
    label, mark = np.asarray(label), np.asarray(mark, bool)
    if mark.all():                   # the other panels use the whole network
        return np.array([mcolors.to_rgba(color)] * len(label))
    comms = [c for c in np.unique(label[~mark]) if c >= 0]
    pal = dict(zip(comms, FOV_COMMUNITY_COLORS * (len(comms) // len(FOV_COMMUNITY_COLORS) + 1)))
    return np.array([mcolors.to_rgba(color if m else (pal[l] if l >= 0 else "0.85")) for l, m in zip(label, mark)])


def panel_marked_raster(axc, ax, z, label, mark, color="k"):
    """Raster of a field of view (fov_order) with a bar at the left (fov_colors): the community the other panels are
    drawn from in `color`, as one block at the top, the other communities in their own colors, neurons in no
    community in light grey."""
    order = fov_order(label, mark)
    axc.imshow(fov_colors(label, mark, color)[order][:, None, :], aspect="auto", interpolation="nearest")
    axc.set_xticks([])
    axc.set_yticks([])
    panel_raster(ax, np.asarray(z, float)[order])
    ax.set_yticks([])


def panel_corr_histogram(ax, pair_corr=None, hist=None, edges=None, color="b", text=True, text_xy=None):
    """Distribution of pairwise correlations; either raw values or a precomputed histogram.
    text_xy: position of the c-bar / delta-c text in data coordinates (default: axes (0.62, 0.8))."""
    if pair_corr is not None:
        hist, edges = np.histogram(pair_corr, bins=edges, density=True)
        mean, std = np.mean(pair_corr), np.std(pair_corr)
    else:
        hist = hist / (hist.sum() * np.diff(edges))
        mean = std = None
    mid = 0.5 * (edges[1:] + edges[:-1])
    ax.bar(mid, hist, width=np.median(np.diff(edges)), align="center", color=color, alpha=0.5, edgecolor="k")
    if text and mean is not None:
        where = dict(transform=ax.transAxes) if text_xy is None else {}
        x, y = (0.62, 0.8) if text_xy is None else text_xy
        ax.text(x, y, rf"$\bar{{c}}={mean:.2f}$" + "\n" + rf"$\delta c={std:.2f}$", color=color,
                fontsize=FS - 1, ha="center", va="center", **where)
    ax.set_ylim(0, 1.5 * hist.max())
    ax.set_xlabel(r"$c_{ij}$", fontsize=FS)
    ax.set_ylabel("PDF", fontsize=FS)
    _style(ax)


def panel_eigen_spectrum(ax, eigvals, color="k", ylim=(1e-2, 1e2)):
    r = np.arange(1, len(eigvals) + 1)
    ax.scatter(r, eigvals, color=color, s=3)
    ax.plot(r, eigvals, color=color, lw=0.5, alpha=0.5)
    ax.set(xscale="log", yscale="log", xlim=(0.75, 120), ylim=ylim)
    ax.set_xlabel("Rank", fontsize=FS)
    ax.set_ylabel(r"$\lambda_C$", fontsize=FS)
    _style(ax)


def panel_ipr(ax, eigvals, ipr, n, color="k", chi2=None, xlim=(1e-2, 1e2)):
    ax.scatter(eigvals, ipr, color=color, s=3)
    ax.axhline(1 / n, color="blue", ls="--", lw=0.5)        # minimum IPR, uniform mode
    ax.set(xscale="log", yscale="log", xlim=xlim, ylim=(4e-3, 1))
    ax.set_xlabel(r"$\lambda_C$", fontsize=FS)
    ax.set_ylabel("IPR", fontsize=FS)
    if chi2 is not None:
        ax.text(0.05, 0.075, chi2, fontsize=FS - 1, transform=ax.transAxes, va="center")
    _style(ax)


def panel_coupling_spectrum(ax, eig_A, rs, lim=None):
    """Eigenvalues of A = J - I in the complex plane, with the bulk radius r_s around -1.
    lim = ((xmin, xmax), (ymin, ymax)) fixed limits; None: (-2.1, 0.1) x (-1.1, 1.1), widened to
    include every eigenvalue (the inhibition-dominated outlier of point 3 lies near -2.7)."""
    ax.scatter(np.real(eig_A), np.imag(eig_A), color="k", s=3)
    x = np.linspace(-rs, rs, 200)
    y = np.sqrt(np.clip(rs ** 2 - x ** 2, 0, None))
    ax.plot(x - 1, y, "--r", lw=1, label=r"$r_s$")
    ax.plot(x - 1, -y, "--r", lw=1)
    ax.axvline(0, color="k", ls="--", lw=1)
    re_, im_ = np.real(eig_A), np.imag(eig_A)
    if lim:
        ax.set(xlim=tuple(lim[0]), ylim=tuple(lim[1]))
    else:
        ax.set(xlim=(min(-2.1, re_.min() - 0.1), max(0.1, re_.max() + 0.1)),
               ylim=(min(-1.1, im_.min() - 0.1), max(1.1, im_.max() + 0.1)))
    ax.set_xlabel(r"$\mathcal{Re}\{\lambda_A\}$", fontsize=FS)
    ax.set_ylabel(r"$\mathcal{Im}\{\lambda_A\}$", fontsize=FS)
    ax.legend(fontsize=FS, frameon=False, loc=(0.05, 0.875))
    _style(ax)


def panel_stages(axes, values, labels, ylims=None, errors=None, box=True, rotation=0, xlabel_shrink=0,
                 point_size=10):
    """Column of PID panels (Red, Un, Syn, MI) across the three stages.

    values: {atom: list of 3 arrays (subjects) or 3 numbers}; errors: same with std (model).
    rotation: angle of the x tick labels (long labels such as Early / Late / Adult in a narrow panel).
    xlabel_shrink: points subtracted from the font size of the x tick labels.
    """
    for j, (ax, (atom, vals)) in enumerate(zip(axes, values.items())):
        x = np.arange(1, len(vals) + 1)
        if box:
            # points under the boxes; outliers circled by the box plot
            for i, v in enumerate(vals):
                ax.scatter(np.full(len(v), i + 1), v, s=point_size, color=STAGE_COLORS[i], zorder=1)
            ax.boxplot([np.asarray(v) for v in vals], showfliers=True, zorder=2,
                       flierprops=dict(markersize=np.sqrt(point_size) * 2.8))
            ax.plot(x, [np.median(v) if len(v) else np.nan for v in vals], "-k", lw=1, zorder=3)
        else:
            ax.errorbar(x, vals, yerr=None if errors is None else errors[atom], capsize=3, lw=0.5,
                        color="k", zorder=1)
            for i in range(len(vals)):
                ax.scatter(x[i], vals[i], color=STAGE_COLORS[i], s=20, zorder=2)
        ax.set_xlim(0.75, len(vals) + 0.25)
        if ylims:
            # limits from the configuration, widened if the data go beyond them
            flat = np.concatenate([np.atleast_1d(np.asarray(v, float)) for v in vals]) if len(vals) else np.array([])
            if errors is not None:
                flat = np.concatenate([flat, np.asarray(vals, float) + np.asarray(errors[atom], float)])
            flat = flat[np.isfinite(flat)]
            lo, hi = ylims[atom]
            if flat.size:
                lo, hi = min(lo, 1.1 * flat.min()), max(hi, 1.1 * flat.max())
            ax.set_ylim(lo, hi)
        ax.set_ylabel({"Red": "Red", "UN": "Un", "Syn": "Syn", "Joint": "MI"}[atom], fontsize=FS)
        ax.set_xticks(x, labels if j == len(values) - 1 else [""] * len(x))
        if xlabel_shrink and ax.get_xticklabels():
            ax.tick_params(axis="x", labelsize=ax.get_xticklabels()[0].get_fontsize() - xlabel_shrink)
        if rotation:
            ax.tick_params(axis="x", labelrotation=rotation)
            for t in ax.get_xticklabels():
                t.set(ha="right", rotation_mode="anchor")
        _style(ax)


# --------------------------------------------------------------------------
# Figure 3 - model, three dynamical regimes
# --------------------------------------------------------------------------

def model_case_panels(cfg, k, params, A, C, rates, color="k", fov=None):
    """Fig. 3 subplots of one model point: raster, coupling spectrum, and the distribution of the pairwise correlations,
    spectrum and IPR of the exact long-time correlation matrix. params: {g, q, muE, N} (muE = muE_sqrtN / sqrt(N));
    A: Jacobian (W - I) / tau; C: long-time covariance of the recorded neurons; rates: their
    activity (neurons x time). fov: field of view of the case (network.run_point; keys label, mark, z): the raster
    then shows it ordered by community, with the analysed community marked; None: raster of the recorded neurons."""
    M = cfg["model"]
    j = (int(k) - 1) % 3
    corr = background.correlation(C)
    w, v = spectral.sorted_eig(corr)
    panels = {}

    if fov is not None:
        fig, (axc, ax) = plotting.subplots(1, 2, figsize=(6 * CM, 3 * CM),
                                           gridspec_kw=dict(width_ratios=[1, 30], wspace=0.03))
        panel_marked_raster(axc, ax, fov["z"][:, -int(M["raster_last_steps"]):], fov["label"], fov["mark"], color=color)
        ax.set_xlabel("Time", fontsize=FS)
        axc.set_ylabel("Neuron", fontsize=FS)
        panels[f"fig3_case{k}_raster"] = fig
    elif rates is not None:
        z = (rates - rates.mean(1, keepdims=True)) / rates.std(1, keepdims=True)   # z-score on the whole series
        fig, ax = plotting.subplots(figsize=(6 * CM, 3 * CM))
        panel_raster(ax, z[:, -M["raster_last_steps"]:])
        ax.set_xlabel("Time", fontsize=FS)
        ax.set_ylabel("Neuron index", fontsize=FS)
        panels[f"fig3_case{k}_raster"] = fig

    sigma = M["sigma_sqrtN"] / np.sqrt(params["N"])
    rs = model.bulk_radius(params["q"], params["g"], params["muE"], params["N"], sigma, M["f"])
    fig, ax = plotting.subplots(figsize=(3 * CM, 3 * CM))
    panel_coupling_spectrum(ax, np.linalg.eigvals(A), rs, M.get("coupling_lim"))
    panels[f"fig3_case{k}_coupling_spectrum"] = fig

    fig, ax = plotting.subplots(figsize=(3 * CM, 3 * CM))
    lo, hi, nb = M["hist_bins"][j % len(M["hist_bins"])]
    pos = M.get("hist_text")
    panel_corr_histogram(ax, pair_corr=spectral.offdiag(corr), edges=np.linspace(lo, hi, nb), color=color,
                         text_xy=None if not pos else pos[j % len(pos)])
    ax.set_xticks(np.arange(0, 1.5, 0.5))
    panels[f"fig3_case{k}_corr_hist"] = fig

    lim = tuple(M["spectrum_lim"])
    fig, ax = plotting.subplots(figsize=(3 * CM, 3 * CM))
    panel_eigen_spectrum(ax, w, color=color, ylim=lim)
    panels[f"fig3_case{k}_eigvals"] = fig

    fig, ax = plotting.subplots(figsize=(3 * CM, 3 * CM))
    panel_ipr(ax, w, spectral.inverse_participation_ratio(v), C.shape[0], color=color,
              chi2=rf"{cfg['figure1']['synchrony_label']}=${spectral.synchrony_chi2(C):.2f}$", xlim=lim)
    panels[f"fig3_case{k}_ipr"] = fig
    return panels


def model_traces_panel(rates, dt, n=10, duration=None):
    """Activity of n recorded neurons (black) and the population mean (blue) over time."""
    x = rates if duration is None else rates[:, -int(round(duration / dt)):]
    t = np.arange(x.shape[1]) * dt
    fig, ax = plotting.subplots(figsize=(10 * CM, 4 * CM))
    for i in range(min(n, x.shape[0])):
        ax.plot(t, x[i], color="k", lw=0.3, alpha=0.6)
    ax.plot(t, x.mean(0), color="b", lw=1)
    ax.set_xlabel(r"Time ($\tau$)", fontsize=FS)
    ax.set_ylabel("Rate", fontsize=FS)
    _style(ax)
    return fig


def model_sampling_panel(C_exact, rates, dt, window, n_windows=None):
    """Spectrum of the exact long-time correlation matrix (black) and of the one estimated from
    the simulated activity summed in windows of `window` time units (red): what finite sampling
    does to the spectrum. n_windows: number of consecutive windows used (from the start of the
    simulated activity, as one continuous recording); None: all that fit. Returns (figure, number
    of windows used)."""
    w = int(round(window / dt))
    n = rates.shape[1] // w
    if n_windows is not None:
        if n_windows > n:
            print(f"only {n} windows of {window} time units in the simulated activity; using all of them")
        n = min(int(n_windows), n)
    S = rates[:, :n * w].reshape(rates.shape[0], n, w).sum(2)
    d = np.sqrt(np.diag(C_exact))
    ev_exact = np.sort(np.linalg.eigvalsh(C_exact / np.outer(d, d)))[::-1]
    ev_sim = np.sort(np.linalg.eigvalsh(np.corrcoef(S)))[::-1]
    r = np.arange(1, len(ev_exact) + 1)
    fig, ax = plotting.subplots(figsize=(5 * CM, 5 * CM))
    ax.plot(r, ev_exact, "-o", color="k", ms=2, lw=0.8, label="exact")
    ax.plot(r, ev_sim, "-o", color="r", ms=2, lw=0.8, label=f"simulated, {n} windows")
    ax.set(xscale="log", yscale="log")
    ax.set_xlabel("Rank", fontsize=FS)
    ax.set_ylabel(r"$\lambda_C$", fontsize=FS)
    # the spectra fall from the top left: the lower left corner is free
    ax.legend(fontsize=FS - 3, frameon=False, loc="lower left", borderaxespad=0.2, handlelength=1.2)
    _style(ax)
    return fig, n


def figure3_panels(cfg):
    """Fig. 3 subplots of every simulated case found in paths.model_sims. The raster shows the field of view of the
    case (network.fov_file) when it was simulated, otherwise the recorded neurons."""
    from . import network
    panels = {}
    for j, (k, case) in enumerate(model.simulation_cases(cfg["paths"]["model_sims"]).items()):
        f = network.fov_file(cfg, k)
        fov = dict(np.load(f)) if f.exists() else None
        panels.update(model_case_panels(cfg, k, case["params"], model.load(case, "CouplingMatrix"),
                                        model.load(case, "Cltw"), model.load(case, "FiringSeries"),
                                        color=STAGE_COLORS[j % 3], fov=fov))
    return panels


# --------------------------------------------------------------------------
# Figure 6 - PID of the data and of the model
# --------------------------------------------------------------------------

def figure6_data(cfg, S):
    """Per-subject PID means at the early age, the late age and in adults."""
    f6 = cfg["figure6"]
    d = pipeline.load_pid(cfg, S)
    d = d[d.group.isin([str(f6["early_age"]), str(f6["late_age"]), "Adult"])].copy()
    d["group"] = [g if g == "Adult" else f"P{g}" for g in d.group]
    cols = {f"{f6['estimator']}_{k}_mean": k for k in ("Red", "UN", "Syn", "Joint")}
    d = d.rename(columns=cols)[["group", "subject", "Red", "UN", "Syn", "Joint"]]
    order = {f"P{f6['early_age']}": 0, f"P{f6['late_age']}": 1, "Adult": 2}
    m = d.groupby(["group", "subject"]).mean().reset_index()
    return m.sort_values("group", key=lambda g: g.map(order)).reset_index(drop=True)


def figure6_data_panels(cfg, S):
    m = figure6_data(cfg, S)
    groups = list(dict.fromkeys(m.group))
    fig, axes = plotting.subplots(4, 1, figsize=(3 * CM, 10 * CM))
    vals = {a: [m.loc[m.group == g, a].values for g in groups] for a in ("Red", "UN", "Syn", "Joint")}
    panel_stages(axes, vals, groups, ylims=_fig6_ylims(cfg, S), xlabel_shrink=cfg["figure6"].get("xlabel_shrink", 3),
                 point_size=cfg["figure6"].get("point_size", 5))
    tests = []
    for ax, atom in zip(axes, vals):
        for t in cfg["figure6"]["tests"]:
            tt = stats.run_tests(m, atom, [t])
            tests.append(tt)
            if str(t["a"]) not in groups or str(t["b"]) not in groups:   # a group without data
                continue
            if not tt.p_rank.iloc[0] < 0.05:
                continue                                  # non-significant comparisons not drawn
            x1, x2 = groups.index(str(t["a"])) + 1, groups.index(str(t["b"])) + 1
            y = 0.85 * ax.get_ylim()[1]
            ax.plot([x1, x1, x2, x2], [y, y * 1.04, y * 1.04, y], lw=0.8, c="k")
            ax.text((x1 + x2) / 2, y * 1.06, tt.sig_rank.iloc[0], ha="center", fontsize=FS - 1)
    return {f"fig6_data_S{S}": fig}, pd.concat(tests, ignore_index=True), m


def figure6_model(cfg, S, suffix=""):
    """PID of the model stages: mean and std over the networks of the model reference (shared.model_reference,
    computed if missing) of case `<stage><suffix>` (suffix ", no background": the network-intrinsic dynamics)."""
    from . import shared
    ref = shared.model_reference(cfg)
    rows = []
    for stage in cfg["figure4"]["stages"]:
        d = ref[ref.case == stage + suffix]
        rows.append({**{f"{a}_mean": d[f"{a}_S{S}"].mean() for a in ("Red", "UN", "Syn", "Joint")},
                     **{f"{a}_std": d[f"{a}_S{S}"].std() for a in ("Red", "UN", "Syn", "Joint")},
                     "stage": stage, "n_networks": len(d)})
    return pd.DataFrame(rows)


def figure6_model_panels(cfg, S):
    """Model column of Fig. 6: the model with the structured background (filled markers, solid line) and the
    network-intrinsic dynamics (private noise only, open markers, dashed line) of the same networks."""
    m = figure6_model(cfg, S)
    fig, axes = plotting.subplots(4, 1, figsize=(3 * CM, 10 * CM))
    atoms = ("Red", "UN", "Syn", "Joint")
    alone = figure6_model(cfg, S, ", no background")
    ylims = _fig6_ylims(cfg, S)                  # the same limits as the data column
    panel_stages(axes, {a: m[f"{a}_mean"].values for a in atoms}, list(m.stage),
                 ylims=ylims, errors={a: m[f"{a}_std"].values for a in atoms}, box=False, rotation=45)
    dx = 0.18                                    # the network-intrinsic dynamics slightly to the right
    x = np.arange(1, len(alone) + 1) + dx
    for ax, a in zip(axes, atoms):
        ax.errorbar(x, alone[f"{a}_mean"], yerr=alone[f"{a}_std"], capsize=2, lw=0.5, ls="--", color="0.45", zorder=1)
        for i in range(len(x)):
            ax.scatter(x[i], alone[f"{a}_mean"].iloc[i], facecolor="white", edgecolor=STAGE_COLORS[i], s=18,
                       linewidth=1, zorder=2)
        ax.set_xlim(0.75, len(x) + 0.25 + dx)
    spec = cfg["figure6"]["model_legend"].get(S)
    if spec:
        from matplotlib.lines import Line2D
        atom, loc, anchor = (*spec, None)[:3]
        h = [Line2D([], [], color="k", lw=0.8, marker="o", ms=4, mfc="0.3", mec="0.3", label="with background"),
             Line2D([], [], color="0.45", lw=0.8, ls="--", marker="o", ms=4, mfc="white", mec="0.3",
                    label="network-intrinsic\n dynamics")]
        axes[atoms.index(atom)].legend(handles=h, loc=loc, fontsize=FS - float(cfg["figure6"]["model_legend_shrink"]),
                                       frameon=False, handlelength=1.4, handletextpad=0.4, borderaxespad=0.1,
                                       labelspacing=0.2, bbox_to_anchor=anchor)
    m = pd.concat([m.assign(model="with background"), alone.assign(model="network-intrinsic dynamics")],
                  ignore_index=True)
    return {f"fig6_model_S{S}": fig}, m


def _fig6_ylims(cfg, S):
    """y limits shared by the data and the model columns of Fig. 6: figure6.ylims, widened (as panel_stages does)
    to fit the data of every subject and the model values (mean +- std, both model curves) that are available."""
    from . import shared
    vals = {a: [] for a in ("Red", "UN", "Syn", "Joint")}
    if pipeline.pid_file(cfg, S).exists():
        d = figure6_data(cfg, S)
        for a in vals:
            vals[a] += list(d[a])
    if shared.model_file(cfg).exists():
        for suffix in ("", ", no background"):
            m = figure6_model(cfg, S, suffix)
            for a in vals:
                vals[a] += list(m[f"{a}_mean"] + m[f"{a}_std"]) + list(m[f"{a}_mean"] - m[f"{a}_std"])
    out = {}
    for a, (lo, hi) in cfg["figure6"]["ylims"][S].items():
        v = np.asarray(vals[a], float)
        v = v[np.isfinite(v)]
        out[a] = (min(lo, 1.1 * v.min()), max(hi, 1.1 * v.max())) if v.size else (lo, hi)
    return out
