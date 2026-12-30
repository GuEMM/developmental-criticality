"""Figures 4 and 5: the phase diagram of the model.

Fig. 4  (a) critical surfaces in (g, q, muE sqrt(N)) with the developmental trajectory, and the two
            slices at the g of the early and adult stages (insets);
        (b) projection on the (q, g) plane: Type-I (solid) and Type-II (dotted) lines for several
            muE sqrt(N), and the two trajectories (decreasing q: stable; increasing q: crosses the
            Type-I surface, marked with a cross);
        (c) schematic connectivity across age (synaptic pruning).
        The trajectory goes through the early, late and adult stages (the points of Figs. 3 and 6,
        model.points, figure4.stages) and its q follows the connectivity curve of panel (c). Stability along both
        trajectories is computed, and so is where the increasing-q one is unstable.
Fig. 5  PID (MI, Red, Un, Syn) across the (g, q) plane for one muE sqrt(N) and three source sizes,
        from the simulations of the phase diagram (phase_diagram.table).
"""

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch

from . import phase_diagram as pd_, plotting

CM = 1 / 2.54
TYPE_COLORS = plt.cm.coolwarm(np.linspace(0.2, 0.8, 2))     # [Type II (blue), Type I (red)]
STAGE_EDGES = {"Early": "blue", "Late": "green", "Adult": "red"}
# increasing-q trajectory (not biologically plausible): line, arrows and cross, and its end point; distinct from
# the red of the adult stage
ALT_COLOR, ALT_POINT = "darkmagenta", "magenta"


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def _stages(cfg):
    """{stage name: (g, q, m)} for the stages of figure4.stages (points of model.points)."""
    P = cfg["model"]["points"]
    return {name: np.array([abs(P[k]["g"]), P[k]["q"], P[k]["muE_sqrtN"]], float)
            for name, k in cfg["figure4"]["stages"].items()}


def _alternative_end(cfg):
    a = cfg["figure4"]["alternative_end"]
    return np.array([abs(a["g"]), a["q"], a["muE_sqrtN"]], float)


def pruning_curve(t, y0=0.15, a=0.4, b=1.1, c=1.25):
    """Schematic connectivity q across age (panel c): growth after birth, then pruning towards a
    plateau y0. Age is in arbitrary units (0 to 10, birth at 0.65)."""
    t = 0.8 * np.asarray(t, float)
    return y0 * (1 - np.exp(-t)) + c * (np.exp(-a * t) - np.exp(-b * t))


def stage_ages(cfg):
    """{stage: age} where the pruning curve has the q of each stage: the first stage (lowest g) on
    the rising side of the curve, the others on the pruning side."""
    from scipy.optimize import brentq, minimize_scalar
    t_peak = minimize_scalar(lambda t: -pruning_curve(t), bounds=(0, 10), method="bounded").x
    out = {}
    for k, (name, p) in enumerate(sorted(_stages(cfg).items(), key=lambda kv: kv[1][0])):
        lo, hi = (0.0, t_peak) if k == 0 else (t_peak, 10.0)
        out[name] = brentq(lambda t: pruning_curve(t) - p[1], lo, hi)
    return out


def _developmental_path(cfg, n=400):
    """The developmental trajectory, parametrised by age between the first and last stage:
    q(age) is the pruning curve of panel (c); g and muE sqrt(N) rise smoothly and monotonically
    through the stages (shape-preserving cubics, g in (age - age_first)**figure4.g_age_exponent,
    that is, g matures faster early on). Returns the path (g, q, m) and the index of each stage."""
    from scipy.interpolate import PchipInterpolator
    st, ages = _stages(cfg), stage_ages(cfg)
    names = sorted(st, key=lambda k: ages[k])
    T = np.array([ages[k] for k in names])
    G = np.array([st[k][0] for k in names])
    Mv = np.array([st[k][2] for k in names])
    p = cfg["figure4"].get("g_age_exponent", 0.5)
    u = lambda t: (t - T[0] + 0.05) ** p
    t = np.linspace(T[0], T[-1], n)
    path = np.column_stack([PchipInterpolator(u(T), G)(u(t)), pruning_curve(t), PchipInterpolator(T, Mv)(t)])
    return path, np.searchsorted(t, T).clip(0, n - 1)


def trajectories(cfg, n=400):
    """(developmental path, index of each stage on it, increasing-q path, unstable stretch of the
    increasing path as (first, last) point or None, largest max(outlier, r_s) along the
    developmental path). Paths are arrays of (g, q, muE sqrt(N)); stable when max(outlier, r_s) < 1."""
    M = cfg["model"]
    N, s, f = M["network"]["N"], M["sigma_sqrtN"], M["f"]
    down, idx = _developmental_path(cfg, n)
    start, alt = down[0], _alternative_end(cfg)
    # increasing-q path: straight in (g, q); muE sqrt(N) rises late, as
    # ((g - g0) / (g1 - g0))**figure4.alternative_m_exponent, so that it stays stable (a mean
    # excitatory weight that grows with g along a straight line would cross the Type-I surface)
    u = np.linspace(0, 1, n)
    k = float(cfg["figure4"].get("alternative_m_exponent", 4))
    up = np.column_stack([start[0] + u * (alt[0] - start[0]), start[1] + u * (alt[1] - start[1]),
                          start[2] + u ** k * (alt[2] - start[2])])
    bad = pd_.stability(up[:, 0], up[:, 1], up[:, 2], N, s, f) >= 1
    stretch = None
    if bad.any():
        i0, i1 = np.argmax(bad), len(bad) - 1 - np.argmax(bad[::-1])
        stretch = (up[i0], up[i1])
    worst = float(pd_.stability(down[:, 0], down[:, 1], down[:, 2], N, s, f).max())
    return down, idx, up, stretch, worst


def _arrows_2d(ax, path, at, color="k", scale=12, lw=1):
    """Arrowheads on a 2-D path (columns x, y) at the indices `at`."""
    for i in at:
        i = min(i, len(path) - 2)
        ax.annotate("", xy=path[i + 1], xytext=path[i],
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=scale), zorder=4)


def _evenly(path, n):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    return [int(np.searchsorted(d, d[-1] * k / (n + 1))) for k in range(1, n + 1)]


class Arrow3D(FancyArrowPatch):
    """Arrow between two points of a 3-D axis."""

    def __init__(self, a, b, **kw):
        super().__init__((0, 0), (0, 0), **kw)
        self._ab = np.array([a, b], float)

    def do_3d_projection(self, renderer=None):
        from mpl_toolkits.mplot3d import proj3d
        x, y, z = proj3d.proj_transform(*self._ab.T, self.axes.M)
        self.set_positions((x[0], y[0]), (x[1], y[1]))
        return np.min(z)


def _arrows_3d(ax, path, at, color="k", scale=12, zorder=6):
    for i in at:
        i = min(i, len(path) - 2)
        ax.add_artist(Arrow3D(path[i], path[i + 1], arrowstyle="-|>", color=color,
                              mutation_scale=scale, zorder=zorder))


def _point(ax, x, y, edge, z=None, s=50):
    kw = dict(s=s, color="k", edgecolor=edge, lw=2, zorder=7)
    if z is None:
        ax.scatter(x, y, **kw)
    else:
        ax.scatter(x, y, z, depthshade=False, **kw)


# --------------------------------------------------------------------------
# Fig. 4 panels
# --------------------------------------------------------------------------

def critical_surfaces(N=2000, s=0.05, f=0.8, g_lim=(1, 10), m_lim=(0.001, 1.0), n=200):
    """Type-I and Type-II surfaces as (g, q, m) grids, each built only over the part of the
    (q, m) plane where it lies within g_lim, so that its edges are smooth curves.

    Type I : g >= g_min  <=>  q m >= 1 / (sqrt(N) (f - g_min (1 - f)))   (g < f/(1-f) always)
    Type II: g <= g_max  <=>  a q^2 - (a + s^2) q + 1 <= 0,  a = m^2 (f + g_max^2 (1 - f))
    """
    u = np.linspace(0, 1, n)
    # Type I: for each m, q from q_min(m) to 0.99
    qm = 1 / (np.sqrt(N) * (f - g_lim[0] * (1 - f)))
    m = np.linspace(max(m_lim[0], qm / 0.99), m_lim[1], n)
    q0 = np.maximum(0.01, qm / m)
    Q1 = q0[None, :] + u[:, None] * (0.99 - q0[None, :])
    M1 = np.broadcast_to(m, Q1.shape)
    X1 = np.clip(pd_.g_type1(Q1, M1, N, f), *g_lim)
    # Type II: for each m (large enough), q between the two roots
    m = np.linspace(m_lim[0], m_lim[1], 4 * n)
    a = m ** 2 * (f + g_lim[1] ** 2 * (1 - f))
    disc = (a + s ** 2) ** 2 - 4 * a
    m, a, disc = m[disc > 0], a[disc > 0], disc[disc > 0]
    m, a, disc = (np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(m)), v) for v in (m, a, disc))
    lo = np.maximum(((a + s ** 2) - np.sqrt(disc)) / (2 * a), 0.01)
    hi = np.minimum(((a + s ** 2) + np.sqrt(disc)) / (2 * a), 0.99)
    Q2 = lo[None, :] + u[:, None] * (hi - lo)[None, :]
    M2 = np.broadcast_to(m, Q2.shape)
    X2 = np.clip(pd_.g_type2(Q2, M2, s, f), *g_lim)
    return (X1, Q1, M1), (X2, Q2, M2)


def panel_surfaces(ax, cfg, fs=12):
    """Fig. 4a: Type-I and Type-II critical surfaces, the planes at the g of the early and adult
    stages, the critical lines on those planes and the trajectory with its projection on the floor."""
    M, F = cfg["model"], cfg["figure4"]
    N, s, f = M["network"]["N"], M["sigma_sqrtN"], M["f"]
    gA, gB = F["g_early"], F["g_adult"]
    zlo, zhi = 0.001, 1.0
    y = np.linspace(1e-2, 0.99, 200)
    (X1, Y1, Z1), (X2, Y2, Z2) = critical_surfaces(N, s, f, g_lim=(1, 10), m_lim=(zlo, zhi))
    kw = dict(rcount=200, ccount=200, rasterized=True)   # surfaces as images inside the SVG (40000 facets each)
    ax.computed_zorder = False
    ax.plot_surface(X1, Y1, Z1, alpha=0.9, color=TYPE_COLORS[1], **kw)
    gq, gz = np.meshgrid(np.linspace(0, 1, 2), np.linspace(0, zhi, 2))
    for g0 in (gA, gB):
        ax.plot_surface(np.full(gq.shape, g0), gq, gz, alpha=0.25, color="black")

    # Type-I line on the early plane (front part solid, the part behind the surface faded)
    mI = pd_.m_type1(y, gA, N, f)
    ok = np.where((mI > zlo) & (mI < zhi))[0]
    k = 12
    ax.plot(np.full(k, gA), y[ok][:k], mI[ok][:k], "-k", zorder=5)
    ax.plot(np.full(len(ok) - k, gA), y[ok][k:], mI[ok][k:], "-k", alpha=0.5, zorder=5)
    # Type-II line on the adult plane
    mII = pd_.m_type2(y, gB, s, f)
    for half, a in ((y < 0.5, 1.0), (y >= 0.5, 0.5)):
        ok = half & (mII > zlo) & (mII < zhi)
        ax.plot(np.full(ok.sum(), gB), y[ok], mII[ok], ":k", alpha=a, zorder=5)

    ax.plot_surface(X2, Y2, Z2, alpha=0.9, color=TYPE_COLORS[0], **kw)

    # trajectory, drops to the floor and its projection
    down, idx, _, _, _ = trajectories(cfg)
    mids = _evenly(down, 6)
    ax.plot(*down.T, "-k", lw=1.5, zorder=6)
    _arrows_3d(ax, down, mids, color="k")
    floor = np.column_stack([down[:, :2], np.zeros(len(down))])
    ax.plot(*floor.T, "-", color="0.35", lw=1, zorder=5)
    _arrows_3d(ax, floor, mids, color="0.35", scale=10, zorder=5)
    stages = _stages(cfg)
    for name, p in stages.items():
        e = STAGE_EDGES.get(name, "k")
        ax.plot([p[0], p[0]], [p[1], p[1]], [0, p[2]], "--k", lw=0.8, zorder=5)
        ax.scatter(p[0], p[1], 0, s=8, color=e, depthshade=False, zorder=6)
        _point(ax, p[0], p[1], e, z=p[2])
    alt = _alternative_end(cfg)
    _point(ax, *alt[:2], ALT_POINT, z=alt[2])
    offsets = {"Early": (0.25, -0.05, -0.14), "Late": (-1.2, 0.0, 0.06), "Adult": (0.5, 0.0, 0.05)}
    for name, p in stages.items():
        dx, dy, dz = offsets.get(name, (0.3, 0, 0.05))
        ax.text(p[0] + dx, p[1] + dy, p[2] + dz, name, fontsize=fs + 2, zorder=8)

    ax.set_xlabel(r"$g$" + "\n" + "I/E ratio", fontsize=fs, labelpad=10)
    ax.set_ylabel(r"$q$" + "\n" + "Synaptic density", fontsize=fs, labelpad=15)
    ax.set_zlabel(r"$\mu_E \cdot \sqrt{N}$", fontsize=fs, labelpad=20)
    ax.set_xlim(1, 10)
    ax.set_ylim(0, 1)
    ax.set_zlim(0, zhi)
    ax.tick_params(labelsize=fs)
    ax.view_init(elev=30, azim=-100)
    ax.set_box_aspect(aspect=None, zoom=0.85)


def surfaces_legend(fig_or_ax, fs=12, **kw):
    handles = [Patch(color=TYPE_COLORS[1], label="Type I"), Patch(color=TYPE_COLORS[0], label="Type II")]
    leg = fig_or_ax.legend(handles=handles, fontsize=fs, frameon=False, title="Critical surface", **kw)
    leg.get_title().set_fontsize(fs)
    return leg


def panel_slice(ax, cfg, which, fs=10):
    """Fig. 4a insets: the (q, muE sqrt(N)) plane at the g of the early stage (Type-I line) or of the
    adult stage (Type-II line, which = "Adult"), unstable region in grey and the points on that plane."""
    M, F = cfg["model"], cfg["figure4"]
    N, s, f = M["network"]["N"], M["sigma_sqrtN"], M["f"]
    stages = _stages(cfg)
    q = np.linspace(1e-2, 0.99, 400)
    if which == "Early":
        m = pd_.m_type1(q, F["g_early"], N, f)
        ok = (m > 0.001) & (m < 1)
        ax.plot(q[ok], m[ok], "-k")
        ax.fill_betweenx(m[ok], q[ok], 1, color="black", alpha=0.25)
        ax.text(0.4, 0.7, "Unstable", fontsize=fs)
        _point(ax, stages["Early"][1], stages["Early"][2], STAGE_EDGES["Early"], s=30)
        title = "Fix g at Early stage"
    else:
        m = pd_.m_type2(q, F["g_adult"], s, f)
        ok = (m > 0.001) & (m < 1)
        ax.plot(q[ok], m[ok], ":k")
        ax.fill_between(q[ok], m[ok], 1, color="black", alpha=0.25)
        _point(ax, stages["Adult"][1], stages["Adult"][2], STAGE_EDGES["Adult"], s=30)
        alt = _alternative_end(cfg)
        _point(ax, alt[1], alt[2], ALT_POINT, s=30)
        title = "Fix g at Adult"
    ax.set_title(title, fontsize=fs, pad=2)
    ax.set_xlim(0, 1)
    ax.set_ylim(0.001, 1)
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("q", fontsize=fs)
    ax.set_ylabel(r"$\mu_E\cdot\sqrt{N}$", fontsize=fs)
    ax.tick_params(labelsize=fs)


def panel_qg(ax, cfg, fs=12, legends=True, alternative=True, label=True):
    """Fig. 4b: critical lines in the (g, q) plane for several muE sqrt(N), the g of the early and
    adult stages, and the two trajectories (alternative=False: only the developmental one;
    label=False: without its "Neuronal development" label)."""
    M, F = cfg["model"], cfg["figure4"]
    N, s, f = M["network"]["N"], M["sigma_sqrtN"], M["f"]
    ms = F["muE_curves"]
    cols = plt.cm.coolwarm(np.linspace(0.2, 0.2 + 0.8 * 8 / 9, len(ms)))   # the colours of the article
    gI = np.linspace(0, 3.999, 400)
    qII = np.linspace(0.01, 0.99, 400)
    for m, c in zip(ms, cols):
        ax.plot(pd_.g_type2(qII, m, s, f), qII, ":", color=c, lw=2)
        ax.plot(gI, pd_.q_type1(gI, m, N, f), "-", color=c, lw=2, label=f"{m:g}")
    for g0, name in ((F["g_early"], "Early"), (F["g_adult"], "Adult")):
        ax.axvline(g0, color="black", ls="-.", lw=2)
        ax.text(g0 + 0.1, 0.925, name, fontsize=fs + 2)

    down, idx, up, stretch, _ = trajectories(cfg)
    # cross: the increasing-q trajectory is not biologically plausible (synaptic pruning makes the
    # network sparser with age); figure4.cross_at = [g, q], or "auto": the middle of the trajectory
    at = F.get("cross_at", "auto")
    cross = at if at not in ("auto", None) else up[len(up) // 2][:2]
    if stretch is not None:
        import warnings
        warnings.warn(f"the increasing-q trajectory is unstable from g = {stretch[0][0]:.2f} to "
                      f"{stretch[1][0]:.2f}: raise figure4.alternative_m_exponent")
    ax.plot(down[:, 0], down[:, 1], "-", color="0.35", lw=1.5, zorder=4)
    _arrows_2d(ax, down[:, :2], _evenly(down[:, :2], 6), color="0.35")
    if alternative:
        ax.plot(up[:, 0], up[:, 1], "--", color=ALT_COLOR, lw=1.5, zorder=4)
        _arrows_2d(ax, up[:, :2], _evenly(up, 4), color=ALT_COLOR)
        if cross is not None:
            ax.plot(cross[0], cross[1], "x", color=ALT_COLOR, ms=22, mew=4, zorder=6)
    for name, p in _stages(cfg).items():
        _point(ax, p[0], p[1], STAGE_EDGES.get(name, "k"))
    if alternative:
        _point(ax, *_alternative_end(cfg)[:2], ALT_POINT)
    # label along the developmental trajectory, below its descending part
    st = _stages(cfg)
    a, b = (st["Late"], st["Adult"]) if {"Late", "Adult"} <= set(st) else (down[0], down[-1])
    mid = 0.5 * (a[:2] + b[:2])
    if label:
        ax.text(mid[0] - 1.15, mid[1] - 0.16, "Neuronal\ndevelopment", fontsize=fs + 2, rotation=-35,
                rotation_mode="anchor", ha="center", va="center")

    ax.set_xlim(1, 10)
    ax.set_ylim(0, 1)
    ax.tick_params(labelsize=fs)
    ax.set_xlabel("g\nI/E ratio", fontsize=fs)
    ax.set_ylabel("q\nSynaptic density", fontsize=fs)
    if legends:
        style = [Line2D([0], [0], color="black", lw=2, ls="-", label="Type I"),
                 Line2D([0], [0], color="black", lw=2, ls=":", label="Type II")]
        leg1 = ax.legend(handles=style, title="Criticality", loc="upper left", bbox_to_anchor=(1.0, 0.95),
                         frameon=False, fontsize=fs - 1, title_fontsize=fs - 1)
        ax.add_artist(leg1)
        leg1.set_clip_on(False)            # otherwise left out of the saved bounding box
        ax.legend(title=r"$\mu_E\cdot \sqrt{N}$", loc="upper left", bbox_to_anchor=(1.0, 0.6),
                  frameon=False, fontsize=fs - 1, title_fontsize=fs - 1)


def panel_pruning(ax, cfg, fs=12):
    """Fig. 4c: schematic connectivity across age. Each stage sits where the curve has its q; the
    developmental trajectory of (a) and (b) follows this curve (see _developmental_path)."""
    t = np.linspace(0, 10, 2000)
    ax.plot(t, pruning_curve(t), "-k")
    st = _stages(cfg)
    place = {"Early": (0.15, -0.06, "left", "top"), "Late": (0.0, 0.05, "center", "bottom"),
             "Adult": (0.2, 0.03, "left", "bottom")}
    for name, age in stage_ages(cfg).items():
        _point(ax, age, st[name][1], STAGE_EDGES.get(name, "k"), s=60)
        dx, dy, ha, va = place.get(name, (0, 0.05, "center", "bottom"))
        ax.text(age + dx, st[name][1] + dy, name, fontsize=fs + 2, ha=ha, va=va)
    ax.axvspan(0, 0.6, color="blue", alpha=0.15)
    ax.axvline(0.65, color="k", ls="--")
    ax.text(0.03, 0.7, "Pre", fontsize=fs - 4)
    ax.text(0.8, 0.7, "Post-natal", fontsize=fs - 4)
    ax.text(0.75, 0.015, "P0", fontsize=fs)
    ax.text(2.2, 0.08, "Synaptic\nPruning", fontsize=fs)
    ax.annotate("", xy=(5.9, 0.155), xytext=(4.3, 0.155),
                arrowprops=dict(arrowstyle="-|>", color="k", lw=1.5, mutation_scale=20))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 0.75)
    ax.set_xticklabels([])
    ax.set_xlabel("Age", fontsize=fs + 2)
    ax.set_ylabel("q\nSynaptic density", fontsize=fs + 2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=fs)


def figure4(cfg):
    """The whole Fig. 4 as one figure (panels a with its insets, b and c)."""
    fs = 15
    fig = plotting.figure(figsize=(30 * CM, 18 * CM))
    ax3 = fig.add_axes([-0.05, -0.07, 0.63, 0.82], projection="3d")
    panel_surfaces(ax3, cfg, fs=fs)
    ins_e = fig.add_axes([0.14, 0.80, 0.125, 0.18])
    panel_slice(ins_e, cfg, "Early", fs=fs - 3)
    ins_a = fig.add_axes([0.35, 0.745, 0.125, 0.18])
    panel_slice(ins_a, cfg, "Adult", fs=fs - 3)
    axb = fig.add_axes([0.585, 0.455, 0.31, 0.525])
    panel_qg(axb, cfg, fs=fs)
    axc = fig.add_axes([0.585, 0.05, 0.31, 0.27])
    panel_pruning(axc, cfg, fs=fs)
    surfaces_legend(fig, fs=fs + 1, loc="upper left", bbox_to_anchor=(-0.012, 0.76), handlelength=1.6,
                    borderaxespad=0.2)
    for x, y, t in ((0.0, 0.775, "(a)"), (0.49, 0.965, "(b)"), (0.49, 0.335, "(c)")):
        fig.text(x, y, t, fontsize=fs + 2)

    # arrows from the top of the two planes of (a) to the insets
    from mpl_toolkits.mplot3d import proj3d
    fig.draw_without_rendering()
    renderer = fig._get_renderer()
    to_fig = fig.transFigure.inverted()
    F = cfg["figure4"]
    for g0, ins in ((F["g_early"], ins_e), (F["g_adult"], ins_a)):
        x, y, _ = proj3d.proj_transform(g0, 1.0, 1.0, ax3.M)
        start = to_fig.transform(ax3.transData.transform((x, y)))
        bb = ins.get_tightbbox(renderer).transformed(fig.transFigure.inverted())
        end = (bb.x0 + 0.4 * bb.width, bb.y0 - 0.01)
        start = (start[0], start[1] + 0.01)
        fig.add_artist(FancyArrowPatch(start, end, transform=fig.transFigure, arrowstyle="-|>",
                                       mutation_scale=20, lw=2, color="k"))
    return fig


def figure4_panels(cfg):
    """{name: figure}: the whole figure and each panel on its own (for Inkscape)."""
    out = {"fig4": figure4(cfg)}
    fig = plotting.figure(figsize=(15 * CM, 15 * CM))
    ax = fig.add_subplot(111, projection="3d")
    panel_surfaces(ax, cfg)
    surfaces_legend(ax, fs=12, loc="upper left")
    out["fig4a_surfaces"] = fig
    for w in ("Early", "Adult"):
        fig, ax = plotting.subplots(figsize=(5 * CM, 4.5 * CM))
        panel_slice(ax, cfg, w)
        out[f"fig4a_slice_{w.lower()}"] = fig
    fig, ax = plotting.subplots(figsize=(10 * CM, 10 * CM))
    panel_qg(ax, cfg)
    out["fig4b_qg"] = fig
    fig, ax = plotting.subplots(figsize=(10 * CM, 5 * CM))
    panel_pruning(ax, cfg)
    out["fig4c_pruning"] = fig
    return out


# --------------------------------------------------------------------------
# Fig. 5
# --------------------------------------------------------------------------

def figure5(cfg, df, m=None):
    """PID across the (g, q) plane at muE sqrt(N) = m (default phase_diagram.figure5.muE_sqrtN):
    rows = source sizes, columns = MI, Red, Un, Syn. One colour scale per column, from the minimum
    and maximum over all source sizes at that muE. Returns (figure, muE sqrt(N) used)."""
    P = cfg["phase_diagram"]
    F5 = P["figure5"]
    m = F5["muE_sqrtN"] if m is None else m
    N, s, f = P["N"], P["sigma_sqrtN"], cfg["model"]["f"]
    d, m = pd_.select_muE(df, m)
    atoms = ["MI", "Red", "Un", "Syn"]
    labels = [r"$\left\langle \text{MI}(\mathbf{X}_{(1)},\mathbf{X}_{(2)};\mathbf{X}_{T}) \right\rangle$",
              r"$\left\langle \text{RED} \right\rangle$", r"$\left\langle \text{UN} \right\rangle$",
              r"$\left\langle \text{SYN} \right\rangle$"]
    lim = {a: (d[a].min(), d[a].max()) for a in atoms}
    sizes = [S for S in F5["source_sizes"] if S in set(d.S)]
    fs = 8
    w, h = F5["size_cm"]
    fig = plotting.figure(figsize=(w * CM, h * CM))
    gs = fig.add_gridspec(len(sizes) + 1, 4, hspace=0.3, wspace=0.1, height_ratios=[0.1] + [1] * len(sizes))
    gI = np.linspace(0, 3.999, 400)
    qI = pd_.q_type1(gI, m, N, f)
    qII = np.linspace(0.01, 0.99, 400)
    gII = pd_.g_type2(qII, m, s, f)
    # model stages with this mean coupling (Figs. 3 and 4b), marked with a star (phase_diagram.mark_stages)
    stages = []
    if P.get("mark_stages", True):
        pts = cfg["model"]["points"]
        for name, k in cfg["figure4"]["stages"].items():
            pt = pts.get(k, pts.get(str(k)))
            if pt is not None and abs(float(pt["muE_sqrtN"]) - m) < 0.01:
                stages.append((name, pt))
    for j, S in enumerate(sizes):
        dS = d[d.S == S]
        for i, a in enumerate(atoms):
            ax = fig.add_subplot(gs[j + 1, i])
            ax.scatter(dS.g, dS.q, c=dS[a], marker="s", cmap=F5["cmap"], s=4, vmin=lim[a][0], vmax=lim[a][1])
            ax.fill_between(gI, np.minimum(qI, 1), 1, where=qI < 1, color="gray", alpha=0.25)
            ax.fill_betweenx(qII, gII, 10, where=np.isfinite(gII), color="gray", alpha=0.25)
            first = j == 0 and i == 0
            for name, pt in stages:
                ax.plot(abs(pt["g"]), pt["q"], ls="none", marker="*", ms=7, mfc="white", mec="k", mew=0.7, zorder=4,
                        label=f"{name.lower()} stage" if first else None)
            ax.plot(gII, qII, ":k", zorder=3, label="Type II" if first else None)
            ax.plot(gI, qI, "-k", zorder=3, label="Type I" if first else None)
            if first:
                h, lab = ax.get_legend_handles_labels()
                order = sorted(range(len(lab)), key=lambda i: ("Type I", "Type II").index(lab[i])
                               if lab[i] in ("Type I", "Type II") else 2)
                leg = ax.legend([h[i] for i in order], [lab[i] for i in order], loc=(-1, 1.2), fontsize=fs,
                                frameon=False, title="Critical lines")
                leg.get_title().set_fontsize(fs)
            ax.set_xlim(1, 10)
            ax.set_ylim(0, 1)
            ax.tick_params(labelsize=fs)
            if i:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel("q", fontsize=fs)
                ax.set_title("(" + "abcdefgh"[j] + ")", x=-0.35, y=0.9, fontsize=fs + 1)
            if j < len(sizes) - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("g", fontsize=fs)
    for i, a in enumerate(atoms):
        cax = fig.add_subplot(gs[0, i])
        sm = plt.cm.ScalarMappable(norm=mcolors.Normalize(*lim[a]), cmap=F5["cmap"])
        cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
        cb.set_label(labels[i], fontsize=fs)
        cb.ax.tick_params(labelsize=fs)
        cb.ax.xaxis.set_ticks_position("top")
        cb.ax.xaxis.set_label_position("top")
    return fig, m


def figure5_panels(cfg, df):
    """{name: figure}: Fig. 5 and the same figure at the muE sqrt(N) of
    phase_diagram.supplementary_muE_sqrtN."""
    P = cfg["phase_diagram"]
    out = {}
    fig, _ = figure5(cfg, df)
    out["fig5_pid_phase_diagram"] = fig
    for m in P.get("supplementary_muE_sqrtN") or []:
        fig, used = figure5(cfg, df, m)
        if abs(used - float(m)) > 0.01:
            import warnings
            warnings.warn(f"phase diagram: no simulations at muE*sqrt(N) = {m:g}; drawn at the closest, {used:g}")
        out[f"supp_pid_phase_diagram_muE_{used:g}"] = fig
    return out
