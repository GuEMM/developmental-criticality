"""Figures that Jupyter does not show on its own.

The plotting functions create their figures here instead of with plt.subplots / plt.figure.
Each figure is created with pyplot (so Jupyter's inline display is set up and display(fig)
works) and closed right away, so %matplotlib inline does not show it at the end of the cell:
a notebook shows a figure only when it calls display(fig); scripts only save them.
Closed figures can still be drawn, displayed and saved.
"""

import matplotlib.pyplot as plt
import numpy as np


def figure(figsize=None):
    fig = plt.figure(figsize=figsize)
    plt.close(fig)
    return fig


def subplots(nrows=1, ncols=1, figsize=None, squeeze=True, **kwargs):
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=squeeze, **kwargs)
    plt.close(fig)
    return fig, axes


def show(fig, dpi=110):
    """Show a figure in a notebook as a PNG image. Does not depend on matplotlib's inline
    backend being set up (display(fig) does, and can print only '<Figure size ...>')."""
    import io
    b = io.BytesIO()
    fig.savefig(b, format="png", dpi=dpi, bbox_inches="tight")
    try:
        from IPython.display import Image, display
    except ImportError:                       # not in a notebook
        print(f"[figure {fig.get_size_inches().round(2).tolist()} in]")
        return
    display(Image(data=b.getvalue(), format="png"))


def pm(mean, std, min_decimals=2, max_decimals=4, latex=True):
    """'mean ± std' with the std rounded to its first significant digit (at least min_decimals
    decimals) and the mean to the same decimals. A zero or undefined std (a single value) gives the
    mean alone; a std needing more than max_decimals decimals is written as a power of ten."""
    import math
    sign = r" \pm " if latex else " ± "
    if std is None or not np.isfinite(std) or std == 0:
        return f"{mean:.{min_decimals}f}"
    std = float(f"{abs(std):.1g}")                # one significant digit (0.0096 -> 0.01)
    e = int(math.floor(math.log10(std)))
    d = max(min_decimals, -e)
    if d <= max_decimals:
        return f"{mean:.{d}f}{sign}{std:.{d}f}"
    m = round(std / 10 ** e)
    s = rf"{m}\times10^{{{e}}}" if latex else f"{m}e{e}"
    return f"{mean:.{max_decimals}f}{sign}{s}"
