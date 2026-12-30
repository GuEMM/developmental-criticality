"""Eigenvalues, participation ratio and synchrony of the correlation structure of a group of neurons (Methods)."""

import numpy as np


def sorted_eig(corr):
    """Eigenvalues (descending) and eigenvectors (columns) of a symmetric matrix."""
    w, v = np.linalg.eigh(corr)
    order = np.argsort(w)[::-1]
    return w[order], v[:, order]


def inverse_participation_ratio(eigvecs):
    """IPR of each (unit-norm) eigenvector; 1/N for a fully delocalized mode."""
    return np.sum(np.abs(eigvecs) ** 4, axis=0)


def synchrony_chi2(cov):
    """Fraction of total variance along the uniform direction u = 1/sqrt(N).

    This is the synchrony measure chi^2 of the figures ("neuron coherence" in Golomb & Rinzel 1994,
    Physica D 72:259, Eq. 2.10): Var[population mean] / mean single-neuron variance.
    """
    n = cov.shape[0]
    u = np.ones(n) / np.sqrt(n)
    return float(u @ cov @ u / np.trace(cov))


def offdiag(m):
    return m[np.triu_indices_from(m, k=1)]
