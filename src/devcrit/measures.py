"""Measures of one group of neurons, averaged over random sets of N neurons (Figs. 1 and 2)."""

import numpy as np

from . import coarse, spectral


def null_spectrum(xc, n_shuffles, rng):
    """What finite sampling alone gives when the neurons are independent but keep their own dynamics: the
    coarse-grained series of each neuron is shifted circularly by an independent random lag, n_shuffles times.
    Returns the eigenvalues of the correlation matrix (descending), (n_shuffles, n), and the pairwise
    correlations, (n_shuffles, n_pairs), of the shifted data."""
    T = xc.shape[1]
    eig, pairs = [], []
    for _ in range(n_shuffles):
        xs = np.array([np.roll(x, rng.integers(1, T)) for x in xc])
        c = np.corrcoef(xs)
        eig.append(np.sort(np.linalg.eigvalsh(c))[::-1])
        pairs.append(spectral.offdiag(c))
    return np.array(eig), np.array(pairs)


def community_measures(segments, community, n_neurons, n_subsets, frame_rate, window_s, rng, noise_shuffles, noise_rng):
    """Spectral and correlation measures of one group of neurons.

    segments:  list of (n_cells, n_frames) arrays of deconvolved activity: one segment for the developmental
               data (first 1200 s), several consecutive 1200-s segments for the adult data. The measures of
               each set are averaged over segments.
    community: positions (rows of the segments) of the neurons of the group.
    n_subsets random sets of n_neurons neurons are drawn with `rng`; the shifts of the noise level with
    `noise_rng` (noise_shuffles of them per set and segment).

    Returns a dict with:
      eigvals, ipr        mean eigenvalues of the correlation matrix (descending) and mean IPR of their eigenvectors
      pair_corr           pairwise correlations of every set (for the histograms)
      chi2, ipr_max, mean_corr, std_corr
      null_eigvals        mean eigenvalues of the shifted data
      noise_edge          largest eigenvalue over the shifts (mean over sets)
      n_modes             eigenvalues above noise_edge (mean over sets): collective modes above the noise level
      lambda1_over_noise  first eigenvalue / noise_edge
      mean_corr_null, std_corr_null   mean (about 0) and std of the correlations of the shifted data. The std is
                          the sampling noise of a correlation whose true value is 0, 1/sqrt(T_eff), with T_eff the
                          effective number of independent samples (slow calcium dynamics included)
      std_corr_noise      sampling noise of delta c at the observed correlations. The sampling error of a
                          correlation rho is about (1 - rho^2) / sqrt(T_eff) (Fisher), which gives
                          std_corr_null * sqrt(mean over pairs of (1 - c_ij^2)^2)
      std_corr_corrected  delta c*, delta c without the sampling noise: sqrt(std_corr^2 - std_corr_noise^2)
    """
    community = np.asarray(community)
    eig_s, ipr_s, chi2_s, corr_s = [], [], [], []
    null_s, edge_s, modes_s, null_pairs_s = [], [], [], []
    for _ in range(n_subsets):
        sel = rng.choice(community, n_neurons, replace=False)
        eig, ipr, chi2, corrs, null, edges, modes, null_pairs = [], [], [], [], [], [], [], []
        for seg in segments:
            cov, corr, xc = coarse.long_time_covariance(seg[sel, :], frame_rate, window_s)
            w, v = spectral.sorted_eig(corr)
            ns, npairs = null_spectrum(xc, noise_shuffles, noise_rng)
            edge = ns[:, 0].max()
            eig.append(w)
            ipr.append(spectral.inverse_participation_ratio(v))
            chi2.append(spectral.synchrony_chi2(cov))
            corrs.append(spectral.offdiag(corr))
            null.append(ns.mean(axis=0))
            edges.append(edge)
            modes.append(np.sum(w > edge))
            null_pairs.append(npairs)
        eig_s.append(np.mean(eig, axis=0))
        ipr_s.append(np.mean(ipr, axis=0))
        chi2_s.append(np.mean(chi2))
        corr_s.append(np.mean(corrs, axis=0))
        null_s.append(np.mean(null, axis=0))
        edge_s.append(np.mean(edges))
        modes_s.append(np.mean(modes))
        null_pairs_s.append(np.mean(null_pairs, axis=0).ravel())     # averaged over segments, as the correlations

    pair_corr = np.concatenate(corr_s)
    null_corr = np.concatenate(null_pairs_s)
    eigvals, ipr = np.mean(eig_s, axis=0), np.mean(ipr_s, axis=0)
    std_corr, std_null = float(np.std(pair_corr)), float(np.std(null_corr))
    std_noise = std_null * float(np.sqrt(np.mean((1 - pair_corr ** 2) ** 2)))
    return dict(
        eigvals=eigvals, ipr=ipr, pair_corr=pair_corr,
        chi2=float(np.mean(chi2_s)), ipr_max=float(ipr[0]),
        mean_corr=float(np.mean(pair_corr)), std_corr=std_corr,
        null_eigvals=np.mean(null_s, axis=0), noise_edge=float(np.mean(edge_s)), n_modes=float(np.mean(modes_s)),
        lambda1_over_noise=float(eigvals[0] / np.mean(edge_s)),
        mean_corr_null=float(np.mean(null_corr)), std_corr_null=std_null, std_corr_noise=std_noise,
        std_corr_corrected=float(np.sqrt(max(std_corr ** 2 - std_noise ** 2, 0.0))),
    )
