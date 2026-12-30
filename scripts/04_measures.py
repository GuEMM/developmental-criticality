"""Step 4 - Correlation and spectral measures per subject, day and community (Figs. 1-2).

For every analysed group and, as a control, for all cells: averages over 30 random subsets of 100 neurons of the eigenvalue spectrum and IPR of the
correlation matrix, synchrony measure chi^2, mean and std of the pairwise correlations (also corrected for sampling
noise) and number of modes above the noise level. Adult planes: averaged over 1200-s segments.
Writes results/measures/measures_per_day.csv (one row per group) and spectra_per_day.npz.

Usage: python scripts/04_measures.py [--overwrite]
"""
from _common import parse
from devcrit import pipeline

args, cfg = parse(__doc__)
df = pipeline.run_measures(cfg, overwrite=args.overwrite)
print(df[["group", "subject", "plane", "community", "n_cells", "chi2", "ipr_max", "mean_corr", "std_corr_corrected",
          "n_modes"]]
      .to_string(index=False))
