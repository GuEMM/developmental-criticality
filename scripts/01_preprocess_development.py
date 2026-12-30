"""Step 1 - Developmental data: dF/F, noise level, deconvolution and cell selection.

For every subject and recording day (Majnik et al. dataset): neuropil correction
(Fc = F - 0.8 Fneu), dF/F with a running 8th-percentile baseline (20 s), noise level nu,
Suite2p OASIS deconvolution (GCaMP8m, tau = 0.4 s); then the ROIs valid on every day.

Writes results/development/preprocessed/<subject>/P<age>_{dff,fspk}.npy,
results/development/selection/<subject>.npz and selection/summary.csv.

From the preprocessed files (--from-dfspk): the cells kept on each day are read from
Selected_data_Majnik.m (paths.selected_cells) and the dfspk_Sub_<subject>_day_<age>_.npy
files (paths.development_fspk) are used as deconvolved activity, read in place.

Usage: python scripts/01_preprocess_development.py [--subjects jm031 ...] [--skip-deconvolution] [--overwrite]
       python scripts/01_preprocess_development.py --from-dfspk
"""
from _common import parse, parser
from devcrit import pipeline

p = parser(__doc__)
p.add_argument("--subjects", nargs="*", default=None)
p.add_argument("--skip-deconvolution", action="store_true")
p.add_argument("--from-dfspk", action="store_true", help="start from the dfspk_ files (no raw data)")
args, cfg = parse(p)
if args.from_dfspk:
    print(pipeline.select_from_files(cfg, args.subjects).to_string(index=False))
else:
    summary = pipeline.run_preprocessing(cfg, args.subjects, args.skip_deconvolution, args.overwrite)
    print(summary[["subject", "age", "n_rois", "n_zero_variance", "n_kept", "n_kept_if_threshold_10",
                   "n_on_all_days", "measured_frame_rate_hz"]].to_string(index=False))
