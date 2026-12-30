"""Step 2 - Adult data: cell selection from the public dataset (if present), and check.

If paths.adult_raw exists (the Pachitariu et al. 2026 dataset, doi:10.25378/janelia.27854448: one
folder per subject with sp.npy, snr.npy, iplane.npy, xpos.npy, ypos.npy), the cells with
SNR > adult.snr_threshold of every imaging plane are selected and saved in paths.adult_fspk
(dfspk_Sub_<subject>_day_55_plane_<p>_.npy) with their positions in paths.adult_positions;
existing files are kept unless --overwrite. Then the selected recordings are checked:
results/adult/recordings.csv with, for each subject and plane, the number of cells, duration,
number of 1200-s segments, and whether the positions file has one position per cell.

Usage: python scripts/02_check_adult_data.py [--config config.yaml] [--overwrite]
"""
from _common import parse
from devcrit import pipeline

args, cfg = parse(__doc__)
if cfg["paths"].get("adult_raw") is not None and cfg["paths"]["adult_raw"].exists():
    print(pipeline.preprocess_adult(cfg, overwrite=args.overwrite).to_string(index=False))
else:
    print("no adult raw data (paths.adult_raw): using the selected files in", cfg["paths"]["adult_fspk"])
print(pipeline.check_adult_data(cfg).to_string(index=False))
