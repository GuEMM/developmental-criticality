"""Step 8 - Model: measures along the developmental trajectory of Fig. 4 (Supplementary).

n_points points on the trajectory (Early, Late and Adult among them), n_networks independent
networks at each; for each network the exact long-time covariance and, on random sets of
n_record neurons, the measures of Fig. 2 (synchrony chi^2, IPR, mean and std of the correlations).
With --pid, also the PID of the same networks (Red, Un, Syn, MI for each size in
pid.source_sizes; about 2 s more per network).
Settings: supplementary_trajectory in config.yaml. About 3 s per network for N = 2000.
Saves results/model_trajectory/measures.csv, pid.csv (and points.csv); a rerun only adds what is missing.
Draw with: python scripts/06_figures.py --only supp_trajectory

Usage: python scripts/08_model_trajectory.py [--pid] [--overwrite]
"""
from _common import parse, parser
from devcrit import trajectory

p = parser(__doc__)
p.add_argument("--pid", action="store_true", help="also the PID of every network")
args, cfg = parse(p)
df = trajectory.run(cfg, overwrite=args.overwrite)
print(df.groupby(["condition", "point", "label"], sort=False)[list(trajectory.MEASURES)].median().round(4).to_string())
if args.pid:
    dp = trajectory.run_pid(cfg, overwrite=args.overwrite)
    print(dp.groupby(["S", "condition", "point", "label"], sort=False)[list(trajectory.PID_ATOMS)].median().round(4).to_string())
