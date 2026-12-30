"""Step 5 - Partial information decomposition on the data (Fig. 6, data panels).

Gaussian MMI-PID of each analysed community, on the days listed in pid.ages and on every
adult plane: 30 random sets of 100 neurons, target = most correlated neuron, 1000 random
pairs of source groups per size, plugin and shuffle-corrected (20 circular shifts) estimates.
Writes results/pid/pid_per_day_S<size>.csv. Slow for source size 49.

Usage: python scripts/05_pid.py [--source-sizes 1 49] [--overwrite]
"""
from _common import parse, parser
from devcrit import pipeline

p = parser(__doc__)
p.add_argument("--source-sizes", nargs="+", type=int, default=None, help="default: pid.source_sizes")
args, cfg = parse(p)
pipeline.run_pid(cfg, source_sizes=args.source_sizes, overwrite=args.overwrite)
