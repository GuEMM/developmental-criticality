"""Step 3 - Functional communities (consensus of 50 Louvain runs).

Developmental data: one detection per subject and day. Adult data: one detection per imaging plane.
Writes results/communities/per_day/<subject>_P<age>.json, communities/adult/*.json and
communities/summary_per_day.csv (sizes, modes above the noise level, decision, number of analysed groups).

Usage: python scripts/03_communities.py [--overwrite]
"""
from _common import parse
from devcrit import pipeline

args, cfg = parse(__doc__)
print(pipeline.run_communities(cfg, overwrite=args.overwrite).to_string(index=False))
