"""Step 10 - Structured background (Supplementary, Development under a structured background).

The model of Figs. 3 and 6 receives, besides private noise, a shared input whose strength fades with age
(model.background). This step runs the tests of the Supplementary section (results/background/):
  scenarios.csv    the model along the developmental trajectory with the input fading as in the model,
                   kept at its early strength, or absent (same networks and input structure)
  input_only.csv   the early network driven by the early input at increasing strength (up to 1000 times),
                   and the late and adult networks with the early input: can the input alone decorrelate?
  communities.csv  functional communities of the early stage detected and accepted as in the data
The comparison of the model stages with the data (with and without background) is computed by
scripts/09_shared_structure.py --model. Draw with: python scripts/06_figures.py --only supp_background
One to two hours from scratch, mostly community detection (kept in results/model_communities).

Usage: python scripts/10_structured_background.py [--overwrite]
"""
from _common import parse
from devcrit import background

args, cfg = parse(__doc__)
cols = ["scale", "mean_corr", "std_corr", "l1_over_l2", "Red_S49", "Syn_S49", "Joint_S49"]
io = background.input_only(cfg, overwrite=args.overwrite)
print(io.groupby(["stage", "balanced", "relative_strength"], sort=False)[["mean_corr", "std_corr", "l1_over_l2", "input_share"]]
      .mean().round(3).to_string())
cm = background.communities(cfg, overwrite=args.overwrite)
print(cm.round(3).to_string(index=False))
sc = background.scenarios(cfg, overwrite=args.overwrite)
print(sc.groupby(["scenario", "point", "label"], sort=False)[[c for c in cols if c in sc]].mean().round(3).to_string())
