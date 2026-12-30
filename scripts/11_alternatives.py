"""Step 11 - What the network does and what the input does (Supplementary, Intrinsic mechanisms and input-based
alternatives).

For each feature of the data there is an intrinsic explanation, the position of the network relative to the two
critical surfaces, and an explanation based on the input. This step runs the tests that tell them apart
(results/alternatives/):
  fov.npz             a field of view of 400 neurons of the early stage (all input groups): functional
                      communities detected as in the data, correlation matrix and simulated activity
  community_separation.csv   cohesion of the input groups in a field of view at each stage, as defined for
                      the data communities (compare: 06_figures.py --only supp_modularity)
  dominant_mode.csv   the early dominant mode from Type-I proximity (early network) or from structured input to
                      networks further from Type-I criticality (lower q): a common input to one input group, the
                      input patterns, or both; correlations, spectrum, mutual information, variance share of the
                      common input, and the time scale of the leading correlation mode
  dominant_references.csv   the early network near Type-I criticality with each part of its background
  synergy.csv         early synergy of large groups for each part of the background, and for input patterns
                      of different profiles (number of sources, decay of their strengths, sparse projections,
                      total strength)
  robustness.csv      the three model stages for variations of every detail of the structured background
  families.csv        input patterns of different families (profile of the strengths of the sources) at the
                      early and late stages; families_spectra.csv: their eigenvalue spectra
Settings in supplementary_alternatives (config.yaml). Draw with:
python scripts/06_figures.py --only supp_alternatives
Several hours from scratch, mostly community detection (about 25 s per network and case; the detections are kept in
results/model_communities, so a rerun is much faster). --part runs only some of them.

Usage: python scripts/11_alternatives.py [--overwrite] [--part fov dominant_mode synergy robustness families]
"""
from _common import parse, parser
from devcrit import alternatives

PARTS = ["fov", "dominant_mode", "synergy", "robustness", "families"]
p = parser(__doc__)
p.add_argument("--part", nargs="+", choices=PARTS, default=PARTS, help="only these parts")
args, cfg = parse(p)
cols = ["mean_corr", "std_corr", "l1_over_l2", "Red_S49", "UN_S49", "Syn_S49", "Joint_S49"]

if "fov" in args.part:
    alternatives.fov_simulation(cfg, overwrite=args.overwrite)
    cs = alternatives.community_separation(cfg, overwrite=args.overwrite)
    print(cs.groupby("stage", sort=False)[["cohesion", "within", "between"]].mean().round(3).to_string())
if "dominant_mode" in args.part:
    d = alternatives.dominant_mode(cfg, overwrite=args.overwrite)
    print(alternatives.dominant_references(cfg, overwrite=args.overwrite).round(3).to_string(index=False))
    print(d[["network", "row", "x", "community_tau", "lambda_out", "mean_corr", "std_corr", "l1_over_l2", "Joint_S49",
           "common_share", "tau_pc1", "tau_pc2to5", "tau_ratio"]]
          .round(3).to_string(index=False))
if "synergy" in args.part:
    sy = alternatives.synergy(cfg, overwrite=args.overwrite)
    print(sy[["part", "network", "case", "Red_S49", "UN_S49", "Syn_S49", "Joint_S49", "l1_over_l2"]].round(3).to_string(index=False))
if "robustness" in args.part:
    r = alternatives.robustness(cfg, overwrite=args.overwrite)
    print(r[["variant", "stage"] + cols].round(3).to_string(index=False))
if "families" in args.part:
    fa, _ = alternatives.families(cfg, overwrite=args.overwrite)
    print(fa[["family", "stage"] + cols].round(3).to_string(index=False))
