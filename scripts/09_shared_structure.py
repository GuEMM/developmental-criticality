"""Step 9 - Collective modes within the analysed groups (Supplementary).

On random sets of 100 neurons of every analysed group (the communities and coarse-grained activity of the
measures and the PID): mean and standard deviation of the pairwise correlations, lambda_1, lambda_2 and their
ratio. One CSV per coarse-graining window
(shared_structure.windows_s): results/shared/shared_per_day_w<w>s.csv.
With --model, also the model stages and the early heterogeneous-noise control, analysed the same way
(results/shared/model_reference.csv; a few minutes).
Tables with: python scripts/06_figures.py --only tables

Usage: python scripts/09_shared_structure.py [--model] [--overwrite]
"""
from _common import parse, parser
from devcrit import shared

p = parser(__doc__)
p.add_argument("--model", action="store_true", help="also the model stages and the heterogeneous-noise control")
args, cfg = parse(p)
shared.run(cfg, overwrite=args.overwrite)
t = shared.age_summary(cfg)
print(t.round(3).to_string(index=False))
if args.model:
    ref = shared.model_reference(cfg, overwrite=args.overwrite)
    cols = [c for c in ("mean_corr", "std_corr", "l1_over_l2", "Red_S49", "Joint_S49", "Syn_S49")
            if c in ref]
    print(ref.groupby("case", sort=False)[cols].mean().round(3).to_string())
