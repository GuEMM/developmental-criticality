"""Step 7 - Model: simulate the points of model.points (Fig. 3).

For each point (g, q, muE * sqrt(N)): build the network, check stability, compute the exact
long-time covariance of n_record neurons and simulate their activity. The stages (figure4.stages) receive the
structured background of model.background at their strength, and the recorded neurons come from the largest functional
community of a field of view, as in the data. Saves the CouplingMatrix, Cltw, FiringSeries and FieldOfView files of
each Case_<k> in paths.model_sims, read by 06_figures.py --only fig3. About 1-2 minutes per point for N = 2000.

Each case uses the seed model.network.case_seeds[k] if set, otherwise model.network.seed.

Usage: python scripts/07_simulate_model.py [--overwrite] [--cases 3]
"""
from _common import parse, parser
from devcrit import model, network

p = parser(__doc__)
p.add_argument("--cases", nargs="+", type=int, default=None, help="only these cases (model.points keys)")
args, cfg = parse(p)
done = model.simulation_cases(cfg["paths"]["model_sims"]) if cfg["paths"]["model_sims"].exists() else {}
for k, pt in cfg["model"]["points"].items():
    if args.cases and int(k) not in args.cases:
        continue
    if int(k) in done and not args.overwrite:
        print(f"case {k}: already simulated")
        continue
    r = network.run_point(cfg, pt["g"], pt["q"], pt["muE_sqrtN"], case=int(k))
    if r["files"]:
        print(f"case {k}: saved", ", ".join(f.name for f in r["files"].values()))
