"""Step 6 - Every figure and table of the article, each subplot as a separate SVG and PNG for Inkscape.

  fig1, fig2         data (recordings in figure1.rows; box plots across ages, also of the all-cells control)
  fig3               model, simulated cases of step 7
  fig4, fig5         phase diagram (theory; simulations in paths.phase_diagram_sims)
  fig6               PID of the data (step 5) and of the model (step 9 --model)
  supp_modularity    fields of view and rasters of every recording, spatial clustering of the communities
  supp_dominance     lambda_1/lambda_2 in the communities against all cells
  supp_modes         modes above the noise level across ages
  supp_pid           PID across ages (step 5)
  supp_adult_hist    correlation distributions of every adult community
  supp_trajectory    model along the developmental trajectory (step 8, with --pid)
  supp_background    model with the input fading, kept or absent (step 10)
  supp_alternatives  field of view of the model, synergy, dominant mode, families of inputs (step 11)
  trends             trends with age, one slope per animal (steps 4 and 9, supp_modularity)
  tables             every LaTeX table whose results exist
Writes results/figures/<fig>/, results/figures/supplementary/ and results/figures/tables/, and the test tables as CSV
in results/figures/. Parts whose results are missing are skipped with a message.

Usage: python scripts/06_figures.py [--only fig1 supp_modes tables ...] [--config config.yaml]
"""
import matplotlib
matplotlib.use("Agg")

import pandas as pd  # noqa: E402

from _common import parse, parser  # noqa: E402
from devcrit import (alternatives, background, figure1, figure2, figures, modularity, phase_diagram, phase_figures,  # noqa: E402
                     pipeline, shared, tables, trajectory, trends)

PARTS = ["fig1", "fig2", "fig3", "fig4", "fig5", "fig6", "supp_modularity", "supp_dominance", "supp_modes", "supp_pid",
         "supp_adult_hist", "supp_trajectory", "supp_background", "supp_alternatives", "trends", "tables"]
p = parser(__doc__)
p.add_argument("--only", nargs="+", default=PARTS, choices=PARTS, metavar="PART", help="only these parts: " + " ".join(PARTS))
args, cfg = parse(p)
root = pipeline.figures_dir(cfg)
supp = pipeline.figures_dir(cfg, "supplementary")
sizes = cfg["pid"]["source_sizes"]


def ready(part, path, step):
    """True if `part` was asked for and its results exist."""
    if part not in args.only:
        return False
    if not path.exists():
        print(f"{part}: skipped, {path.name} not found ({step})")
    return path.exists()


def current(part, table, step):
    """As `ready`, for a table that an older version of the code may have written."""
    if table is None:
        print(f"{part}: skipped, run {step}")
    return table is not None


def save(part, panels, folder):
    print(f"{part}:", ", ".join(figures.save_panels(panels, folder)))


measures = pipeline.measures_files(cfg)[0]
if ready("fig1", measures, "step 4"):
    for row in cfg["figure1"]["rows"]:
        save("fig1", figure1.panels(cfg, **row), root / "fig1")

if ready("fig2", measures, "step 4"):
    for kind, suffix, folder in (("communities", "", root / "fig2"), ("all", "_allcells", supp)):
        panels, tests, means = figure2.panels(cfg, kind)
        save("fig2", panels, folder)
        tests.to_csv(root / f"fig2_tests{suffix}.csv", index=False)
        means.to_csv(root / f"fig2_subject_means{suffix}.csv", index=False)

if ready("fig3", cfg["paths"]["model_sims"], "step 7"):
    save("fig3", figures.figure3_panels(cfg), root / "fig3")

if "fig4" in args.only:
    save("fig4", phase_figures.figure4_panels(cfg), root / "fig4")

if "fig5" in args.only:
    if phase_diagram.table_file(cfg).exists() or ready("fig5", cfg["paths"]["phase_diagram_sims"], "simulations of the phase diagram"):
        p5 = phase_figures.figure5_panels(cfg, phase_diagram.table(cfg, overwrite=args.overwrite))
        save("fig5", {k: v for k, v in p5.items() if not k.startswith("supp_")}, root / "fig5")
        save("fig5", {k: v for k, v in p5.items() if k.startswith("supp_")}, supp)

for S in sizes:
    if ready("fig6", pipeline.pid_file(cfg, S), "step 5"):
        panels, tests, means = figures.figure6_data_panels(cfg, S)
        save("fig6", panels, root / "fig6")
        tests.to_csv(root / f"fig6_data_tests_S{S}.csv", index=False)
        means.to_csv(root / f"fig6_data_subject_means_S{S}.csv", index=False)
    if ready("fig6", shared.model_file(cfg), "step 9 --model"):
        panels, values = figures.figure6_model_panels(cfg, S)
        save("fig6", panels, root / "fig6")
        values.to_csv(root / f"fig6_model_values_S{S}.csv", index=False)

if ready("supp_modularity", measures, "steps 3 and 4"):
    for kind in ("fov", "raster"):
        save("supp_modularity", {f"supp_modularity_{kind}": modularity.grid(cfg, kind)}, supp)
        if pipeline.adult_recordings(cfg):
            save("supp_modularity", {f"supp_modularity_{kind}_adult": modularity.grid(cfg, kind, adult=True)}, supp)
    cohesion = modularity.community_cohesion(cfg)
    cohesion.to_csv(supp / "supp_community_cohesion.csv", index=False)
    print("cohesion of the communities per age:")
    print(cohesion.groupby("group").cohesion.agg(["size", "median", "min", "max"]).round(2).to_string())
    sc = modularity.spatial_clustering(cfg)
    if len(sc):
        sc.to_csv(supp / "supp_spatial_clustering.csv", index=False)
        print("ratio of the distances per age:")
        print(sc.groupby("group").ratio.agg(["size", "median", "min", "max"]).round(2).to_string())

if ready("supp_dominance", measures, "step 4"):
    t = figure2.dominance_table(cfg)
    fig, st = figure2.dominance_figure(cfg, t)
    save("supp_dominance", {"supp_dominance": fig}, supp)
    t.to_csv(supp / "supp_dominance.csv", index=False)
    pd.DataFrame([st]).to_csv(supp / "supp_dominance_stats.csv", index=False)
    print(pd.Series(st).to_string())

if ready("supp_modes", measures, "step 4"):
    fig, st = figure2.modes_trend(cfg)
    save("supp_modes", {"supp_modes_across_age": fig}, supp)
    print(pd.Series(st).to_string())

for S in sizes:
    if ready("supp_pid", pipeline.pid_file(cfg, S), "step 5"):
        panels, tests, means = figure2.pid_panels(cfg, S)
        save("supp_pid", panels, supp)
        tests.to_csv(root / f"supp_pid_tests_S{S}.csv", index=False)
        means.to_csv(root / f"supp_pid_subject_means_S{S}.csv", index=False)

if ready("supp_adult_hist", measures, "step 4"):
    fig = figure1.adult_histograms(cfg)
    if fig is not None:
        save("supp_adult_hist", {"supp_adult_corr_hist": fig}, supp)

if ready("supp_trajectory", trajectory.output_file(cfg), "step 8"):
    save("supp_trajectory", trajectory.figures(cfg), supp)
if ready("supp_trajectory", trajectory.pid_file(cfg), "step 8 --pid"):
    save("supp_trajectory", trajectory.pid_figures(cfg), supp)

if "supp_background" in args.only and current("supp_background", background.saved_scenarios(cfg), "step 10"):
    save("supp_background", background.scenario_panels(cfg), supp)

if ready("supp_alternatives", alternatives.results_dir(cfg) / "fov.npz", "step 11"):
    save("supp_alternatives", alternatives.fov_panels(cfg), supp)
for name, panels in (("dominant_mode.csv", alternatives.dominant_mode_panels),
                     ("synergy.csv", alternatives.synergy_panels), ("families.csv", alternatives.families_panels)):
    if "supp_alternatives" in args.only and current("supp_alternatives", alternatives.saved(cfg, name), "step 11"):
        save("supp_alternatives", panels(cfg), supp)

if ready("trends", measures, "step 4"):
    print(trends.save(cfg).round(4).to_string(index=False))

if "tables" in args.only:
    tables.write_all(cfg)
