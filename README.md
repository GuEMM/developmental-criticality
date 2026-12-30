# Developmental reorganization of neuronal activity from one-mode to many-mode criticality

Code of the article *Developmental Reorganization of Neuronal Activity from One-Mode to Many-Mode Criticality*, by
Gustavo Menesse, Joaquín J. Torres, Enrique G. Toribio, Ana P. Millán and Serena Di Santo.

It contains the analysis of the two-photon recordings of the developing (Majnik et al. 2025) and adult (Pachitariu et
al. 2026) mouse cortex, the linear excitatory–inhibitory network model, and every figure and table of the article and of
the Supplementary Material.

```
config.yaml               all paths and parameters
src/devcrit/              the functions, one place for each computation
scripts/                  numbered steps, run from the command line
notebooks/01_data.ipynb   the same analysis of the data, step by step, with its figures
notebooks/02_model.ipynb  the model at any point of the parameter space, and the figures of the model
tools/make_test_data.py   small synthetic dataset to try the code
data/                     input data (not included, see data/README.md)
results/                  everything the code writes (not included, see "Results")
```

## Setup

```bash
pip install -r requirements.txt
```

Python 3.9 or later. The data go in `data/`, as described in [`data/README.md`](data/README.md).

## Running the analysis

Run the two notebooks from the top, or the scripts:

```bash
# data
python scripts/01_preprocess_development.py --from-dfspk   # cells present on all days
python scripts/02_check_adult_data.py                      # adult cells and recordings
python scripts/03_communities.py                           # functional communities
python scripts/04_measures.py                              # correlation and spectral measures
python scripts/05_pid.py                                   # partial information decomposition (hours)
# model
python scripts/07_simulate_model.py                        # the three stages of Fig. 3
python scripts/08_model_trajectory.py --pid                # measures along the developmental trajectory (hours)
python scripts/09_shared_structure.py --model              # modes of the data, and model stages of Fig. 6
python scripts/10_structured_background.py                 # tests of the structured background (hours)
python scripts/11_alternatives.py                          # network or input, robustness (hours)
# figures and tables
python scripts/06_figures.py
```

Every script takes `--config <file>` (default `config.yaml`) and skips the work already done unless `--overwrite` is
given. `06_figures.py --only <part> …` draws only some figures. The model runs are long because every model network goes
through the community detection of the data (about 25 s each). The detections are kept in `results/model_communities/`,
so a second run is much faster.

| Step | What it computes | Output in `results/` |
|---|---|---|
| 1 | cells present on all days, from `Selected_data_Majnik.m` or from the raw data (dF/F, noise level, OASIS deconvolution) | `development/` |
| 2 | adult cells with SNR > 0.6 in each imaging plane, if the downloaded dataset is there; durations and positions | `adult/` |
| 3 | communities on each day and adult plane, and which neurons are analysed | `communities/` |
| 4 | χ², IPR, c̄, δc and δc\*, modes above the noise level, for the analysed groups and for all cells | `measures/` |
| 5 | redundancy, unique information, synergy and mutual information (sources of 1 and 49 neurons) | `pid/` |
| 7 | networks and simulated activity of the three stages | `model_sims/` |
| 8 | the measures of Fig. 2 and the PID at seven points of the trajectory, 20 networks each | `model_trajectory/` |
| 9 | c̄, δc, λ₁, λ₂ for several time windows; the model stages analysed as the data | `shared/` |
| 10 | the model with the input fading, kept or absent; the input alone; communities of the model | `background/` |
| 11 | field of view, dominant mode, early synergy, robustness and families of input patterns | `alternatives/` |
| 6 | figures (one SVG and PNG per subplot), tables (LaTeX) and trend tests | `figures/` |

## Where each figure and table comes from

Files in `results/figures/`. The figures of the main text are assembled from their subplots in Inkscape.

| Article | Files | Steps |
|---|---|---|
| Fig. 1 | `fig1/` | 3, 4 |
| Fig. 2 | `fig2/fig2_sim_ipr_mwu`, `fig2/fig2_corr_mwu` | 4 |
| Fig. 3 | `fig3/` | 7 |
| Fig. 4 | `fig4/fig4` | none, theory only |
| Fig. 5 | `fig5/` | simulations of the phase diagram |
| Fig. 6 | `fig6/` | 5, 9 `--model` |
| Fields of view and rasters of every recording | `supplementary/supp_modularity_*` | 3 |
| Dominance of the leading mode | `supplementary/supp_dominance` | 4 |
| Measures without community detection | `supplementary/supp_allcells_*_mwu` | 4 |
| Number of modes across ages | `supplementary/supp_modes_across_age` | 4 |
| PID across ages | `supplementary/supp_pid_S*_mwu` | 5 |
| Correlations of the adult communities | `supplementary/supp_adult_corr_hist` | 4 |
| PID across the phase diagram | `supplementary/supp_pid_phase_diagram_*` | simulations of the phase diagram |
| Field of view of the early model | `supplementary/supp_alt_fov_*` | 11 `--part fov` |
| Early synergy | `supplementary/supp_alt_synergy` | 11 `--part synergy` |
| Families of input patterns | `supplementary/supp_alt_families`, `tables/supp_families` | 11 `--part families` |
| Proximity to criticality or common input | `supplementary/supp_alt_dominant`, `tables/supp_dominant_mode` | 11 `--part dominant_mode` |
| Model along the trajectory | `supplementary/supp_trajectory_*` | 8 `--pid` |
| Input fading, kept or absent | `supplementary/supp_background_scenarios` | 10 |
| Spatial clustering | `tables/supp_spatial_clustering` | 3 |
| Trends with age, animal as the unit | `tables/supp_within_animal_trends` | 4, 9 |
| Time windows | `tables/supp_shared_windows` | 9 |
| Network-intrinsic dynamics, heterogeneous noise, stages with background | `tables/supp_network_alone`, `supp_heterogeneity`, `supp_background_stages` | 5, 9 `--model`, 10 |
| Communities of the model | `tables/supp_background_communities` | 10 |
| Robustness | `tables/supp_robustness` | 11 `--part robustness` |
| Input alone | `tables/supp_input_only` | 10 |
| Statistical comparisons | `tables/fig2_tests`, `fig2_tests_allcells`, `fig6_data_tests`, `supp_pid_tests` | 4, 5 |

## Methods in brief

- **Activity.** Deconvolved activity summed in 1-s windows. Developmental recordings use their first 1200 s. Adult
  recordings use every 1200-s segment, and the results are averaged over segments.
- **Communities.** Consensus clustering (Lancichinetti & Fortunato 2012) of 50 Louvain runs on the correlation matrix,
  with negative correlations set to 0. A community is accepted if it is stable and cohesive. Stable means that its
  neurons are together in at least 80 % of the runs. Cohesive means that its neurons are clearly more correlated with
  each other than with the rest of the recording. We measure this with (c_in − c_out) / c_in, where c_in is the mean
  correlation between neurons of the community and c_out their mean correlation with all the other neurons. A value near
  1 is a well separated community, and a value near 0 is a group that does not differ from the rest. A community is kept
  if its value is at least half of the highest one in the same recording.
- **Neurons analysed.** The communities of at least 100 neurons. The whole population is analysed as one group if the
  recording has at most one correlation mode above the noise level, or no accepted community, or only small communities
  that hold less than half of the cells. A recording with only small communities that hold more than that is left out.
- **Control without community selection.** The measures of Fig. 2 are also computed on random sets of 100 neurons drawn
  from all the cells of every recording, including the ones left out above. The conclusions do not change. The trends
  with age have the same sign, and the same comparisons with adults are significant
  (`supplementary/supp_allcells_*_mwu`, `tables/fig2_tests_allcells`, `tables/supp_within_animal_trends`). The PID is
  computed only for the analysed groups.
- **Measures.** Averages over 30 random sets of 100 neurons of each analysed group. The noise level comes from the same
  data with every neuron shifted in time by an independent random lag. The spread of the correlations of the shifted
  data gives the sampling noise that is removed from δc to obtain δc\*.
- **PID.** Gaussian minimum-mutual-information decomposition, corrected for the finite-sample bias with circular shifts
  of the target. The target is the neuron with the largest summed absolute correlation with the others.
- **Statistics.** One value per subject and day (adults, per subject). A day against the adults, which are different
  animals, is compared with the Mann–Whitney test, and two developmental days, which are the same animals, with the
  Wilcoxon signed-rank test. Trends with age use one slope per animal.
- **Model.** Linear rate network with N = 2000 neurons, 80 % excitatory, connection probability q, inhibition/excitation
  ratio g and mean excitatory weight μ<sub>E</sub>. The weights are drawn from Gaussian distributions and their absolute
  value is taken, with a negative sign for the inhibitory ones, so that Dale's law holds exactly. The neurons receive
  private noise and an external input of fixed structure whose strength fades with age (`model.background`). The
  covariance is exact, and the recorded neurons come from the largest functional community of a field of view of 400
  neurons, detected as in the data.

## Results

The results of the article are on Zenodo ([doi:10.5281/zenodo.25802205](https://doi.org/10.5281/zenodo.25802205)). They include the deconvolved activity of the developmental
recordings, the list of cells analysed in each one and the simulations of the phase diagram (Fig. 5). Unzip the file inside
this folder. The scripts then find the results and skip the work already done. The adult rasters and correlations and the
fields of view also need the public recordings ([`data/README.md`](data/README.md)).

## Trying the code without the data

```bash
python tools/make_test_data.py           # writes test_data/ and config_test.yaml (small network, few repetitions)
python scripts/01_preprocess_development.py --config config_test.yaml --skip-deconvolution
python scripts/02_check_adult_data.py --config config_test.yaml
# ... the other steps as above, with --config config_test.yaml, in about ten minutes
```

The numbers of the synthetic data mean nothing. They only show that everything runs.

## How to cite

If you use this code, please cite the article:

> G. Menesse, J. J. Torres, E. G. Toribio, A. P. Millán and S. Di Santo, *Developmental Reorganization of Neuronal
> Activity from One-Mode to Many-Mode Criticality* (2026), in preparation.

If you use the files on Zenodo, please also cite them with their DOI ([10.5281/zenodo.25802205](https://doi.org/10.5281/zenodo.25802205)).

If you use the recordings, please also cite their original sources ([`data/README.md`](data/README.md)).

## License

The code is distributed under the MIT License (see [`LICENSE`](LICENSE)). The recordings are not part of the repository
and keep the terms of their own sources (see [`data/README.md`](data/README.md)).
