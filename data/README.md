# Input data

The data are not in the repository. Put the files here, or set `paths:` in `config.yaml` (absolute paths also work).

## Sources

- **Development (P7–P14).** Majnik et al. (2025), *Longitudinal tracking of neuronal activity from the same cells in the
  developing brain using Track2p*, dataset on Zenodo.
- **Adult.** Pachitariu et al. (2026), data from *A critical initialization for biological neural networks*, Janelia
  Research Campus, doi:[10.25378/janelia.27854448](https://doi.org/10.25378/janelia.27854448).

## Layout

```
data/
  Selected_data_Majnik.m                 cells kept on each day of each subject
  Adults_cells_position_snr_0.6.mat      adult cell positions (written by step 2 from raw/Pachitariu_data)
  dF_allSubjects/
    dfspk_Sub_<subject>_day_<age>_.npy             developmental deconvolved activity (all ROIs)
    dfspk_Sub_<subject>_day_55_plane_<p>_.npy      adult deconvolved activity (cells with SNR > 0.6, step 2)
  phase_diagram/Results_N_2000_Nsam_100/*.jld2     simulations of the phase diagram (Fig. 5)
  raw/Majnik_data/<subject>/<session>/suite2p/plane0/    optional, raw developmental data
  raw/Pachitariu_data/<subject>_<date>/                  optional, adult dataset as downloaded
                                                         (sp.npy, snr.npy, iplane.npy, xpos.npy, ypos.npy)
```

**Raw developmental data.** They are used to recompute dF/F and the deconvolution (step 1 without `--from-dfspk`), and
`stat.npy` and `ops.npy` of the first day of each subject give the fields of view (without them the developmental fields
of view and the spatial clustering are left out). Keep all the session folders of a subject, even if they are otherwise
empty, because they are matched to the ages in sorted order.

**Adult data.** They are used as distributed, already deconvolved by their authors. If the dataset is in
`raw/Pachitariu_data/`, step 2 selects the cells with `snr.npy` > 0.6 in every imaging plane and writes the
`dfspk_…_day_55_plane_<p>_.npy` files and the positions file ("day_55" only marks the adult recordings). The names of
the subjects are those of the folders without the date and the underscores (`F_RL_CAG11_2025_06_05` → `FRLCAG11`).
