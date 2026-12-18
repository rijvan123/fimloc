# Reproducing the results

All results were produced on a CPU machine (2 vCPUs, 7.8 GB RAM, no GPU). Seeds 0-4.

## 1. Environment

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
pip install -e .
pytest -q
```

## 2. Data (no executable files are downloaded)

```bash
export FIMLOC_DATA=$PWD/data FIMLOC_WORK=$PWD/work
python -I scripts/data/s4_download.py            # EMBER2024, Quo Vadis, WinMET, MemMal-D2024 (see docs/files.md)
python -I scripts/data/s4_parse_ember.py ...       # usage line at the top of each script
```

The derived tables used by the experiments are already in `derived_data/` (indicators, splits, variant
clusters, ground-truth windows), so the experiments can start from step 3 once the EMBER2024 feature vectors
are extracted with `scripts/data/s4_d1_build.py`.

## 3. Experiments

`scripts/experiments/s5_prep_d1.py`, `s5_prep_d2.py`, `s5_prep_d3.py` build the caches; `s5_runner.py` runs the
job lists `jobs_d1.jsonl`, `jobs_d1b.jsonl`, `jobs_d2.jsonl`, `jobs_d2b.jsonl` (one JSON result per job);
`s5_loc_d1.py` and `s5_d34.py` run localization, D3 and D4; `s5_analysis.py` writes the tables.
Comparative baselines: `scripts/comparative/` (Quo Vadis and Nebula code is fetched from the authors'
repositories under their own licences and is not included here).

## 4. Figures

```bash
python -I scripts/figures/make_results_figures.py results figures_out     # Figs. 5-7, Figs. S1-S2
python -I scripts/diagrams/s2_figures.py ...                                # Figs. 1, 3, 4
python -I scripts/diagrams/s9_fig2.py ...                                   # Fig. 2
```

`results/` holds every seed-wise result file used in the article, so the figures can be redrawn without
re-running the experiments. `results/figure_inputs.npz` is built by `scripts/figures/build_figure_inputs.py`.

## 5. Labels

Values from feature-space perturbations, missing-modality masks and tampering are simulated and are
labelled "simulated" in every result file, table and figure.
