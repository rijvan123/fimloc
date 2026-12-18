# Repository layout

| Path | Contents |
|---|---|
| `src/fimloc/` | Python package: data loaders, integrity indicators, model (Eqs. 2-11), evidence localization, conformal sets and ledger (Eqs. 12-15), metrics (Eqs. 16-20), protocols |
| `scripts/data/` | download, hashing, parsing and de-duplication of the four datasets |
| `scripts/experiments/` | caches, job lists, training and evaluation runs, tables |
| `scripts/comparative/` | reproduction of published detectors on D2 |
| `scripts/figures/` | results figures (Figs. 5-7, S1-S2) from `results/` |
| `scripts/diagrams/` | diagram sources (Figs. 1-4) and the symbolic checks of the equations |
| `configs/protocol.json` | splits, seeds, conformal levels, simulated perturbation rates |
| `derived_data/` | indicator tables, split and variant-cluster definitions, ground-truth windows (licences in `derived_data/LICENSES.md`) |
| `results/` | seed-wise result files and the tables of the article |
| `data_provenance/` | Data Provenance Log: URL, version or commit, licence, size and SHA-256 of every downloaded file |
| `tools/` | `check_metadata.py` (author metadata and placeholder check), `update_doi.py` (inserts the Zenodo DOI) |
| `tests/` | unit tests on synthetic tensors and the metadata test |
