# FIMLoc

**Forensic-Integrity-Aware Multimodal Learning Framework for Robust Detection and Evidence Localization of Obfuscated and Polymorphic Malware**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25380784.svg)](https://doi.org/10.5281/zenodo.25380784)
Licence: MIT · Release v1.0.0 · Source: https://github.com/rijvan123/fimloc

FIMLoc (Forensic-Integrity-aware Multimodal detection and Localization) is a multimodal learning framework
that weighs each evidence source by its forensic integrity, detects obfuscated and polymorphic malware and
localizes the evidence behind each verdict. This repository is the companion code of the article of the same
title submitted to the *International Journal of Machine Learning and Cybernetics* (Springer Nature).

**Author:** Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India. Corresponding author: rijvan.beg@gmail.com. GitHub and Zenodo: rijvan123.

## What is here

- the `fimloc` Python package (integrity model, integrity-gated fusion, cross-modal training losses,
  evidence localization, split-conformal evidence sets and the hash-chained ledger);
- download, hashing and parsing scripts for EMBER2024, Quo Vadis, WinMET and MemMal-D2024;
- integrity-indicator definitions, split and variant-cluster definitions and ground-truth marks (`derived_data/`);
- training and evaluation scripts, every seed-wise result file and the tables of the article (`results/`);
- the scripts that draw every diagram and results figure;
- the Data Provenance Log (`data_provenance/`).

See [docs/reproduce.md](docs/reproduce.md) for the full procedure and [docs/files.md](docs/files.md) for the layout.

## Quick start

```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
pip install -e .
pytest -q
python -I scripts/figures/make_results_figures.py results figures_out
```

## Safety

No executable file is downloaded, executed, emulated or packed by this code. It works on published feature
vectors and recorded execution reports only. Obfuscation, tampering and missing modalities are simulated on
features and traces and are labelled "simulated". No evasion technique or detection-bypass method is included.

## Data

| Dataset | Source | Licence |
|---|---|---|
| EMBER2024 | https://huggingface.co/datasets/joyce8/EMBER2024 (commit 3d23efe) | Apache-2.0 |
| Quo Vadis | https://huggingface.co/datasets/dtrizna/quovadis-ember, dtrizna/quovadis-speakeasy | Apache-2.0 |
| WinMET v3 | https://doi.org/10.5281/zenodo.12647555 | GPL-3.0-or-later |
| MemMal-D2024 | https://github.com/mpasco/MemMal-D2024 | Apache-2.0 |

Raw datasets are not redistributed. Derived WinMET files in `derived_data/D3/` are GPL-3.0-or-later.

## Zenodo archive in parts

The Zenodo record (https://doi.org/10.5281/zenodo.25380784) holds this release as six zip files so that each
stays under 60 MB: `fimloc_v1.0.0_code.zip` (everything except the data tables in `derived_data/D1`-`D4`) and
`fimloc_v1.0.0_derived_data_part1.zip` to `part5.zip`. Every zip unzips on its own into the same `fimloc/` folder.
To rebuild the full repository, download all six into one folder and unzip them there:

```bash
for f in fimloc_v1.0.0_*.zip; do unzip -n "$f"; done
```

The GitHub repository and the code zip alone are enough to read and run the code; the derived-data parts are
needed only to rerun the experiments.

## Citation

Please cite the article and this software (see `CITATION.cff` and `CITATION.bib`):

> Beg R (2026) Forensic-Integrity-Aware Multimodal Learning Framework for Robust Detection and Evidence Localization of Obfuscated and Polymorphic Malware. International Journal of Machine Learning and Cybernetics (submitted). Software: https://doi.org/10.5281/zenodo.25380784

## Licence

MIT, Copyright (c) 2026 Rijvan Beg. See `LICENSE`.
