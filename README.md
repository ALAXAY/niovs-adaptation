# NIOVS: a method for state reconstruction in distributed observation systems under a dynamically changing set of data sources

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25505741.svg)](https://doi.org/10.5281/zenodo.25505741)

Code, data and formal verification for the article

> O. Fesenko. *A method for state reconstruction in distributed observation systems under a dynamically changing set of data sources based on a nonlinear invariant operator.* Manuscript in preparation for *Earth Science Informatics*, 2026.

The nonlinear invariant state reconstruction operator (NIOVS) estimates the six-hour means of the measured quantities of every station of a distributed observation network from asynchronously delivered, delayed and incomplete messages. Each station keeps a multi-band exponential memory of its samples; the estimates of stations are aligned in time through weighted increments of neighbouring stations, and a linear readout turns the resulting features into estimates. The adaptation method lets stations be excluded, returned or newly connected at the boundary of a six-hour interval without retraining: the memory of the retained stations is copied, the link matrix is extended by one row and column for a new station, and a fallback estimation covers stations without a reference measurement. The repository contains the reference implementation, the experiments of the article, the data used and a Lean 4 proof of the article's formulas.

## Repository layout

| Folder | Content |
|---|---|
| `algorithm/` | Reference implementation of Algorithm 1 (NumPy only), the THUR worked example and edge-case tests |
| `experiments/Fesenko_NIOVS_Supplement/` | Tuning of the operator and the networks, processing time under nominal delays, communication outages (Beijing/A, hil/A) |
| `experiments/NIOVS_Exp10/` | Fallback estimation after loss of the reference measurement; exclusion of a group of stations and the bounds of Theorem 1 |
| `experiments/NIOVS_Exp11/` | Connection of a station without history (UK AURN), time to the first estimate, scaling to 200 US EPA stations |
| `experiments/ESIN_extension/` | Extended study: spatial interpolation and inductive baselines, EPA accuracy, delay models, ablation, statistical tests |
| `formal_verification/` | Lean 4 / Mathlib proofs of the article's formulas |
| `graphics/` | Figures 1–3 of the supplement and their source tables |
| `check.py` | Checksums, tests and a full recomputation of the AURN example |

Each experiment folder has its own `README.md` with commands, protocol and file descriptions.

## Quick start

Python 3.12 and NumPy are enough for the algorithm and its checks. The control run used Python 3.12.16 and NumPy 2.3.5. No GPU and no network access are needed.

```bash
python -m pip install numpy==2.3.5
python -B algorithm/reproduce.py          # connection of THUR to BDMP, BEX, CLL2, HIL and MY1
python -B algorithm/test_algorithm.py     # eight edge cases
python -B algorithm/reproduce.py --all    # all 2,928 connections with four start times
```

The first program reproduces the connection of the station THUR to BDMP, BEX, CLL2, HIL and MY1 (Table 8 of the manuscript). At 06:00 UTC the THUR message received at 06:00 is not yet taken into account. The sum of the unnormalized weights is 0.92183424, and the concentration estimate is 13.22819692 µg/m³; the reference 13.14483333 µg/m³ is computed separately after the estimate is formed. With `--all`, 2,549 of the intervals are valid for error estimation, 643 of them with a connection at midnight; the expected RMSE values are 1.36322590 and 1.13306561 µg/m³. `algorithm/verification.txt` holds the log of the control run.

To check the whole repository:

```bash
python -B check.py                   # checksums, tests, full AURN recomputation
python -m pip install pandas==2.2.3
python -B check.py --full            # also the checks of the three original experiments
```

No command of `check.py` retrains a neural network. The extended study is reproduced separately (`experiments/ESIN_extension/README.md`).

## Program interface

| Step | Implementation |
|---|---|
| Initial data | `AdaptiveNIOVS` loads the weights, the link matrix and the readout parameters. `t0` sets the initial interval boundary in hours. |
| 01–03 | `change(active, new)` changes the station set. For a new station its normalized coordinates are passed; a previously excluded station uses its stored links and an empty buffer. |
| 04 | `receive(Packet(...))` checks that a message is admissible. The current interval is open on the right: before passing a packet with a = t, close the previous interval. |
| 05–06 | `close()` ends the six-hour interval, updates the buffers and forms the grouped rows; `grouped=False` reproduces the original order of computation. |
| 07–08 | `predict_arrays` and `restore` form the initial and final estimates. Fallback estimates do not enter the measurement memory. |
| Result | `step(events, active=..., new=...)` runs the full cycle. The fields `raw` and `estimate` hold both estimates in the standardized scale; `reserve_weights` holds the normalized weights actually applied. |

In `Packet`, the measurement time s and the reception time a are integer hours in one time frame. Packets are passed in non-decreasing order of a. For `channel=0` the length of `x` and `mask` is six, for `channel=1` seven; a one in the mask marks an available value. In the AURN experiment only the first position of group 0 is sent, and no packet is formed when the measurement is missing. A packet with an empty mask counts as received if it is passed to the program.

The example assumes that the coordinates of the new station are known; their projection and normalization are in the function `prepare`. All AURN stations use the same mean and standard deviation, fitted on the five training stations. Within one change of the station set, a group of nodes can be excluded, known stations returned and one unknown station registered; the resulting set must contain at least one station.

## Manuscript and files

Numbers of equations, tables and figures follow the manuscript version of 21 December 2026.

| Part of the manuscript | Files |
|---|---|
| Equations (1)–(16), (25), (26); Algorithm 1, Fig. 1 | `algorithm/stream.py`, `grouped.py`, `readout.py`, `reserve.py`, `algorithm.py` |
| Theorem 1, (17)–(23), (28); Tables 4–5 | `experiments/NIOVS_Exp10/bounds.py`, `result/bounds.csv`; `experiments/Fesenko_NIOVS_Supplement/diagnose.py` |
| Tables 1–3, tuning and parameters | `experiments/Fesenko_NIOVS_Supplement/data`: `selected_shapes.csv`, `param_pairs.csv`, `cloud_training.csv`, `exp7_tuning_summary.csv`, `latency_*.csv`, `legacy_*.csv` |
| Table 6, Fig. 2 (communication outages) | `experiments/NIOVS_Exp10/result`, `experiments/Fesenko_NIOVS_Supplement/data/switch_summary.csv`, `graphics/` |
| Tables 7, 9, Figs. 3–4 | `experiments/NIOVS_Exp11/out`: `latency.csv`, `timing_comparison.csv`, `grouped_effect.csv`, `parity.csv`, `quality.csv`, `quality_comparison.csv`; Fig. 4 also `experiments/ESIN_extension/tables/timing_first_estimate.csv` |
| Table 8 (THUR example) | `algorithm/reproduce.py`, `algorithm/data/` |
| Tables 10–12, Figs. 4–8 | `experiments/ESIN_extension/tables`, `experiments/ESIN_extension/figures` |
| All formulas | `formal_verification/` |

`algorithm/data/reference.csv` holds selected columns of `out/phase_pred.csv` of experiment 11; it is used only for comparison after an estimate is formed.

Processing times in the article come from the stored measurement logs. Checking the numerical results does not replace a new timing on another processor. The open program `algorithm.py` adds diagnostics, copying for independent experiments and checks; timing used the original experiment programs, whose rerun, including the PyTorch dependencies, is described in the experiment READMEs.

## Formal verification

All mathematical statements of the article (the memory recursion, normalization of weights, Theorem 1, the bounds (18)–(23), the fallback stability (24), independence of the new-station estimate from ρ₀, the counts (13), (25) and relation (28)) are proved in Lean 4 with Mathlib. The proofs contain no `sorry` and depend only on the standard axioms. See `formal_verification/README.md`.

## Data

| Data | Source | Licence |
|---|---|---|
| Beijing Multi-Site Air Quality (Beijing/A streams) | S. Chen, UCI Machine Learning Repository, [doi:10.24432/C5RK5G](https://doi.org/10.24432/C5RK5G) | CC BY 4.0 |
| UK AURN, PM2.5, 2024 | Defra, [uk-air.defra.gov.uk](https://uk-air.defra.gov.uk/networks/network-info?view=aurn) | Open Government Licence v3.0 |
| US EPA AQS / AirData, PM2.5, 2025 (hil/A streams, 200-station network) | US EPA, [aqs.epa.gov](https://aqs.epa.gov/aqsweb/airdata/download_files.html) | Public domain (US Government work) |

© Crown 2026 copyright Defra via uk-air.defra.gov.uk, licenced under the Open Government Licence (OGL). Details and attributions are in `DATA_LICENSES.md`. The repository holds the processed series and streams used in the experiments; the download scripts `experiments/NIOVS_Exp11/get_uk.py` and `get_us.py` rebuild the UK and US series from the providers' archives.

## Citation and licence

Cite the article and this repository; `CITATION.cff` holds the metadata. Each release is archived on Zenodo:

- version 1.0.0, used in the article: [10.5281/zenodo.25505741](https://doi.org/10.5281/zenodo.25505741);
- all versions (resolves to the latest): [10.5281/zenodo.25505740](https://doi.org/10.5281/zenodo.25505740).

> O. Fesenko. NIOVS: a method for state reconstruction in distributed observation systems under a dynamically changing set of data sources — code, data and formal verification (v1.0.0). Zenodo, 2026. https://doi.org/10.5281/zenodo.25505741

Code: Apache License 2.0 (`LICENSE`). Data, results and figures produced in this work: CC BY 4.0. Third-party data keep their own licences (`DATA_LICENSES.md`).

## Use of AI tools

The code and computations of the original supplement were prepared with the help of ChatGPT; the extended study, the English documentation and the Lean formalization were prepared with the help of Claude (Anthropic). The author checked all materials.

## Author

Oleksii Fesenko, Kruty Heroes Military Institute of Telecommunications and Information Technology, Kyiv, Ukraine. ORCID [0000-0002-2114-5327](https://orcid.org/0000-0002-2114-5327).
