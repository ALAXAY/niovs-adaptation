# Extended study for Earth Science Informatics

Additional experiments of the manuscript (Sections 16–20, Tables 10–12, Figs. 4–8), computed on 21 December 2026 on top of experiment 11 (`../NIOVS_Exp11`), whose data, fitted operators and network estimates are reused read-only.

What was added:

1. Spatial interpolation baselines for the first estimate of a newly connected station: inverse distance weighting, ordinary kriging (spherical variogram) and a Gaussian process.
2. Inductive graph networks IGNNK and INCREASE (spatial relation only), three training seeds each.
3. Accuracy on the US EPA network: 160 base and 40 new stations, 2,174 scored intervals; GRIN, MSAGNN and GraFITi were refitted on EPA.
4. Sensitivity to eight models of arrival delays without refitting any method.
5. Ablation: fallback estimation, the initial correlation ρ₀, the correlation factor, streaming versus rebuilt memory.
6. Statistics: Diebold–Mariano test with Newey–West variance and the Harvey–Leybourne–Newbold correction, Wilcoxon signed-rank test, Holm correction, circular block bootstrap (2,000 resamples), Friedman test with the Nemenyi critical difference.
7. Time to the first estimate for 25–200 stations under the timing harness of experiment 11.

## Quick reproduction of the tables and figures

The stored estimates in `intermediate/` are enough; this takes about a minute on one CPU core.

```bash
python -m pip install numpy pandas scipy matplotlib
python -B make_tables.py     # tables/*.csv and tables/tables.md
python -B make_figures.py    # figures/fig_*.png and .pdf
```

`make_tables.py` reproduces the stored tables exactly (checked on 21 December 2026).

## Full recomputation

The networks run on CPU with PyTorch. Training and timing take several hours; the outputs overwrite `intermediate/`.

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install threadpoolctl==3.6.0
E11=../NIOVS_Exp11
python -B run_aurn_baselines.py                 # add --train to refit IGNNK and INCREASE
python -B src/epa_accuracy.py --e11 $E11 --ext src --out intermediate/epa
for s in geo05 geo30 geo60 lognorm batch6 batch24 markov; do
  python -B src/delay_sens.py --e11 $E11 --ext src --out intermediate/delay --models intermediate/models --scenario $s
done
python -B src/delay_sens.py --e11 $E11 --ext src --out intermediate/delay --models intermediate/models --scenario geo15 --ablation
python -B src/timing_scale.py --e11 $E11 --ext src --out intermediate/timing --uk_models intermediate/models --epa_models intermediate/epa
python -B make_tables.py
python -B make_figures.py
```

`epa_accuracy.py` has a `--smoke` option for a short interface check. Timing depends on the processor, library versions and background load; the stored timing was measured on one pinned core of an Intel Xeon at 2.10 GHz (`intermediate/timing/timing_environment.json`).

Environment of the stored run: Python 3.13.18, NumPy 2.5.3, pandas 3.0.5, SciPy 1.18.1, Matplotlib 3.11.2, PyTorch 2.16.0 (CPU, one thread).

## Files

| Path | Content |
|---|---|
| `src/classical.py` | Inverse distance weighting, ordinary kriging, Gaussian process; the new station's own delivered values are used when any arrived |
| `src/inductive.py` | IGNNK and INCREASE: training on the base stations, deployment wrapper that extends the graph by one node |
| `src/epa_accuracy.py` | EPA protocol: split, NIOVS readout refit, network refits, first estimates of all methods |
| `src/delay_sens.py` | Delay models (`--scenario`) and the ablation (`--ablation`) on the AURN protocol |
| `src/timing_scale.py` | Time to the first estimate for 25, 50, 100 and 200 EPA stations and for AURN |
| `src/stattests.py`, `src/figs.py` | Statistical tests and the critical-difference diagram |
| `run_aurn_baselines.py` | AURN estimates of the baselines (Section 17) |
| `make_tables.py`, `make_figures.py` | Tables 10–12 and Figs. 4–8 |
| `intermediate/` | Stored estimates, fitted weights (`*.pt`), fitting logs and timing records |
| `tables/` | `stat_*.csv` (tests against NIOVS), `friedman_*.csv` (mean ranks), `delay_sensitivity_*.csv`, `epa_per_station_rmse.csv`, `timing_first_estimate.csv`, `ablation.csv`, `tables.md` |
| `figures/` | Figs. 4–8 of the manuscript |

In the `stat_*.csv` tables, `rmse_diff` = RMSE(NIOVS) − RMSE(method), and `ci_lo`, `ci_hi` bound it; `dm_p_holm` and `wilcoxon_p_holm` are Holm-adjusted p-values.

## Limitations

- Arrival delays are simulated; no real arrival logs are available.
- The EPA test period is two weeks and covers PM2.5 only.
- INCREASE uses only the spatial relation (no POI or mobility data).
- GRIN, MSAGNN and GraFITi were refitted on EPA on CPU with batches of 16 intervals; GraFITi gives very large errors for a new station, as it does on AURN in experiment 11.
- Times of the new methods were measured on another processor than Table 9 of the manuscript.

The code of this extension was written with the help of Claude (Anthropic) and checked by the author.
