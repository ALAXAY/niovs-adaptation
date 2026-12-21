# Supplementary materials to the NIOVS adaptation article

The supplement collects numerical results, the program implementation, the streams of standardized measurements and figures. The experiments use the samples Beijing/A and hil/A. Upper and lower case in file names matter. In the current manuscript the supplement supports Tables 1–3 and the experiments on communication outages.

## Check

Run the commands from the folder that holds `verify.py`. Python and NumPy are sufficient. The control run used Python 3.12 and NumPy 2.3.5. The stored results of earlier experiments are checked too. PyTorch weight files are not opened during this check.

~~~bash
python verify.py --full
~~~

The program checks the checksums, the number of experiments and the time of the station-set changes, recomputes the RMSE from the stored estimates, checks the training durations of the networks, the medians and 95th percentiles of the processing time and the paired intervals of the control variants. The option `--full` additionally rebuilds the graph from the primary packets and checks inequalities (18), (21) and (28) of the manuscript. The new results are compared with the tables in `diagnostics` in a temporary folder. On success the last printed line is PASS.

To produce your own tables and repeat the NIOVS computation, run

~~~bash
python diagnose.py replay recalculated
python replay/demo.py
~~~

The figures also need pandas and Matplotlib. `plots.py` overwrites the files in `figures`. To keep the stored checksums valid, run `verify.py` first or use a copy of the folder for new figures.

~~~bash
python plots.py
~~~

## Reproducing the experiments with communication outages

To recompute the operator estimates without the neural networks, run in turn

~~~bash
python replay/adapt_replay.py --operators-only
python replay/adapt_stats.py --operators-only
python replay/adapt_resize.py
~~~

The results are written to `replay/exp9_run`. The stored estimates in `replay/snapshot` stay unchanged. Computing the estimates of all six networks and timing them on your computer needs PyTorch with CPU support. The original experiment used Python 3.9.21, NumPy 1.26.4 and PyTorch 2.6.0+cpu on an AMD Ryzen 7 5800H. Durations depend on the environment; do not mix them with values from other runs.

~~~bash
python replay/demo.py --nets
python replay/adapt_replay.py --jobs 1
python replay/adapt_stats.py
python replay/adapt_resize.py
~~~

## Contents

| Data | Content |
|---|---|
| `replay/stream.py`, `replay/readout.py`, `replay/adapt_resize.py` | Streaming memory, readout, change of the station set; expressions (1)–(13) and Table 1 |
| `diagnose.py`, `diagnostics/sensitivity.csv`, `diagnostics/aggregate.csv` | Check of Theorem 1, (17)–(23) and (28). The field `maxdiff` holds the norm of the change of the estimate, not its error relative to the reference |
| `diagnostics/intervals.csv`, `diagnostics/paired_periods.csv` | Paired RMSE estimates for the active stations. Block lengths 2, 4 and 8 periods; the main computation uses 4 |
| `data/selected_shapes.csv`, `data/param_pairs.csv`, `replay/results/networks.py` | Number and structure of the coefficients; the main operator variant is labelled 1x (Table 2) |
| `data/exp7_tuning_summary.csv`, `data/cloud_training.csv`, `data/source_training_cost.csv`, `data/cloud_ranks.csv` | Tuning and ranks on five samples. The network time summary counts the rows `grid` and `seed`; thirty initial control runs `base` are excluded |
| `data/latency_*.csv`, `data/local_same_weights.csv`, `data/legacy_*.csv` | Single intervals with `mode=packet` and `rep=0`; accuracy computed separately for the same weights (Table 3) |
| `data/switches.csv`, `data/switch_summary.csv` | Programmatic change of the graph composition; durations of individual events in nanoseconds |
| `data/rmse.csv`, `data/pairs.csv`, `data/gate.csv`, `replay/snapshot` | RMSE of the disconnected station, comparisons and transfer states |
| `figures` | Figures in PDF, SVG and PNG |

Indices in the results start from zero; add one to match the numbering of the figures. The fields `inactive`, `retained` and `last` correspond to a zero weight of the excluded station, retained transfer and stopped transfer. In 18 cases on hil/A the ratio to a bound smaller than or equal to 10⁻¹⁰ was not computed. In the estimate tables `outage24` describes all four estimates over 24 h and `outage_h24` only the last estimate. A negative `rmse_reduction_pct` means a larger NIOVS error. The method labels «NIOVS (exact)» in `data/cloud_ranks.csv` and «NIOVS (IOVS and NIOVS together)» in `data/source_training_cost.csv` denote the NIOVS operator; the second label covers the tuning of the invariant operator IOVS together with NIOVS.

## Sources and limits

Materials of the experiments exp7, exp8 and exp9, which accompanied the development of the operator, are used. The measurement series come from [Beijing Multi-Site Air Quality, S. Chen, 2017](https://doi.org/10.24432/C5RK5G), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), and [US EPA AQS](https://www.epa.gov/aqs/obtaining-aqs-data). The data were transformed to a standardized form, and packets and masks were formed. Delays and communication outages are simulated. The arrays keep the time and station indices. Streams for evaluation are separated from the target values.

The materials reproduce the processing of the test streams with fixed weights. The supplement does not hold the full training arrays built from the original data, the original genetic-optimization project, or the five primary NIOVS tuning durations. For NIOVS, Table 3 checks the arithmetic of the ratios to the stored median and sum. The graph rebuild time was not measured for the neural networks.
