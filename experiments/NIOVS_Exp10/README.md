# Experiment 10. Fallback estimation after loss of the reference measurement and exclusion of a group of stations

Supplement to the article on the adaptation of the nonlinear invariant state reconstruction operator (NIOVS). The results are exploratory. All errors are computed in the standardized scale, without conversion to physical units. No retraining was performed.

In the current manuscript this experiment supports Tables 4–6, Fig. 2 and the check of inequality (28).

## Usage

Python and NumPy are sufficient. Tested with Python 3.12.16 and NumPy 2.3.5 on Linux. Run all commands from the folder that holds this file. The new algorithm is in `reserve.py`. The call `estimate(op, memory)` takes a fitted operator and the current state of the streaming memory Strict24. The result is an array of size number of stations × number of target components.

To check the checksums, the main numbers, the intervals and the edge cases, run

~~~bash
python -B verify.py
~~~

To rerun the whole experiment, use a separate copy of this folder. The commands below overwrite the numerical results. The checksums describe the original set: arrays that agree within numerical tolerance may still differ in their binary form. Measured times depend on the hardware and on background load. The rerun can be checked without comparing checksums by `python -B verify.py --recomputed`.

~~~bash
python -B test_gap.py
python -B score.py
python -B sensitivity.py
python -B controls.py
python -B bounds.py
python -B latency.py
python -B verify.py --recomputed
~~~

Do not use the Python option `-O`, which disables the `assert` checks. The `replay` subfolder holds unchanged modules of the previous experiment as dependencies and only the part of its data needed here. Use the commands of this folder. Running the old programs from `replay` separately needs the full earlier set. Network estimates are used for comparison only for the first 24 hours with one station switched off. This archive holds no files for training or rerunning the six networks.

## Computation

1. `test_gap.py` removes all messages of both groups from one or two given stations for 48 hours. The history before the outage is kept. Reference values are not loaded while the estimates are computed. The numbers of the disconnected stations are used to create the gap and to select the results; the function `restore` does not receive them.
2. The link to the local measurement is given by the first component of the first message group. When the reference is missing and no packets of the first group arrived in the current six-hour interval, the outputs of neighbours with a retained reference are weighted. The coefficients K and γ stay fixed. If the sum of weights does not exceed 10⁻⁹, the initial output is returned. The substitutions are made simultaneously. Restored values do not enter the buffer and are not used as donor estimates.
3. First only the absence of the reference was checked. After one interval with partial packet arrival was found on hil/A, the extra condition k = 0 was introduced and the computation repeated. Both variants were compared for all disconnected nodes; their estimates coincided. That the initial variant was changed on data already examined should be kept in mind when interpreting the results.
4. `score.py` computes the square root of the mean squared deviation over times, disconnected nodes, components and scenarios. The gain in per cent is 100 × (1 − RMSE of the new computation / RMSE of the control variant); a positive sign means a smaller error. A paired circular bootstrap uses 4,000 resamples with seed 29032026 and a block of 4 periods; for the main means, blocks of 2 and 8 periods are also used. All stations, pairs and time slices of a period are kept together. The 6,900 scenarios are not 6,900 independent replications. Comparisons with the network chosen for the lowest RMSE are exploratory.
5. `sensitivity.py` takes the first non-overlapping groups of four valid consecutive intervals outside the main 48-hour periods. The second variant additionally excludes four intervals on each side of every main period. These two additional checks may overlap. They are other segments of the same streams; no new independent network of stations is used. `controls.py` gives intervals for the main control comparisons.
6. `bounds.py` addresses another problem. A node or a group is removed from the graph, and only the active stations during the first four intervals are analysed. The arrays of the active stations do not depend on the data of the removed nodes, so at each step the subgraph can be obtained from the unperturbed memory by removing the corresponding rows. There is no fallback estimation here. When transfer is retained, the right-hand side of inequality (18) of the manuscript is computed with the total weight of the removed group and its weighted means; when the last link is lost, (21) is used. Instead of the norm of the full matrix, its submatrix of the rows that can change is used. If the sum of weights of the removed group is zero, the change is zero. Both bounds are checked with a tolerance of 10⁻¹⁰. The comparison by relation (28) is made after averaging the squares, normalized by the number of components; the RMSE here is computed from the initial estimates (2).
7. `latency.py` measures only the interval at hour 24 with one disconnected station. Preparing an identical state at hour 18, decoding the stream into an array of individual messages and selecting the scenario precede the measurement. The measurement includes packet reception, closing the interval, memory update, feature formation, readout and, for the new variant, the fallback operation. 32 warm-up pairs, then three repetitions in random order within the pair, seed 4813. On one thread of an Intel Xeon Platinum 8370C the time costs were estimated independently of the earlier measurements on Ryzen. A rerun on another machine will give other durations.

## Result files

| File in `result` | Data |
|---|---|
| `*_gap1.npz`, `*_gap2.npz` | Estimates and masks. Axes of the estimate array: period, step, station combination, station position in the combination, target component |
| `comparisons.csv` | Control variants for the first and second 24 h, all 48 h and individual times. The field `block` gives the block length |
| `stations.csv`, `periods.csv` | RMSE by station and mean squared errors by period |
| `spatial_controls.csv`, `sensitivity*.csv` | Simple spatial methods, additional periods and paired comparisons |
| `bounds.csv`, `deletion_periods.csv` | RMSE change after node exclusion, comparison of the bounds and sums of squares by period |
| `runtime.csv` | Time in nanoseconds for each repetition. `full_ns` is the time of the whole interval; `tail_ns` with `method=reserve` is the time of the fallback operation |

The plot for one disconnected station (Fig. 2 of the manuscript) is `graphics/supp/figures/fig2.*`, drawn by `graphics/figures.py` from `graphics/source/outages.csv`.

The labels `original` and `reserve` denote the initial and the proposed variant. `uniform` uses equal weights when the fallback is triggered. `always` transfers the neighbours' estimates at k = 0 regardless of the local reference. `raw_anchor` transfers their reference measurements with the same weights at k = 0. The suffix `_plus` means applying the fallback with NIOVS weights to the stored output of the corresponding network; the neighbour weights were not optimized separately for the networks. In the bounds table, `all` covers all comparisons, `positive` only a positive weight of the excluded group, `inactive` a zero weight, and `retained` and `last` describe retained and stopped transfer.

## Sources

Input files come from the supplement `Fesenko_NIOVS_Supplement`. The underlying data are [Beijing Multi-Site Air Quality, S. Chen, 2017](https://doi.org/10.24432/C5RK5G), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), and [US EPA AQS](https://www.epa.gov/aqs/obtaining-aqs-data). Transformed standardized streams are used. Transmission delays and communication outages are simulated. The code and computations of this supplement were prepared with the help of ChatGPT for scientific verification by the author.
