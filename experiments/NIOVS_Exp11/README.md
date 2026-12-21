# NIOVS. Experiment 11

Connection of a station without a history of its measurements, time to the first estimate and scaling to 200 stations. Computations dated 13 December 2026. In the current manuscript this experiment supports Tables 7–9 and Figs. 3–4.

## How to check the result

Run the commands in this folder. The first check needs Python 3.12, NumPy 2.3.5 and pandas 2.2.3. No network access is needed after the dependencies are installed.

```bash
python -m pip install numpy==2.3.5 pandas==2.2.3
python -B verify.py
python -B analyse.py
python -B verify.py --no-hash
```

The first check compares the SHA-256 sums, reproduces the reference values from the hourly series, checks the number of received measurements, the sample split, the errors, the pairing of the time measurements and that grouping leaves the result unchanged. After a recomputation, the checksums of individual files may differ. For a new experiment work on a copy of the folder. Do not use Python's `-O` mode, which disables the `assert` checks.

## Rerunning

Computing the estimates needs PyTorch 2.6.0+cpu and threadpoolctl 3.6.0. Training can be skipped because all weights are stored. To reproduce the training, first run the three commands of the next subsection after installing the dependencies. `bench.py` times each method in turn on one core chosen from those available to the process. On Windows, without `sched_setaffinity`, pin the process to one core separately. The files `out/environment*.json` hold the measurement configuration.

```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install threadpoolctl==3.6.0
python -B bench.py all
python -B bench.py uk --seed 2027
python -B bench.py uk --seed 2028
python -B phases.py
python -B recheck.py
python -B analyse.py
python -B verify.py --no-hash
```

For a quick interface check, `python -B bench.py all --smoke` and `python -B recheck.py --smoke` are enough. No conclusions on speed should be drawn from the short check. Time depends on the hardware, library versions, scheduler and background load. The initial trainings of the networks may have run concurrently; training time is not compared in this experiment.

### Retraining if needed

```bash
python -B fit.py all --seed 2026
python -B fit.py all --seed 2027
python -B fit.py all --seed 2028
```

`fit.py` creates a temporary file `fit_tmp.npz`. The hil/A sample of experiment 7 fixes the feature set, the spatial and correlation scales and the decay coefficients. For the main UK experiment the matrix W and the bias b are refitted on 607 complete six-hour intervals of five stations. On 189 validation intervals the regularization coefficient 0.01 was chosen. The sum of squared residuals is divided by the number of rows; the intercept is not penalized. No new genetic search was run.

The networks were trained with AdamW, initial step 0.003, weight decay 0.01 and cosine step decay, batch size 64, up to 40 epochs. Training stopped after eight epochs without a decrease of the validation RMSE, and the state with the lowest validation RMSE was kept. CSDI used its own loss function, and its estimate averages five realizations of ten steps. The other networks minimized the mean squared error. Weights and logs are in `models`. Reference implementations from earlier experiments are in `original`. The names denote causal implementations of this project, not the official software packages of the authors of the respective papers.

## Data and limits of reproducibility

- UK AURN network, year 2024. [Network description](https://uk-air.defra.gov.uk/networks/network-info?view=aurn), [RData archive](https://uk-air.defra.gov.uk/openair/R_data/), [terms of use](https://uk-air.defra.gov.uk/data/). `uk_stations.csv` holds the names, coordinates, validation dates and SHA-256 of the individual yearly files. The selection rules are in `get_uk.py`: parameter PM2.5, latitude 51.2–51.8° N, longitude −0.65 to 0.35°. Of 12 identifiers, HORS is excluded because it has no measurement at all. TED2 has 847 values in the year. Negative values present in the source are kept. Time indices are in UTC.
- © Crown 2026 copyright Defra via uk-air.defra.gov.uk, licenced under the Open Government Licence (OGL). [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).
- [US EPA AirData](https://aqs.epa.gov/aqsweb/airdata/download_files.html), [hourly archive 88101 for 2025](https://aqs.epa.gov/aqsweb/airdata/hourly_88101_2025.zip). FEM measurements in µg/m³ at local conditions were selected. Readings of several instruments at one site for the same UTC hour were averaged. 791 positions with distinct coordinates and at least 95% of measurements available in January were selected. A NumPy generator with seed 11025 chose 200 stations without replacement. The site code has nine digits; leading zeros must be kept.
- The archive holds all CSV series used. Downloading the source files again additionally needs rdata 1.1.0 and xarray 2026.12.0. The commands `python get_uk.py sources` and `python get_us.py hourly_88101_2025.zip` overwrite the CSV files. Providers may update their archives; for exact reproduction use the stored series and checksums. The reports are not conclusions of the institutions that provided the data.

## Sample split and message formation

The base stations BDMP, BEX, CLL2, HIL and MY1 take part in the initial fitting. Training covers January–June 2024, parameter validation July and August. Each training interval needs all 30 reference values of the five stations. The first three intervals are dropped to fill the memory. Normalization and correlations are fitted on the training period. The readings and coordinates of CA1, HP1, HRL, KC1, TED2 and THUR were not used during fitting. The five base stations were chosen beforehand; the set is not a random sample of the world's networks.

Every day from 1 September to 31 December 2024, one of the six new stations was connected to the five base stations at the start of the day, giving 732 separate trials. At each step the base network has the history of the last 24 hours. For the new station, measurements made before the connection are not received, even if the message arrived later. The index h in the estimates is the end of the current six-hour interval counted from the connection. The value h=24 corresponds to the interval [18,24) h, not to the daily mean. In `phases.py` each of the four intervals is made the first one separately. These targets coincide with the main ones and must not be added to the sample size.

For PM₂.₅ one packet is sent per valid hourly value; the other positions of the 13-channel interface are masked. The arrival time is a = s + D, where s is the hour of measurement and D follows Geometric(0.15) − 1 on the non-negative integers. For station i, SeedSequence([112026, i]) is used on AURN and [113025, i] on EPA. Delays are simulated and are not part of the measured milliseconds. At the cut-off time T only messages with a < T are available. The reference is the mean of the six actually available hourly values in [T−6, T); one missing value excludes the interval from the error computation. Gaps are not replaced with zeros.

## Rebuild and timing

`extend.py` keeps the state of the existing stations, and the new one starts with an empty memory. Its coordinates are known. A row and a column are added to the dense matrix without changing the existing block. For the still unknown correlations, the median of the pairwise correlations of the known stations is taken; this value is not tuned on the validation segment. For GRIN and MSAGNN the normalized matrices are recomputed. For MSAGNN 24 elements of node vectors are added. For GraFITi, ImputeFormer and ContiFormer 48 elements are added as a weighted combination of previously obtained vectors. CSDI in this project does not read A_norm. No method calls an optimizer after the connection. The NIOVS fallback estimation of experiment 10 is included in the time of the main method.

All methods receive the same sequence of messages. The order of methods is shuffled in each trial. The state of the control copy is created before the timer starts, for an independent repetition. Registration includes extending the memory and the corresponding model structures. The first estimate includes receiving the already decoded and normalized packets one by one, closing the interval and the computation for all stations. Input preparation, physical waiting, initial training, delay generation, checks and file writing are excluded. Before timing, 16 repetitions on AURN and 12 intervals for each size on EPA are run.

EPA is used for timing at 24→25, 49→50, 99→100 and 199→200 stations. For each size, the last station is connected separately in each interval. January fixes the normalization and the links of the base stations. For the initial size the UK weights are taken, and where a station vector is needed, the mean vector of the five stations is used. The error on EPA is not evaluated under this protocol. Dates 1–14 February are used for the main timing. After analysing the time costs, `grouped.py` was implemented. On 15–28 February both implementations and all six networks were compared in pairs on the same station data and January fit. The microbenchmark checks equivalence, not independence of populations.

## Result files

| File in `out` | Content |
|---|---|
| `uk_*_pred.csv`, `phase_pred.csv` | Model outputs in the standardized scale. The field `truth` is in µg/m³. Convert an estimate by y = sd × z + mu with `models/fit.json`. |
| `physical_*.csv` | Connection date, references and estimates of all methods in µg/m³. |
| `*_cost.csv` | Duration in nanoseconds. `add` – registration, `ingest` – reception and closing, `eval` – computation. first = ingest + eval. total = add + first. `buffer_B` counts only the message memory arrays, without the graph matrix, parameters, temporary arrays and overheads. |
| `latency.csv`, `timing_comparison.csv` | Medians and 95th percentiles in ms. The flag `valid` refers to the subset with a complete reference. In US2 the field `operator` defines the comparison pair; network rows repeat for each of the two operator variants. |
| `quality.csv`, `quality_comparison.csv` | RMSE, MAE and mean deviation. The minimum over the six networks is computed separately for each slice. A positive `save_pct` means a decrease of the quantity relative to the comparison method. |
| `parity.csv`, `grouped_effect.csv` | Number of distinct reference hours, equality checks of features and outputs, separate effect of grouping. Negative `case` numbers mark warm-up. |

The group `NIOVS_raw` switches off the fallback estimation. In the groups `*_reserve` it is applied to the network outputs outside the timer. In `hil_fixed` the US W and b are kept while the normalization and graph are fitted on the UK stations. The group `partial` uses the mean of the values received in the current interval; without them `spatial` is used, i.e. the mean of the neighbours' reference measurements weighted by links and age. Auxiliary rules were compared only by accuracy. The primary network initialization is 2026, with two additional ones 2027 and 2028; results on the same references do not form additional independent observations.

Intervals come from 2,000 paired circular block resamples. For AURN the block is seven days, keeping all stations and methods of a day together; for EPA it is four consecutive six-hour intervals. Percentiles 2.5 and 97.5 are used. The lowest median time or the lowest network RMSE is chosen anew in every resample. The values describe fixed stations, one realization of delays and the given hardware, without correction for multiple comparisons. Separate medians of the components generally do not add up to the median of the total duration.

`python -B plots.py` can also be run after installing Matplotlib. The folder `out` holds both figures in PNG and PDF.
