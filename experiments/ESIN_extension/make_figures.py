"""Figures 4-8 of the manuscript (extended study) with English labels.

Reads tables/*.csv written by make_tables.py and intermediate/epa/epa_split.csv; writes
figures/fig_*.png (600 dpi) and figures/fig_*.pdf. Needs NumPy, pandas and Matplotlib.
"""
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

ROOT = Path(__file__).resolve().parent
TAB = ROOT / "tables"
FIG = ROOT / "figures"
INT = ROOT / "intermediate"
sys.path.insert(0, str(ROOT / "src"))
import figs as FG  # noqa: E402

FIG.mkdir(exist_ok=True)
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)   # Liberation Serif if Times New Roman is absent
SERIES = ["#2F75B5", "#C55A11", "#5E8C4F", "#6E5A9E", "#B0574C", "#B8742F", "#4F74A8", "#262626"]
MARKERS = ("o", "s", "^", "D", "v", "P", "X", "h")
INK = "#262626"
CM_DIV = LinearSegmentedColormap.from_list("div", ["#A8432C", "#E3A77F", "#F7F3EE", "#9CC3DD", "#163E66"])
NAME = {"NIOVS": "NIOVS", "INCREASE": "INCREASE", "IGNNK": "IGNNK", "GRIN": "GRIN", "MSAGNN": "MSAGNN",
        "ImputeFormer": "ImputeFormer", "ContiFormer": "ContiFormer", "CSDI": "CSDI", "GraFITi": "GraFITi",
        "IDW": "Inverse distances", "OK": "Kriging", "GP": "Gaussian process",
        "NIOVS_raw": "NIOVS without fallback", "NIOVS_UK": "NIOVS, AURN coefficients"}


def style(grid=False, size=9.5):
    plt.rcParams.update({
        "font.family": ["Times New Roman", "Liberation Serif", "DejaVu Serif"], "mathtext.fontset": "stix",
        "font.size": size, "axes.titlesize": size, "axes.labelsize": size, "xtick.labelsize": size - 1,
        "ytick.labelsize": size - 1, "legend.fontsize": size - 1, "axes.linewidth": 0.7,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": grid, "axes.axisbelow": True,
        "grid.color": "#CFCFCF", "grid.linewidth": 0.45, "grid.linestyle": (0, (1, 1.6)),
        "xtick.direction": "in", "ytick.direction": "in", "lines.linewidth": 1.3, "pdf.fonttype": 42,
        "axes.unicode_minus": True, "legend.frameon": False})


def num(v, nd=2):
    return ("%." + str(int(nd)) + "f") % v


def panel(ax, letter, x=-0.02, y=1.03):
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=10.5, ha="left", va="bottom")


def legend_below(ax, ncol=3, y=-0.20):
    h, lab = ax.get_legend_handles_labels()
    ax.legend(h, lab, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol, fontsize=8, frameon=False)


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=600, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def ci_points(ax, labels, est, lo, hi, nd=2, color=SERIES[0]):
    """Point estimates with 95% intervals; filled points: the interval excludes zero."""
    y = np.arange(len(labels))[::-1]
    for yi, e, a, b in zip(y, est, lo, hi):
        sig = (a > 0) or (b < 0)
        ax.plot([a, b], [yi, yi], color=color, lw=1.4, solid_capstyle="butt")
        ax.plot([a, a], [yi - 0.12, yi + 0.12], color=color, lw=1.0)
        ax.plot([b, b], [yi - 0.12, yi + 0.12], color=color, lw=1.0)
        ax.plot(e, yi, "o", ms=5.5, mfc=color if sig else "white", mec=color, mew=1.1, zorder=3)
        ax.annotate(num(e, nd), (max(b, 0.0), yi), xytext=(5, 0), textcoords="offset points", va="center", fontsize=8)
    ax.axvline(0, color=INK, lw=0.7, ls=(0, (4, 2)))
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_ylim(-0.6, len(labels) - 0.4)
    span = float(np.max(hi) - np.min(lo))
    ax.set_xlim(float(np.min(lo)) - 0.06 * span, float(np.max(hi)) + 0.24 * span)
    ax.grid(True, axis="x")


st6 = pd.read_csv(TAB / "stat_aurn_h6.csv")
st_epa = pd.read_csv(TAB / "stat_epa.csv")

# ---------- Fig. 5: RMSE difference with 95% intervals ----------
style()


def ci_frame(st, drop):
    s = st[~st.method.isin(drop)].assign(delta=-st.rmse_diff, lo=-st.ci_hi, hi=-st.ci_lo).sort_values("delta")
    return [NAME[m] for m in s.method], s.delta.to_numpy(), s.lo.to_numpy(), s.hi.to_numpy()


fig, axs = plt.subplots(1, 2, figsize=(6.2, 3.5), gridspec_kw=dict(wspace=1.25))
for ax, st, drop, nd, let in ((axs[0], st6, ["GraFITi", "GP"], 2, "a"), (axs[1], st_epa, ["GraFITi"], 3, "b")):
    ci_points(ax, *ci_frame(st, drop), nd=nd)
    ax.set_xlabel("RMSE of the method minus RMSE of NIOVS, µg/m³")
    panel(ax, let)
# Shows: Dot plot: RMSE of each method minus RMSE of NIOVS with 95% CI; (a) AURN 643 windows, (b) EPA 2174 windows.
# Methods:
# 1. First 6-h estimate of a newly connected station; AURN: 6 new stations, connection at 00 UTC, Sep-Dec 2024; EPA: 40 new of 200 stations, 15-28 Feb 2025, four connection hours.
# 2. Trained methods for training seed 2026; GraFITi left out (its differences exceed the scale); on AURN the Gaussian process equals kriging and is left out.
# 3. Point = RMSE(method) - RMSE(NIOVS) on the same windows; positive values mean a larger error than NIOVS.
# 4. 95% CI: circular block bootstrap, 2000 resamples, blocks of 7 days (AURN) or 4 six-hour intervals (EPA); filled points: CI excludes zero.
save(fig, "fig_rmse_diff_ci")

# ---------- Fig. 6: critical-difference diagrams ----------
style()
fu = pd.read_csv(TAB / "friedman_aurn.csv")
fe = pd.read_csv(TAB / "friedman_epa.csv")
fig, axs = plt.subplots(2, 1, figsize=(5.85, 4.5), gridspec_kw=dict(hspace=0.30))
FG.cd_diagram(axs[0], [NAME[m] for m in fu.method], fu.mean_rank_h6.to_numpy(), float(fu.cd_h6.iloc[0]), num, highlight="NIOVS", hi=SERIES[0])
FG.cd_diagram(axs[1], [NAME[m] for m in fe.method], fe.mean_rank.to_numpy(), float(fe.cd.iloc[0]), num, highlight="NIOVS", hi=SERIES[0])
panel(axs[0], "a", y=1.0)
panel(axs[1], "b", y=1.0)
# Shows: Critical-difference diagrams of mean RMSE ranks (1 = best); (a) AURN, 122 days, 11 methods; (b) EPA, 40 stations, 9 methods.
# Methods:
# 1. RMSE of the first 6-h estimate per block: per test day on AURN (connection at 00 UTC), per new station on EPA.
# 2. Methods ranked within each block (1 = lowest RMSE); trained methods for training seed 2026.
# 3. Friedman test across blocks, then the Nemenyi critical difference at alpha = 0.05.
# 4. Thick bars join methods whose mean ranks differ by less than the critical difference.
save(fig, "fig_cd_ranks")

# ---------- Fig. 7: EPA map ----------
style()
split = pd.read_csv(INT / "epa/epa_split.csv")
pst = pd.read_csv(TAB / "epa_per_station_rmse.csv")
newst = split[split.role == "new"].reset_index(drop=True)
basest = split[split.role == "base"]
g = pst.merge(newst.reset_index().rename(columns={"index": "q"}), on="q")
fig, ax = plt.subplots(figsize=(6.0, 3.9))
ax.scatter(basest.lon, basest.lat, s=7, color="#9A9A9A", lw=0, zorder=1, label="Base stations")
nrm = mcolors.TwoSlopeNorm(vmin=-0.55, vcenter=0.0, vmax=0.55)
for sel, mk, lab in ((g.gain_vs_increase > 0, "^", "New stations, lower RMSE of NIOVS"),
                     (g.gain_vs_increase <= 0, "v", "New stations, lower RMSE of INCREASE")):
    sc = ax.scatter(g.lon[sel], g.lat[sel], c=g.gain_vs_increase[sel], cmap=CM_DIV, norm=nrm, marker=mk, s=46,
                    edgecolor=INK, lw=0.6, zorder=3, label=lab)
ax.set_aspect(1 / np.cos(np.deg2rad(38)))
ax.set_xlabel("Longitude, °")
ax.set_ylabel("Latitude, °")
ax.margins(0.04)
cb = fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.02)
cb.outline.set_visible(False)
cb.set_label("RMSE of INCREASE minus RMSE of NIOVS, µg/m³", fontsize=8.5)
cb.ax.tick_params(labelsize=8)
legend_below(ax, ncol=2)
# Shows: Map scatter of EPA stations (longitude across, latitude up): 160 base stations grey, 40 new stations coloured by RMSE(INCREASE) - RMSE(NIOVS).
# Methods:
# 1. EPA PM2.5 network, 200 stations, random split (seed 2026) into 160 base and 40 new stations.
# 2. Each new station connected alone at 00/06/12/18 UTC, 15-28 Feb 2025; first 6-h estimate scored against the measured mean.
# 3. Per-station RMSE over its scored windows; colour and marker give RMSE(INCREASE, seed 2026) minus RMSE(NIOVS); upward triangle = NIOVS lower.
# 4. No basemap; longitude axis scaled by cos(38 degrees).
save(fig, "fig_epa_map")

# ---------- Fig. 4: latency against network size ----------
style(grid=True)
te = pd.read_csv(TAB / "timing_first_estimate.csv")
te = te[te.region == "EPA"]
series_def = [("NIOVS", "NIOVS, streaming memory update"), ("NIOVS_grouped", "NIOVS with grouping"),
              ("NIOVS_rebuilt", "NIOVS with memory rebuilt from packets"), ("INCREASE", "INCREASE"), ("IGNNK", "IGNNK")]
fig, ax = plt.subplots(figsize=(6.2, 3.4))
for k, (mth, lab) in enumerate(series_def):
    d = te[te.method == mth].sort_values("sites")
    ax.errorbar(d.sites, d.median_ms, yerr=[d.median_ms - d.q25_ms, d.q75_ms - d.median_ms], color=SERIES[k],
                marker=MARKERS[k], ms=5, lw=1.3, capsize=2.5, label=lab, ls=["-", "-", "--", "-", "-."][k])
ax.set_xscale("log")
ax.set_yscale("log")
ax.xaxis.set_major_locator(FixedLocator([25, 50, 100, 200]))
ax.xaxis.set_minor_locator(NullLocator())
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{int(v)}"))
ax.yaxis.set_major_locator(FixedLocator([0.5, 1, 2, 5, 10]))
ax.yaxis.set_minor_locator(NullLocator())
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: "%g" % v))
ax.set_xlabel("Number of stations in the network")
ax.set_ylabel("Time of the first estimate, ms")
ax.margins(0.05)
legend_below(ax, ncol=2)
# Shows: Log-log line plot: network size (25-200 stations) across, median time of the first estimate (ms) up, five methods.
# Methods:
# 1. EPA network subsets of 25, 50, 100 and 200 stations; the last station joins the others at each of 56 six-hour intervals, 1-14 Feb 2025.
# 2. One pinned CPU core and one thread (Intel Xeon 2.10 GHz); time = connection + reception of the interval's packets + estimate of all stations.
# 3. INCREASE and IGNNK keep the same 24-h packet window as the networks of experiment 11; NIOVS variants: streaming memory, grouping by reference hour, memory rebuilt from 24 h of packets.
# 4. Point = median, bar = interquartile range of the 56 intervals; both axes logarithmic.
save(fig, "fig_latency_scale")

# ---------- Fig. 8: sensitivity to the delay model ----------
style()
ds = pd.read_csv(TAB / "delay_sensitivity_rmse.csv")
for k in ("INCREASE", "IGNNK"):
    ds[k] = ds[[f"{k}_{s}" for s in (2026, 2027, 2028)]].mean(axis=1)
cols = ["NIOVS", "INCREASE", "IGNNK", "GRIN", "MSAGNN", "OK", "IDW"]
row_lab = {"geo05": "Geometric delays,\nmean 19 h", "geo15": "Geometric delays,\nmean 5.7 h (fitting)",
           "geo30": "Geometric delays,\nmean 2.3 h", "geo60": "Geometric delays,\nmean 0.67 h",
           "lognorm": "Log-normal delays,\nmedian 3 h", "batch6": "Batch transfer\nonce in 6 h",
           "batch24": "Batch transfer\nonce in 24 h", "markov": "Markov communication\noutages, mean 6 h"}
col_lab = ["NIOVS", "INCREASE", "IGNNK", "GRIN", "MSAGNN", "Kriging", "Inverse\ndistances"]
M = ds.set_index("scenario").loc[list(row_lab), cols]
R = np.log2(M.div(M.NIOVS, axis=0).to_numpy())
norm = mcolors.TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=1.5)
cmap = CM_DIV.reversed()
fig, ax = plt.subplots(figsize=(5.65, 4.3))
im = ax.imshow(np.clip(R, -1.0, 1.5), cmap=cmap, norm=norm, aspect="auto")
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        rgb = np.array(mcolors.to_rgb(cmap(norm(np.clip(R[i, j], -1.0, 1.5)))))
        lum = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
        ax.text(j, i, num(M.iloc[i, j], 2), ha="center", va="center", fontsize=8, color="white" if lum < 0.45 else INK)
ax.set_xticks(range(len(col_lab)))
ax.set_xticklabels(col_lab)
ax.set_yticks(range(len(row_lab)))
ax.set_yticklabels(list(row_lab.values()))
ax.set_xlabel("Method for the first estimate of a new station")
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02, ticks=np.log2([0.5, 0.75, 1, 1.5, 2, 2.8]))
cb.ax.set_yticklabels(["0.5", "0.75", "1", "1.5", "2", "≥2.8"], fontsize=8)
cb.set_label("RMSE of the method relative to NIOVS", fontsize=8.5)
cb.outline.set_visible(False)
# Shows: Heatmap: delay models (rows) by methods (columns), cell = RMSE (µg/m3), colour = ratio to NIOVS.
# Methods:
# 1. AURN experiment-11 protocol: 6 new stations connected at 00/06/12/18 UTC, Sep-Dec 2024, first 6-h estimate, 2549 scored windows.
# 2. Arrival delays replaced by eight models; no method was refitted (all were fitted under geometric delays with mean 5.7 h).
# 3. Cell value = RMSE against the measured 6-h mean; INCREASE and IGNNK = mean RMSE of three training seeds.
# 4. Kriging and inverse distances use the new station's own delivered values when any arrived, otherwise spatial interpolation.
# 5. Colour = log ratio of the method's RMSE to that of NIOVS, clipped at 2.8.
save(fig, "fig_delay_heatmap")
print("figures written to", FIG)
