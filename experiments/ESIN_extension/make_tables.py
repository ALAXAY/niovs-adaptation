"""Statistical comparison and result tables of the extended study (manuscript Secs. 16-20, Tables 10-12).

Reads the stored estimates (experiment 11 and intermediate/) and writes tables/*.csv and tables/tables.md.
Tests: Diebold-Mariano with Newey-West variance and the Harvey-Leybourne-Newbold correction,
Wilcoxon signed-rank test, Holm correction, circular block bootstrap (2000 resamples) and
Friedman test with the Nemenyi critical difference. Runs in about a minute on one CPU core.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
E11 = ROOT.parent / "NIOVS_Exp11"
INT = ROOT / "intermediate"
OUT = ROOT / "tables"
sys.path.insert(0, str(ROOT / "src"))
import stattests as ST  # noqa: E402

OUT.mkdir(exist_ok=True)
rmse = lambda d, c: float(np.sqrt(np.mean((d[c] - d.truth) ** 2)))
NETS6 = ["GRIN", "GraFITi", "MSAGNN", "ImputeFormer", "ContiFormer", "CSDI"]
conf = json.load(open(E11 / "models/fit.json"))
mu, sd = conf["mu"], conf["sd"]

# ---------- AURN (experiment-11 protocol) ----------
m = pd.read_csv(INT / "uk_classical_main.csv")                     # estimates in ug/m3, one row per (day, site, h)
ph = pd.read_csv(E11 / "out/phase_pred.csv")                       # four connection hours, standardized network outputs
pm = ph.merge(pd.read_csv(INT / "uk_classical_phase.csv"), on=["day", "site", "start_hour"])
ind_main = pd.read_csv(INT / "uk_inductive_main.csv")
ind_phase = pd.read_csv(INT / "uk_inductive_phase.csv")

a6 = m[(m.h == 6) & m.truth.notna()].copy()                        # connection at 00 UTC, first estimate
for s_ in (2026, 2027, 2028):
    piv = ind_main[ind_main.seed == s_].pivot_table(index=["day", "site", "h"], columns="method", values="pred")
    a6 = a6.merge(piv.add_suffix(f"_{s_}").reset_index(), on=["day", "site", "h"], how="left")
a6["INCREASE"] = a6["INCREASE_2026"]
a6["IGNNK"] = a6["IGNNK_2026"]
uk_methods = NETS6 + ["IDW", "OK", "GP", "INCREASE", "IGNNK", "NIOVS_raw"]
st6 = ST.compare(a6, "NIOVS", uk_methods, block="day")

pa = pm[pm.truth.notna()].copy()                                    # all four connection hours
for c in NETS6 + ["NIOVS", "NIOVS_raw"]:
    pa[c] = pa[c] * sd + mu
for s_ in (2026, 2027, 2028):
    piv = ind_phase[ind_phase.seed == s_].pivot_table(index=["day", "site", "start_hour"], columns="method", values="pred")
    pa = pa.merge(piv.add_suffix(f"_{s_}").reset_index(), on=["day", "site", "start_hour"], how="left")
pa["INCREASE"] = pa["INCREASE_2026"]
pa["IGNNK"] = pa["IGNNK_2026"]
stA = ST.compare(pa, "NIOVS", uk_methods, block="day")
st6.assign(set="AURN_00UTC_h6").to_csv(OUT / "stat_aurn_h6.csv", index=False)
stA.assign(set="AURN_all_starts").to_csv(OUT / "stat_aurn_all_starts.csv", index=False)
print("AURN, 00 UTC: n =", len(a6), "| all starts: n =", len(pa))


def per_block_rmse(d, methods, block):
    return d.groupby(block).apply(lambda g: pd.Series({c: np.sqrt(np.mean((g[c] - g.truth) ** 2)) for c in methods}))


cd_methods = ["NIOVS", "INCREASE", "IGNNK", "GRIN", "MSAGNN", "ImputeFormer", "ContiFormer", "CSDI", "GraFITi", "IDW", "OK"]
fr_uk = ST.friedman_nemenyi(per_block_rmse(a6, cd_methods, "day").to_numpy())
fr_ukA = ST.friedman_nemenyi(per_block_rmse(pa, cd_methods, "day").to_numpy())
pd.DataFrame(dict(method=cd_methods, mean_rank_h6=fr_uk["mean_rank"], mean_rank_all=fr_ukA["mean_rank"])).assign(
    cd_h6=fr_uk["cd"], cd_all=fr_ukA["cd"], friedman_p_h6=fr_uk["p"], friedman_p_all=fr_ukA["p"],
    blocks_h6=fr_uk["N"], blocks_all=fr_ukA["N"]).to_csv(OUT / "friedman_aurn.csv", index=False)

# ---------- delay models (Sec. 19) ----------
scen = ["geo05", "geo15", "geo30", "geo60", "lognorm", "batch6", "batch24", "markov"]
rows, tests = [], []
for sc in scen:
    d = pd.read_csv(INT / f"delay/delay_{sc}{'_ablation' if sc == 'geo15' else ''}.csv")
    v = d[d.truth.notna()].copy()
    r = {"scenario": sc, "n": len(v), "own_share": float((v.n_current > 0).mean())}
    for c in ["NIOVS", "NIOVS_raw", "GRIN", "MSAGNN", "GraFITi", "IDW", "OK",
              "INCREASE_2026", "INCREASE_2027", "INCREASE_2028", "IGNNK_2026", "IGNNK_2027", "IGNNK_2028"]:
        r[c] = rmse(v, c)
    rows.append(r)
    v["INCREASE"] = v["INCREASE_2026"]
    t = ST.compare(v, "NIOVS", ["INCREASE", "IDW", "OK", "GRIN", "MSAGNN"], block="day")
    t["scenario"] = sc
    tests.append(t)
pd.DataFrame(rows).to_csv(OUT / "delay_sensitivity_rmse.csv", index=False)
pd.concat(tests).to_csv(OUT / "delay_sensitivity_tests.csv", index=False)

# ---------- EPA (Sec. 18) ----------
ep = pd.read_csv(INT / "epa/epa_pred.csv")
ev = ep[ep.truth.notna()].copy()
for k in ("GRIN", "MSAGNN", "GraFITi", "IGNNK", "INCREASE"):
    ev[k] = ev[f"{k}_2026"]
epa_methods = ["INCREASE", "IGNNK", "GRIN", "MSAGNN", "GraFITi", "IDW", "OK", "GP", "NIOVS_UK", "NIOVS_raw"]
st_epa = ST.compare(ev, "NIOVS", epa_methods, block="t0", block_len=4, time_col="t0")
st_epa.assign(set="EPA_160_40").to_csv(OUT / "stat_epa.csv", index=False)
cd_epa = ["NIOVS", "INCREASE", "IGNNK", "GRIN", "MSAGNN", "GraFITi", "IDW", "OK", "GP"]
tab_epa = per_block_rmse(ev, cd_epa, "q")
fr_epa = ST.friedman_nemenyi(tab_epa.to_numpy())
pd.DataFrame(dict(method=cd_epa, mean_rank=fr_epa["mean_rank"])).assign(
    cd=fr_epa["cd"], friedman_p=fr_epa["p"], blocks=fr_epa["N"]).to_csv(OUT / "friedman_epa.csv", index=False)
pst = tab_epa.copy()
pst["best_other"] = pst[["INCREASE", "MSAGNN", "IDW", "OK"]].min(axis=1)
pst["gain_vs_increase"] = pst.INCREASE - pst.NIOVS
pst.to_csv(OUT / "epa_per_station_rmse.csv")
print("EPA: n =", len(ev), "| NIOVS better than INCREASE at", int((pst.gain_vs_increase > 0).sum()), "of", len(pst), "stations")

# ---------- timing (Sec. 16, Fig. 4) ----------
tm = pd.read_csv(INT / "timing/timing_scale.csv")
tsum = tm.groupby(["region", "sites", "method"]).total_ns.describe(percentiles=[.25, .5, .75])[["25%", "50%", "75%"]].div(1e6)
tsum.reset_index().rename(columns={"25%": "q25_ms", "50%": "median_ms", "75%": "q75_ms"}).to_csv(OUT / "timing_first_estimate.csv", index=False)

# ---------- ablation (Sec. 20, Table 12) ----------
bd = pd.read_csv(INT / "delay/ablation_base_estimates.csv")
base = bd[bd.truth.notna()].groupby("variant").apply(lambda d: np.sqrt(np.mean((d.est - d.truth) ** 2)))
g15 = pd.read_csv(INT / "delay/delay_geo15_ablation.csv")
g15v = g15[g15.truth.notna()]
abl = pd.DataFrame([
    ["Full algorithm, rho0 = median pairwise correlation", rmse(pa, "NIOVS"), base["NIOVS_rho0"], rmse(ev, "NIOVS")],
    ["Without fallback estimation", rmse(pa, "NIOVS_raw"), np.nan, rmse(ev, "NIOVS_raw")],
    ["rho0 = 0", rmse(g15v, "NIOVS_rho_0"), base["NIOVS_rho_0"], np.nan],
    ["rho0 = 1, no correlation factor", rmse(g15v, "NIOVS_rho_1"), base["NIOVS_rho_1"], np.nan],
    ["New station ignored by the base stations", np.nan, base["without_new"], np.nan],
    ["Readout coefficients fitted on AURN", np.nan, np.nan, rmse(ev, "NIOVS_UK")],
], columns=["variant", "rmse_new_station_aurn", "rmse_base_stations_aurn", "rmse_new_stations_epa"])
abl.to_csv(OUT / "ablation.csv", index=False)
print("max |NIOVS(rho0 median) - NIOVS(rho0 = 1)| at the new station:", float((g15.NIOVS - g15.NIOVS_rho_1).abs().max()))

# ---------- formatted Tables 10-12 ----------
NAME = {"NIOVS": "NIOVS", "INCREASE": "INCREASE", "IGNNK": "IGNNK", "GRIN": "GRIN", "MSAGNN": "MSAGNN",
        "ImputeFormer": "ImputeFormer", "ContiFormer": "ContiFormer", "CSDI": "CSDI", "GraFITi": "GraFITi",
        "IDW": "Inverse distance weighting", "OK": "Ordinary kriging", "GP": "Gaussian process",
        "NIOVS_raw": "NIOVS without fallback estimation", "NIOVS_UK": "NIOVS with AURN coefficients"}
f3 = lambda v, nd=3: "–" if pd.isna(v) else f"{v:.{nd}f}"
fp = lambda p: "<0.001" if p < 0.001 else f"{p:.3f}"


def md(header, body):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in body]
    return "\n".join(lines)


def rows_from(st, extra):
    return [[NAME[r.method], f3(r.rmse_method), f3(-r.rmse_diff), f"{f3(-r.ci_hi)} to {f3(-r.ci_lo)}",
             fp(r.dm_p_holm), fp(r.wilcoxon_p_holm), extra(r.method)] for r in st.sort_values("rmse_method").itertuples()]


allst = stA.set_index("method").rmse_method
t10 = [["NIOVS", f3(st6.rmse_ref.iloc[0]), "–", "–", "–", "–", f3(stA.rmse_ref.iloc[0])]] + rows_from(st6, lambda x: f3(allst[x]))
rk = dict(zip(cd_epa, fr_epa["mean_rank"]))
t11 = [["NIOVS", f3(st_epa.rmse_ref.iloc[0]), "–", "–", "–", "–", f3(rk["NIOVS"], 2)]] + rows_from(st_epa, lambda x: f3(rk[x], 2) if x in rk else "–")
H = ["Method", "RMSE, µg/m³", "Difference from NIOVS, µg/m³", "95% interval of the difference, µg/m³",
     "p, Diebold–Mariano (Holm)", "p, Wilcoxon (Holm)"]
doc = ["# Result tables of the extended study", "",
       "Generated by `make_tables.py`. Difference = RMSE(method) − RMSE(NIOVS); positive values mean that NIOVS is more accurate.", "",
       "## Table 10. AURN: RMSE of the first estimate of a new station (connection at 00 UTC; last column: four connection hours)", "",
       md(H[:1] + ["RMSE at 00 UTC, µg/m³"] + H[2:] + ["RMSE, four connection hours, µg/m³"], t10), "",
       "## Table 11. EPA: RMSE of the first estimate of new stations", "",
       md(H + ["Mean rank"], t11), "",
       "## Table 12. Contribution of the algorithm components", "",
       md(["Variant", "RMSE, new AURN station, µg/m³", "RMSE, AURN base stations, µg/m³", "RMSE, new EPA stations, µg/m³"],
          [[r.variant, f3(r.rmse_new_station_aurn), f3(r.rmse_base_stations_aurn), f3(r.rmse_new_stations_epa)] for r in abl.itertuples()]), ""]
(OUT / "tables.md").write_text("\n".join(doc), encoding="utf-8")
print((OUT / "tables.md").read_text(encoding="utf-8"))
