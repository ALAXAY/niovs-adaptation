"""AURN baselines for the first estimate of a newly connected station (manuscript Sec. 17, Table 10).

Spatial interpolation (inverse distance weighting, ordinary kriging, Gaussian process) and inductive
graph networks (IGNNK, INCREASE; three training seeds) on the experiment-11 protocol: six new
stations, Sep-Dec 2024, connection at 00 UTC (main) and at 00/06/12/18 UTC (all starts).

Writes intermediate/uk_classical_{main,phase}.csv and intermediate/uk_inductive_{main,phase}.csv.
By default the saved network weights in intermediate/models are used; --train refits them
(CPU, roughly one hour) and overwrites the weights and intermediate/uk_inductive_fitlog.csv.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
E11 = ROOT.parent / "NIOVS_Exp11"
INT = ROOT / "intermediate"
sys.path.insert(0, str(ROOT / "src"))
import classical as C  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--train", action="store_true", help="refit IGNNK and INCREASE instead of loading saved weights")
A = ap.parse_args()

KNOWN = ["BDMP", "BEX", "CLL2", "HIL", "MY1"]
UNKNOWN = ["CA1", "HP1", "HRL", "KC1", "TED2", "THUR"]
LIM, TEST = 182 * 24, 244 * 24          # end of training (1 July 2024), start of test (1 Sep 2024)

tab = pd.read_csv(E11 / "data/uk_pm25.csv", index_col=0, parse_dates=True)[KNOWN + UNKNOWN]
raw = tab.to_numpy()
meta = pd.read_csv(E11 / "data/uk_stations.csv").set_index("code").loc[KNOWN + UNKNOWN]
latlon = meta[["lat", "lon"]].to_numpy()


def delays(n, m, seed, p=0.15):
    """Arrival delays of experiment 11: Geometric(p) - 1 hours, one generator per station."""
    return np.stack([np.random.default_rng(np.random.SeedSequence([seed, i])).geometric(p, n) - 1
                     for i in range(m)], axis=1)


lag = delays(*raw.shape, 112026)
xy = C.to_km(latlon, latlon[:5])
B = list(range(5))

# ---------- spatial interpolation ----------
win = C.training_windows(raw, B, LIM)
vg = C.fit_spherical(xy[:5], win)
gp = C.fit_gp(xy[:5], win)
print("variogram", vg, "| gp", gp, flush=True)
phys = pd.read_csv(E11 / "out/physical_2026.csv")
rows = []
for r in phys.itertuples():
    q = 5 + UNKNOWN.index(r.site)
    t0 = TEST + 24 * r.day
    e = C.estimate(raw, lag, B, q, xy[:5], xy[q], t0, t0 + r.h, vg, gp)
    e.update(day=r.day, site=r.site, h=r.h)
    rows.append(e)
m = phys.merge(pd.DataFrame(rows), on=["day", "site", "h"])
ph = pd.read_csv(E11 / "out/phase_pred.csv")
prow = []
for r in ph.itertuples():
    q = 5 + UNKNOWN.index(r.site)
    t = int(r.t0)
    e = C.estimate(raw, lag, B, q, xy[:5], xy[q], t, t + 6, vg, gp)
    e.update(day=r.day, site=r.site, start_hour=r.start_hour)
    prow.append(e)
pcl = pd.DataFrame(prow)
INT.mkdir(exist_ok=True)
m.to_csv(INT / "uk_classical_main.csv", index=False)
pcl.to_csv(INT / "uk_classical_phase.csv", index=False)
v = m[(m.h == 6) & m.truth.notna()]
print("RMSE, 00 UTC, first estimate, n =", len(v),
      {c: round(float(np.sqrt(np.mean((v[c] - v.truth) ** 2))), 4) for c in ["NIOVS", "IDW", "OK", "GP"]}, flush=True)

# ---------- inductive networks ----------
import torch  # noqa: E402
import inductive as I  # noqa: E402

conf = json.load(open(E11 / "models/fit.json"))
mu, sd = conf["mu"], conf["sd"]
z = (raw - mu) / sd
fitted = {}
(INT / "models").mkdir(exist_ok=True)
if A.train:
    torch.set_num_threads(2)
    train_times = np.arange(48, LIM)
    val_cases = [(24 * d + h, k, 24 * d) for d in range(LIM // 24, TEST // 24) for h in (6, 12, 18, 24) for k in range(5)]
    fitlog = []
    for kind in ["IGNNK", "INCREASE"]:
        for seed in [2026, 2027, 2028]:
            mdl, info = I.fit(kind, z, xy[:5], B, train_times, val_cases, seed=seed, epochs=80, patience=12)
            torch.save(mdl.state_dict(), INT / f"models/uk_{kind}_{seed}.pt")
            fitted[(kind, seed)] = (mdl, info["sigma"])
            fitlog += info["history"]
            print(kind, seed, "best epoch", info["epoch"], "validation RMSE (std.)", round(info["best"], 4), flush=True)
    pd.DataFrame(fitlog).to_csv(INT / "uk_inductive_fitlog.csv", index=False)
else:
    _, sig = I.kernel_graph(xy[:5])
    for kind in ["IGNNK", "INCREASE"]:
        for seed in [2026, 2027, 2028]:
            mdl = I.IGNNK() if kind == "IGNNK" else I.INCREASE()
            mdl.load_state_dict(torch.load(INT / f"models/uk_{kind}_{seed}.pt", weights_only=True))
            fitted[(kind, seed)] = (mdl.eval(), sig)

torch.set_num_threads(1)


def run_inductive(rows_iter, key_cols):
    out = []
    for kind, seed in fitted:
        mdl, sig = fitted[(kind, seed)]
        J = I.Joined(kind, mdl, sig)
        for r in rows_iter():
            q = 5 + UNKNOWN.index(r["site"])
            t0 = int(r["t0"])
            T = t0 + int(r["h"])
            cols = B + [q]
            c0 = time.perf_counter_ns()
            J.join(xy[cols])
            x, msk = I.window_inputs(z, lag[T - 24:T][:, cols], cols, T, 24, {5: t0})
            est = J.estimate(x, msk)
            c1 = time.perf_counter_ns()
            out.append({**{k: r[k] for k in key_cols}, "method": kind, "seed": seed, "pred": est * sd + mu, "ns": c1 - c0})
    return pd.DataFrame(out)


main_rows = lambda: (dict(day=r.day, site=r.site, h=r.h, t0=TEST + 24 * r.day) for r in phys.itertuples())
phase_rows = lambda: (dict(day=r.day, site=r.site, start_hour=r.start_hour, t0=int(r.t0), h=6) for r in ph.itertuples())
ind_main = run_inductive(main_rows, ["day", "site", "h"])
ind_phase = run_inductive(phase_rows, ["day", "site", "start_hour"])
ind_main.to_csv(INT / "uk_inductive_main.csv", index=False)
ind_phase.to_csv(INT / "uk_inductive_phase.csv", index=False)
mm = ind_main.merge(phys[["day", "site", "h", "truth"]], on=["day", "site", "h"])
mm = mm[(mm.h == 6) & mm.truth.notna()]
for (kind, seed), d in mm.groupby(["method", "seed"]):
    print(kind, seed, "n", len(d), "RMSE", round(float(np.sqrt(np.mean((d.pred - d.truth) ** 2))), 4))
