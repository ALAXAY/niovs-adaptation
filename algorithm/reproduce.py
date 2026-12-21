"""THUR worked example (Table 8). Option --all repeats all 2,928 connections."""
import argparse
import copy
import csv
import json
from pathlib import Path
import numpy as np
from algorithm import AdaptiveNIOVS, Packet
from stream import Strict24

DATA = Path(__file__).resolve().parent / "data"
FIT = json.loads((DATA / "fit.json").read_text(encoding="utf-8"))
BASE = tuple(FIT["known"])
FRESH = ("CA1", "HP1", "HRL", "KC1", "TED2", "THUR")
SITES = BASE + FRESH
START = 244 * 24  # 01.09.2024 00:00 UTC
FILE = DATA / "uk_NIOVS.npz"


def read(name):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def prepare():
    meta = {r["code"]: [float(r["lat"]), float(r["lon"])]
            for r in read("uk_stations.csv")}
    latlon = np.asarray([meta[x] for x in SITES])
    ref = latlon[:len(BASE)]
    centre = ref.mean(axis=0)
    scale = np.array([1., np.cos(np.deg2rad(centre[0]))])
    spread = np.sqrt(np.mean(np.sum(((ref-centre)*scale)**2, axis=1)))
    xy = (latlon-centre)*scale/spread
    raw = np.array([[float(row[i] or "nan") for i in SITES]
                    for row in read("uk_pm25.csv")])
    lag = np.column_stack([np.random.default_rng(np.random.SeedSequence(
        [112026, i])).geometric(.15, len(raw))-1 for i in range(len(SITES))])
    stream = {}
    for i, name in enumerate(SITES):
        for s in range(START-48, len(raw)):
            a = int(s+lag[s, i])
            if a < START-24 or a >= len(raw) or not np.isfinite(raw[s, i]):
                continue
            value = (raw[s, i]-FIT["mu"])/FIT["sd"]
            msg = Packet(name, s, a, 0, np.array([value, 0, 0, 0, 0, 0]),
                         np.array([1, 0, 0, 0, 0, 0]))
            stream.setdefault(a-a%6, []).append(msg)
    for msgs in stream.values():
        msgs.sort(key=lambda m: (m.a, m.s, SITES.index(m.station)))
    return dict(zip(SITES, xy)), raw, lag, stream


def run(full=False):
    pos, raw, lag, stream = prepare()
    base = AdaptiveNIOVS(FILE, BASE, FIT["rho"], t0=START-24)
    np.testing.assert_allclose(base.xy, [pos[name] for name in BASE], atol=1e-12)
    reference = {(int(q["t0"]), q["site"]):q for q in read("reference.csv")}
    errors, errors_00, deviation = [], [], []
    for t in range(START-24, len(raw) if full else START+6, 6):
        msgs = stream.get(t, [])
        if t >= START:
            for site in FRESH if full else ("THUR",):
                # Each new node is registered separately. The new node
                # receives no samples of the other held-out stations.
                model = copy.deepcopy(base)
                out = model.step(msgs, active=BASE+(site,), new={site: pos[site]})
                # Ungrouped computation on the same memory.
                simple = Strict24.arrays(model.buffer)
                grouped = model.buffer.arrays()
                for name, arr in simple.items():
                    if not np.array_equal(arr, grouped[name]):
                        raise AssertionError((t, site, name))
                # The reference and stored estimates are used only after the estimate is formed.
                old = reference[t, site]
                r = out.estimate[-1, 0]
                diff = max(abs(float(old["NIOVS"])-r),
                           abs(float(old["NIOVS_raw"])-out.raw[-1, 0]))
                if diff > 1e-10:
                    raise AssertionError((t, site, diff))
                deviation.append(diff)
                physical = r*FIT["sd"]+FIT["mu"]
                j = SITES.index(site)
                values = raw[t:t+6, j]
                if np.isfinite(values).sum() != int(old["valid_hours"]):
                    raise AssertionError((t, site, "valid hours"))
                if np.isfinite(values).all():
                    truth = values.mean()
                    if abs(truth-float(old["truth"])) > 1e-10:
                        raise AssertionError((t, site, "truth"))
                    errors.append((physical-truth)**2)
                    if t % 24 == 0:
                        errors_00.append(errors[-1])
                if site == "THUR" and t == START:
                    print("THUR | 2024-09-01 00:00-06:00 UTC")
                    print("arrivals relative to 00:00", np.arange(6)+lag[t:t+6, j])
                    print("target values", values)
                    print("anchor, k, U",out.anchor[-1],out.coverage[-1],out.unique_hours)
                    w = out.reserve_weights[site]
                    a = model.op.K[-1]*np.exp(-model.gamma*out.age)*(out.anchor>=0)
                    mu, sd = FIT["mu"], FIT["sd"]
                    print("station | s*-t0 | age | K | a | weight | raw physical | weighted")
                    for i, name in enumerate(BASE):
                        z = out.raw[i,0]*sd+mu
                        print(name, out.anchor[i]-t, out.age[i],
                              *(f"{v:.9f}" for v in (model.op.K[-1,i],a[i],w[i],z,w[i]*z)))
                    print("A, raw physical, final, truth",a.sum(),out.raw[-1,0]*sd+mu,
                          physical, values.mean())
                    np.testing.assert_allclose(w@out.raw, out.estimate[-1], atol=1e-13)
        base.step(msgs)
    print("replayed", len(deviation), "max absolute difference", max(deviation))
    if full:
        assert (len(deviation), len(errors), len(errors_00)) == (2928, 2549, 643)
        rmse = np.sqrt(np.mean(errors))
        midnight = np.sqrt(np.mean(errors_00))
        np.testing.assert_allclose([rmse,midnight], [1.36322589761,1.13306561467],
                                   rtol=0,atol=1.e-9)
        print("RMSE all starts", len(errors), rmse)
        print("RMSE midnight", len(errors_00), midnight)
    print("PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true")
    run(parser.parse_args().all)

