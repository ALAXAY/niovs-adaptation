"""Accuracy of the first estimate for a newly connected EPA station (manuscript Sec. 18, Table 11, Fig. 7).

160 base stations / 40 new (seed 2026).  Fit on January 2025, model selection on 1-14 February,
test on 15-28 February: every new station is connected alone at 00, 06, 12 and 18 UTC and the
first estimate (mean of the next 6 h) is scored.  Delays: delays(..., 113025) of experiment 11,
tied to the station's original column.  Imports the author's experiment-11 modules read-only.
Writes only to OUT (argument).
"""
import sys, os, json, copy, time, argparse
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--e11", required=True); ap.add_argument("--ext", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--seeds", default="2026,2027,2028"); ap.add_argument("--nets", default="GRIN,MSAGNN,GraFITi")
ap.add_argument("--smoke", action="store_true")
A = ap.parse_args()
sys.path.insert(0, A.e11); sys.path.insert(0, A.ext)
from common import *                      # noqa: author's protocol (threads = 1)
from extend import memory_plus, append, read
from packets import as_messages, receive
from reserve import restore
import classical as C
import inductive as I

OUT = Path(A.out); OUT.mkdir(parents=True, exist_ok=True)
SEEDS = [int(s) for s in A.seeds.split(",")]; NETS3 = A.nets.split(",")
log = lambda *a: print(*a, flush=True)

# ------------------------------------------------------------------ data and split
d1 = pd.read_csv(D / "us_pm25.csv", index_col=0, parse_dates=True)
d2 = pd.read_csv(D / "us_holdout.csv", index_col=0, parse_dates=True)
assert list(d1.columns) == list(d2.columns)
dat = pd.concat([d1, d2]); assert len(dat) == 1416 and (dat.index.to_series().diff().dropna() == pd.Timedelta("1h")).all()
loc = pd.read_csv(D / "us_stations.csv", dtype={"station": str}); assert list(loc.station) == list(dat.columns)
NB, NN = 160, 40
rng = np.random.default_rng(2026)
new = np.sort(rng.choice(200, NN, replace=False)); base = np.setdiff1d(np.arange(200), new)
order = np.r_[base, new]
raw = dat.to_numpy()[:, order]; latlon = loc[["Latitude", "Longitude"]].to_numpy()[:, :][order]
dly = delays(*dat.shape, 113025)[:, order]
FIT, VAL, TEST0 = 744, 1080, 1080           # 1 Feb, 15 Feb
mu, sd = float(np.nanmean(raw[:FIT, :NB])), float(np.nanstd(raw[:FIT, :NB]))
z = (raw - mu) / sd
xy = coords(latlon, latlon[:NB]); xykm = C.to_km(latlon, latlon[:NB])
log("missing share base/new", np.isnan(raw[:, :NB]).mean().round(3), np.isnan(raw[:, NB:]).mean().round(3), "mu sd", round(mu, 3), round(sd, 3))
pd.DataFrame(dict(station=loc.station.to_numpy()[order], lat=latlon[:, 0], lon=latlon[:, 1], role=["base"] * NB + ["new"] * NN)).to_csv(OUT / "epa_split.csv", index=False)

cfg, rho = basegraph(raw[:FIT, :NB], xy[:NB])
msgs = series(z, dly)

# ------------------------------------------------------------------ training windows on base stations
op0 = NIOVS(**cfg)
ident = copy.copy(op0); ident.W = np.eye(len(op0.W)); ident.b = np.zeros(len(op0.W))
buf = Strict24(NB); rows = []
for j, e in enumerate(msgs):
    t = (j + 1) * 6
    if t > VAL: break
    buf.ingest(t, select(e, NB))
    if t < 24: continue
    blk = z[t - 6:t, :NB]
    y = np.where(np.isfinite(blk).all(0), np.nanmean(np.where(np.isfinite(blk), blk, np.nan), 0), np.nan)
    a = buf.arrays()
    rows.append((t, ident.predict_arrays(a), *[w[0] for w in buf.grid()], y[:, None]))
ts, phi, gx, gm, gl, yy = map(np.stack, zip(*rows))
fit, val = ts <= FIT, ts > FIT
log("windows fit/val", fit.sum(), val.sum())

# NIOVS readout refit on EPA base stations (ridge, as fit.prepare, rows with complete targets only)
P = phi[fit].reshape(-1, phi.shape[2]); Y = yy[fit].reshape(-1, 1); ok = np.isfinite(Y[:, 0]); P, Y = P[ok], Y[ok]
pm, ym = P.mean(0), Y.mean(0); Pc, Yc = P - pm, Y - ym
Pv = phi[val].reshape(-1, phi.shape[2]); Yv = yy[val].reshape(-1, 1); okv = np.isfinite(Yv[:, 0])
choices = []
for lam in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, .1, 1.):
    coef = np.linalg.solve(Pc.T @ Pc + lam * len(Pc) * np.eye(Pc.shape[1]), Pc.T @ Yc); icp = ym - pm @ coef
    choices.append((float(np.sqrt(np.mean((Pv[okv] @ coef + icp - Yv[okv]) ** 2))), lam, coef, icp))
err, lam, Wf, bf = min(choices, key=lambda c: c[0])
op = NIOVS(**{**cfg, "W": Wf, "b": bf})
uk = np.load(Path(A.e11) / "models/uk_NIOVS.npz"); op_uk_W, op_uk_b = uk["W"], uk["b"]
hil = np.load(Path(A.e11) / "original/hil_A_1x.npz"); op_hil_W, op_hil_b = hil["W"], hil["b"]
log("NIOVS ridge lam", lam, "val rmse std", round(err, 4))
json.dump(dict(mu=mu, sd=sd, rho=rho, lam=lam, val_rmse_std=err, grid=[dict(lam=c[1], rmse_std=c[0]) for c in choices]), open(OUT / "epa_niovs_fit.json", "w"), indent=2)

# ------------------------------------------------------------------ author's networks, retrained on EPA base stations
torch.set_num_threads(2)
GX, GM, GL, GY = (torch.from_numpy(a.astype(np.float32)) for a in (gx, gm, gl, yy))
GYm = torch.isfinite(GY); GY0 = torch.nan_to_num(GY)
tr_ids, va_ids = np.where(fit)[0], np.where(val)[0]

def fitnet(name, seed, batch=16, epochs=40, patience=8):
    torch.manual_seed(seed); rng_ = np.random.default_rng(seed)
    model = build(name, op.K)
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best, at, keep, hist = np.inf, 0, None, []
    t_ = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        ids = rng_.permutation(tr_ids)
        for k in range(0, len(ids), batch):
            ix = ids[k:k + batch]
            out = model(GX[ix], GM[ix], GL[ix])
            loss = (((out - GY0[ix]) ** 2) * GYm[ix]).sum() / GYm[ix].sum()
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        sch.step(); model.eval()
        with torch.inference_mode():
            se, n = 0., 0
            for k in range(0, len(va_ids), batch):
                ix = va_ids[k:k + batch]; out = model(GX[ix], GM[ix], GL[ix])
                se += float((((out - GY0[ix]) ** 2) * GYm[ix]).sum()); n += int(GYm[ix].sum())
        e = (se / n) ** .5; hist.append(dict(model=name, seed=seed, epoch=ep, rmse_val_std=e, sec=time.time() - t_))
        if e < best: best, at, keep = e, ep, {k_: v.detach().clone() for k_, v in model.state_dict().items()}
        if ep - at >= patience or (A.smoke and ep >= 2): break
    model.load_state_dict(keep); model.eval().requires_grad_(False)
    log(name, seed, "best", at, round(best, 4), "sec", round(time.time() - t_, 1))
    torch.save(keep, OUT / f"epa_{name}_{seed}.pt")
    return model, hist

nets, hist = {}, []
for name in NETS3:
    for s in SEEDS:
        nets[(name, s)], h = fitnet(name, s); hist += h
pd.DataFrame(hist).to_csv(OUT / "epa_nets_fitlog.csv", index=False)

# ------------------------------------------------------------------ IGNNK / INCREASE
vr = np.random.default_rng(7)
vcases = [(24 * d + h, int(k), 24 * d) for d in range(FIT // 24, VAL // 24) for h in (6, 12, 18, 24) for k in vr.choice(NB, 20, replace=False)]
ind, ihist = {}, []
for kind in ["IGNNK", "INCREASE"]:
    for s in SEEDS:
        t_ = time.time()
        mdl, info = I.fit(kind, z, xy[:NB], list(range(NB)), np.arange(48, FIT), vcases, seed=s,
                          epochs=2 if A.smoke else 80, patience=12)
        torch.save(mdl.state_dict(), OUT / f"epa_{kind}_{s}.pt")
        ind[(kind, s)] = I.Joined(kind, mdl, info["sigma"]); ihist += info["history"]
        log(kind, s, "best", info["epoch"], round(info["best"], 4), "sec", round(time.time() - t_, 1))
pd.DataFrame(ihist).to_csv(OUT / "epa_inductive_fitlog.csv", index=False)

# ------------------------------------------------------------------ classical
win = C.training_windows(raw, list(range(NB)), FIT)
vg = C.fit_spherical(xykm[:NB], win); gp = C.fit_gp(xykm[:NB], win, max_windows=100)
log("variogram", {k: round(float(v), 3) for k, v in vg.items()}, "gp", {k: round(float(v), 3) for k, v in gp.items()})
json.dump(dict(variogram={k: float(v) for k, v in vg.items()}, gp={k: float(v) for k, v in gp.items()}), open(OUT / "epa_classical_fit.json", "w"), indent=2)

# ------------------------------------------------------------------ test: one new station at a time
torch.set_num_threads(1)
per_q = {}
for q in range(NB, NB + NN):
    mq = {"NIOVS": copy.deepcopy(op)}
    append(mq["NIOVS"], "NIOVS", Strict24(NB), xy[:NB], xy[q], op.K, cfg["hp"], rho)
    for key, mdl in nets.items():
        c = copy.deepcopy(mdl); append(c, key[0], Window(NB), xy[:NB], xy[q], op.K, cfg["hp"], rho); mq[key] = c
    per_q[q] = mq
opb, netb = Strict24(NB), Window(NB)
res = []
with torch.inference_mode():
    for j in range((TEST0 - 24) // 6, len(msgs)):
        t = 6 * j
        if t >= TEST0 and t + 6 <= len(raw):
            for q in range(NB, NB + NN):
                msg = as_messages(select(msgs[j], NB, q, t))
                a_ = memory_plus(opb); n_ = memory_plus(netb)
                receive(a_, t + 6, msg); receive(n_, t + 6, msg)
                mq = per_q[q]; m0 = mq["NIOVS"]; arr = a_.arrays()
                r, rawp = read(m0, "NIOVS", a_)
                row = dict(t0=t, day=t // 24, start_hour=t % 24, q=q - NB)
                row["NIOVS"] = float(r[-1, 0]); row["NIOVS_raw"] = float(rawp[-1, 0])
                for tag, (Wx, bx) in {"NIOVS_UK": (op_uk_W, op_uk_b), "NIOVS_hil": (op_hil_W, op_hil_b)}.items():
                    us = copy.copy(m0); us.W, us.b = Wx, bx
                    row[tag] = float(restore(us, arr, us.predict_arrays(arr))[-1, 0])
                s_ = arr["s_star_p0"][0]; age = arr["age_p0"][0].astype(int); kk = float(arr["k_avail_bin"][0, -1])
                w = m0.K[-1] * m0.gamma[age] * (s_ >= 0); za = arr["z_anchor"][0, :, 0]
                near = float(w @ za / w.sum()) if w.sum() > 1e-9 else 0.
                row["spatial"] = near; row["partial"] = float(arr["y_part"][0, -1, 0]) if kk > 0 else near
                row["n_current"] = int(round(kk * 6))
                for key in nets:
                    row[f"{key[0]}_{key[1]}"] = float(read(mq[key], key[0], n_)[0][-1, 0])
                cols = list(range(NB)) + [q]
                x_, m_ = I.window_inputs(z, dly[t + 6 - 24:t + 6][:, cols], cols, t + 6, 24, {NB: t})
                for key, J in ind.items():
                    J.join(xy[cols]); row[f"{key[0]}_{key[1]}"] = J.estimate(x_, m_)
                ce = C.estimate(raw, dly, list(range(NB)), q, xykm[:NB], xykm[q], t, t + 6, vg, gp)
                for k_ in ("IDW", "OK", "GP", "IDW_spatial", "OK_spatial", "GP_spatial"):
                    row[k_ + "_phys"] = ce[k_]
                tgt = raw[t:t + 6, q]
                row["valid_hours"] = int(np.isfinite(tgt).sum()); row["truth"] = float(np.nanmean(tgt)) if row["valid_hours"] == 6 else np.nan
                res.append(row)
            if t % 24 == 0: log("test day", t // 24, "rows", len(res))
            if A.smoke and len(res) >= 80: break
        p = select(msgs[j], NB); opb.ingest(t + 6, p); netb.ingest(t + 6, p)
df = pd.DataFrame(res)
for c in df.columns:
    if c in ("t0", "day", "start_hour", "q", "n_current", "valid_hours", "truth") or c.endswith("_phys"): continue
    df[c] = df[c] * sd + mu
df.columns = [c[:-5] if c.endswith("_phys") else c for c in df.columns]
df.to_csv(OUT / ("epa_pred_smoke.csv" if A.smoke else "epa_pred.csv"), index=False)
v = df[df.truth.notna()]
log("scored", len(v), "of", len(df))
for c in [c for c in df.columns if c not in ("t0", "day", "start_hour", "q", "n_current", "valid_hours", "truth")]:
    log(c, round(float(np.sqrt(np.mean((v[c] - v.truth) ** 2))), 4))
