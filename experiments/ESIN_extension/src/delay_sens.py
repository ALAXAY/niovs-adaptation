"""Delay-model sensitivity and ablation (manuscript Secs. 19-20, Fig. 8, Table 12) on the AURN protocol of experiment 11 (first estimate, connection at 00/06/12/18 UTC,
Sep-Dec 2024), without retraining any model.

Sensitivity: the arrival delays are replaced by another model (`--scenario`); every method keeps the
weights fitted under geometric(0.15) delays.
Ablation (`--scenario geo15 --ablation`): NIOVS with rho0 = 0 / median / 1 and with the new station's
K row without the correlation factor; base-station estimates after the connection are scored too.

Imports the author's modules read-only; writes only to --out.
"""
import sys, argparse, json, copy, time
ap = argparse.ArgumentParser()
ap.add_argument("--e11", required=True); ap.add_argument("--ext", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--scenario", required=True); ap.add_argument("--ablation", action="store_true")
ap.add_argument("--models", required=True, help="folder with uk_IGNNK_<seed>.pt / uk_INCREASE_<seed>.pt")
A = ap.parse_args()
sys.path.insert(0, A.e11); sys.path.insert(0, A.ext)
from bench import *                        # noqa: author's protocol and helpers (threads = 1)
import classical as C
import inductive as I
OUT = Path(A.out); OUT.mkdir(parents=True, exist_ok=True)


def lags(n, m, scenario, seed=112026):
    """Arrival delay in hours for every (hour, station); the station's stream is seeded by its column."""
    out = np.zeros((n, m), int)
    s = np.arange(n)
    for i in range(m):
        r = np.random.default_rng(np.random.SeedSequence([seed, i, 7]))
        if scenario.startswith("geo"):
            p = int(scenario[3:]) / 100
            out[:, i] = (np.random.default_rng(np.random.SeedSequence([seed, i])).geometric(p, n) - 1) if scenario == "geo15" \
                else r.geometric(p, n) - 1
        elif scenario == "lognorm":           # median 3 h, heavy tail
            out[:, i] = np.floor(r.lognormal(np.log(3.0), 1.0, n)).astype(int)
        elif scenario in ("batch6", "batch24"):   # values sent once per block, station-specific phase
            blk = 6 if scenario == "batch6" else 24
            ph = int(r.integers(blk))
            out[:, i] = (blk - 1) - ((s - ph) % blk)
        elif scenario == "markov":             # on/off link: outage 6 h mean, uptime 48 h mean
            up = np.empty(n, bool); st = True
            for h in range(n):
                st = (r.random() >= 1 / 48) if st else (r.random() < 1 / 6)
                up[h] = st
            nxt = np.full(n, n + 48); last = n + 48
            for h in range(n - 1, -1, -1):
                if up[h]: last = h
                nxt[h] = last
            out[:, i] = (nxt - s) + r.geometric(0.15, n) - 1
        else:
            raise ValueError(scenario)
    return out


@torch.inference_mode()
def run():
    conf = json.loads((MOD / 'fit.json').read_text())
    raw, loc = uk(); b = len(KNOWN)
    xy = coords(loc, loc[:b]); mu = conf['mu']; sd = conf['sd']
    lag = lags(*raw.shape, A.scenario)
    if A.scenario == "geo15":
        assert np.array_equal(lag, delays(*raw.shape, 112026))
    z = (raw - mu) / sd
    messages = series(z, lag)
    refs = base_models(2026); K = refs['NIOVS'].K
    use = ['NIOVS', 'GRIN', 'MSAGNN', 'GraFITi']
    refs = {k: v for k, v in refs.items() if k in use}
    variants = {}
    if A.ablation:
        variants = {"rho0": conf['rho'], "rho_0": 0.0, "rho_1": 1.0}
    models = {}
    for q in range(b, len(xy)):
        models[q] = {}
        for name, m in refs.items():
            mm = copy.deepcopy(m)
            append(mm, name, Strict24(b) if name == 'NIOVS' else Window(b), xy[:b], xy[q], K, conf['scale'], conf['rho'])
            models[q][name] = mm
        for tag, r0 in variants.items():
            mm = copy.deepcopy(refs['NIOVS']); append(mm, 'NIOVS', Strict24(b), xy[:b], xy[q], K, conf['scale'], r0)
            models[q]['NIOVS_' + tag] = mm
        if A.ablation:                      # K row without the correlation factor
            mm = copy.deepcopy(refs['NIOVS'])
            row = np.exp(-np.sum((xy[:b] - xy[q]) ** 2, axis=1) / (2 * conf['scale'][0] ** 2))
            graph(mm, 'NIOVS', addK(K, row)); mm.M = b + 1
            models[q]['NIOVS_nocorr'] = mm
    ind = {}
    for kind in ("IGNNK", "INCREASE"):
        for s in (2026, 2027, 2028):
            mdl = I.IGNNK() if kind == "IGNNK" else I.INCREASE()
            mdl.load_state_dict(torch.load(Path(A.models) / f"uk_{kind}_{s}.pt", weights_only=True)); mdl.eval()
            _, sig = I.kernel_graph(xy[:b])
            ind[(kind, s)] = I.Joined(kind, mdl, sig)
    xykm = C.to_km(loc, loc[:b])
    win = C.training_windows(raw, list(range(b)), LIM)
    vg = C.fit_spherical(xykm[:b], win); gp = C.fit_gp(xykm[:b], win)
    frozen = NIOVS.from_npz(ROOT / 'original/hil_A_1x.npz')
    op = Strict24(b); net = Window(b)
    rows, base_rows = [], []
    t_start = time.time()
    for j in range((TEST - 24) // 6, len(messages)):
        t = 6 * j
        if t >= TEST:
            day = (t - TEST) // 24
            for q in models:
                e = select(messages[j], b, q, t); msg = as_messages(e)
                c0 = clock()
                a = memory_plus(op); receive(a, t + 6, msg)
                arr = a.arrays(); r, rawp = read(models[q]['NIOVS'], 'NIOVS', a)
                c1 = clock()
                n = memory_plus(net); receive(n, t + 6, msg)
                row = dict(day=day, site=UNKNOWN[q - b], start_hour=t % 24, t0=t, NIOVS=float(r[-1, 0]),
                           NIOVS_raw=float(rawp[-1, 0]), niovs_ns=c1 - c0)
                s_ = arr['s_star_p0'][0]; row['n_current'] = int(round(float(arr['k_avail_bin'][0, -1]) * 6))
                for name in ('GRIN', 'MSAGNN', 'GraFITi'):
                    row[name] = float(read(models[q][name], name, n)[0][-1, 0])
                for key in [k for k in models[q] if k.startswith('NIOVS_')]:
                    rr, _ = read(models[q][key], 'NIOVS', a)
                    row[key] = float(rr[-1, 0])
                    if A.ablation:
                        for i in range(b):
                            base_rows.append(dict(t0=t, site=UNKNOWN[q - b], base=KNOWN[i], variant=key, est=float(rr[i, 0])))
                if A.ablation:
                    ab = copy.deepcopy(op); receive(ab, t + 6, as_messages(select(messages[j], b))); rr, _ = read(refs['NIOVS'], 'NIOVS', ab)
                    for i in range(b):
                        base_rows.append(dict(t0=t, site=UNKNOWN[q - b], base=KNOWN[i], variant='without_new', est=float(rr[i, 0])))
                cols = list(range(b)) + [q]
                x_, m_ = I.window_inputs(z, lag[t + 6 - 24:t + 6][:, cols], cols, t + 6, 24, {b: t})
                for key, J in ind.items():
                    J.join(xy[cols]); row[f"{key[0]}_{key[1]}"] = J.estimate(x_, m_)
                ce = C.estimate(raw, lag, list(range(b)), q, xykm[:b], xykm[q], t, t + 6, vg, gp)
                for k_ in ("IDW", "OK", "GP"):
                    row[k_ + "_phys"] = ce[k_]
                tgt = raw[t:t + 6, q]
                row['valid_hours'] = int(np.isfinite(tgt).sum()); row['truth'] = float(tgt.mean()) if row['valid_hours'] == 6 else np.nan
                rows.append(row)
            if t % (24 * 20) == 0: print(A.scenario, day, len(rows), round(time.time() - t_start), flush=True)
        p = select(messages[j], b)
        for w in (op, net): w.ingest(t + 6, p)
    d = pd.DataFrame(rows)
    skip = {'day', 'site', 'start_hour', 't0', 'niovs_ns', 'n_current', 'valid_hours', 'truth'}
    for c in d.columns:
        if c in skip or c.endswith('_phys'): continue
        d[c] = d[c] * sd + mu
    d.columns = [c[:-5] if c.endswith('_phys') else c for c in d.columns]
    d['scenario'] = A.scenario
    d.to_csv(OUT / f"delay_{A.scenario}{'_ablation' if A.ablation else ''}.csv", index=False)
    if base_rows:
        bd = pd.DataFrame(base_rows); bd['est'] = bd['est'] * sd + mu
        tr = []
        for r in bd[['t0', 'base']].drop_duplicates().itertuples():
            tg = raw[r.t0:r.t0 + 6, KNOWN.index(r.base)]
            tr.append(dict(t0=r.t0, base=r.base, truth=float(tg.mean()) if np.isfinite(tg).all() else np.nan))
        bd = bd.merge(pd.DataFrame(tr), on=['t0', 'base'])
        bd.to_csv(OUT / "ablation_base_estimates.csv", index=False)
    v = d[d.truth.notna()]
    print(A.scenario, 'scored', len(v), {c: round(float(np.sqrt(np.mean((v[c] - v.truth) ** 2))), 4) for c in d.columns
                                          if c not in skip | {'scenario'}}, flush=True)


if __name__ == '__main__':
    run()
