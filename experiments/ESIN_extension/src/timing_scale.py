"""Latency of the first estimate after a station joins, under the author's timing harness
(bench.affinity: one pinned CPU, one thread).  NIOVS by bench.pair exactly as in experiment 11;
NIOVS with the memory rebuilt from the last 24 h of packets instead of streaming (ablation);
IGNNK and INCREASE (join = graph extension, ingest = input window, eval = forward pass).
EPA: 25, 50, 100, 200 sites as bench.american (56 windows, 1-14 Feb 2025); AURN: 732 joins.
"""
import sys, argparse, json, copy
ap = argparse.ArgumentParser()
ap.add_argument("--e11", required=True); ap.add_argument("--ext", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--uk_models", required=True); ap.add_argument("--epa_models", required=True)
A = ap.parse_args()
sys.path.insert(0, A.e11); sys.path.insert(0, A.ext)
from bench import *          # noqa
from grouped import Grouped24
import inductive as I
OUT = Path(A.out); OUT.mkdir(parents=True, exist_ok=True)
env = info()


def load_ind(folder, prefix, kind, seed=2026):
    mdl = I.IGNNK() if kind == "IGNNK" else I.INCREASE()
    mdl.load_state_dict(torch.load(Path(folder) / f"{prefix}_{kind}_{seed}.pt", weights_only=True)); return mdl.eval()


def ind_pair(Jk, netbuf, xy_all, ev, T):
    """Join + receive into the 24-h packet window + forward pass, as bench.pair times the networks."""
    c0 = clock(); b = memory_plus(netbuf); Jk.join(xy_all); c1 = clock()
    receive(b, T, ev); c2 = clock()
    x, m, _ = b.grid(); x_ = np.ascontiguousarray(x[0, :, :, 0].T); m_ = np.ascontiguousarray(m[0, :, :, 0].T)
    y = Jk.estimate(x_, m_); c3 = clock()
    return y, dict(add_ns=c1 - c0, ingest_ns=c2 - c1, eval_ns=c3 - c2, total_ns=c3 - c0)


def rebuilt(msgs, j, n, t):
    """Memory of n base stations rebuilt from the packets that arrived in the last 24 h."""
    b = Strict24(n)
    for jj in range(max(0, j - 4), j):
        b.ingest(6 * (jj + 1), select(msgs[jj], n))
    return b


@torch.inference_mode()
def epa():
    dat = pd.read_csv(D / 'us_pm25.csv', index_col=0, parse_dates=True)
    loc = pd.read_csv(D / 'us_stations.csv', dtype={'station': str})[['Latitude', 'Longitude']].to_numpy()
    cfg = json.loads((MOD / 'fit.json').read_text())
    raw = dat.to_numpy(); dly = delays(*raw.shape, 113025); out = []
    inds = {k: load_ind(A.epa_models, "epa", k) for k in ("IGNNK", "INCREASE")}
    for num in [25, 50, 100, 200]:
        n = num - 1; season = raw[:744, :n]; z = (raw[:, :num] - np.nanmean(season)) / np.nanstd(season)
        xy = coords(loc[:num], loc[:n]); hp, rho = basegraph(season, xy[:n])
        op = NIOVS(**hp); K = op.K
        uk = np.load(MOD / 'uk_NIOVS.npz'); op.W, op.b = uk['W'], uk['b']
        _, sig = I.kernel_graph(xy[:n])
        J = {k: I.Joined(k, m, sig) for k, m in inds.items()}
        msg = series(z, dly[:, :num]); base = Strict24(n); gbase = Grouped24(n); nbase = Window(n); start = 744 - 72
        for j in range(start // 6 - 4, len(msg)):
            t0 = 6 * j
            if t0 >= 744:
                ev = as_messages(select(msg[j], n, n, t0))
                p = pair(base, 'NIOVS', op, j, xy[:n], xy[n], K, cfg['scale'], rho, ev, t0 + 6, False)
                r = p[-1]; out.append(dict(region='EPA', sites=num, method='NIOVS', add_ns=r['add_ns'], ingest_ns=r['ingest_ns'],
                                            eval_ns=r['eval_ns'], total_ns=r['total_ns']))
                # rebuilt memory (no streaming): rebuild base memory, then the same join, receive and read
                m = copy.deepcopy(op)
                c0 = clock(); b0 = rebuilt(msg, j, n, t0); c1 = clock()
                b, _, _ = append(m, 'NIOVS', b0, xy[:n], xy[n], K, cfg['scale'], rho); c2 = clock()
                receive(b, t0 + 6, ev); c3 = clock(); y, _ = read(m, 'NIOVS', b); c4 = clock()
                same = all(np.allclose(u, v) for u, v in zip(b0.arrays().values(), base.arrays().values()))
                out.append(dict(region='EPA', sites=num, method='NIOVS_rebuilt', add_ns=c2 - c1 + (c1 - c0), ingest_ns=c3 - c2,
                                eval_ns=c4 - c3, total_ns=c4 - c0, rebuild_ns=c1 - c0, same_state=bool(same),
                                max_abs_diff=float(np.max(np.abs(y - p[2])))))
                pg = pair(gbase, 'NIOVS', op, j, xy[:n], xy[n], K, cfg['scale'], rho, ev, t0 + 6, False)
                out.append(dict(region='EPA', sites=num, method='NIOVS_grouped', **{k_: pg[-1][k_] for k_ in ('add_ns', 'ingest_ns', 'eval_ns', 'total_ns')},
                                max_abs_diff=float(np.max(np.abs(pg[2] - p[2])))))
                cols = list(range(num))
                for k, Jk in J.items():
                    y, tm = ind_pair(Jk, nbase, xy, ev, t0 + 6)
                    x_, m_ = I.window_inputs(z, dly[t0 + 6 - 24:t0 + 6, :num], cols, t0 + 6, 24, {n: t0})
                    out.append(dict(region='EPA', sites=num, method=k, **tm, max_abs_diff=abs(y - Jk.estimate(x_, m_))))
            e_ = select(msg[j], n)
            for bb in (base, gbase, nbase): bb.ingest(t0 + 6, e_)
        print('EPA', num, len(out), flush=True)
    return out


@torch.inference_mode()
def british():
    conf = json.loads((MOD / 'fit.json').read_text()); raw, loc = uk(); B = len(KNOWN)
    xy = coords(loc, loc[:B]); z = (raw - conf['mu']) / conf['sd']; lag = delays(*raw.shape, 112026)
    _, sig = I.kernel_graph(xy[:B])
    J = {k: I.Joined(k, load_ind(A.uk_models, "uk", k), sig) for k in ("IGNNK", "INCREASE")}
    out = []
    msgs = series(z, lag); mods = base_models(2026); op = mods['NIOVS']; K = op.K
    base = Strict24(B); nbase = Window(B); cursor = (TEST - 24) // 6
    for d, t0 in enumerate(range(TEST, len(raw), 24)):
        while cursor < t0 // 6:
            e_ = select(msgs[cursor], B)
            for bb in (base, nbase): bb.ingest(6 * (cursor + 1), e_)
            cursor += 1
        for q in range(B, len(xy)):
            ev = as_messages(select(msgs[cursor], B, q, t0))
            p = pair(base, 'NIOVS', op, d, xy[:B], xy[q], K, conf['scale'], conf['rho'], ev, t0 + 6, False)
            out.append(dict(region='UK', sites=6, method='NIOVS', **{k_: p[-1][k_] for k_ in ('add_ns', 'ingest_ns', 'eval_ns', 'total_ns')}))
            cols = list(range(B)) + [q]
            for k, Jk in J.items():
                y, tm = ind_pair(Jk, nbase, xy[cols], ev, t0 + 6)
                out.append(dict(region='UK', sites=6, method=k, **tm))
    return out


if __name__ == '__main__':
    rows = british() + epa()
    d = pd.DataFrame(rows); d.to_csv(OUT / 'timing_scale.csv', index=False)
    (OUT / 'timing_environment.json').write_text(json.dumps(env, indent=2))
    print(d.groupby(['region', 'sites', 'method']).total_ns.median().div(1e6).round(3).to_string(), flush=True)
