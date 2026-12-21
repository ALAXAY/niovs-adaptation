"""Classical spatial baselines for the first estimate of a newly connected station.

All methods see exactly what NIOVS sees at the decision time T: hourly values whose
simulated arrival a = s + D is earlier than T.  For every base station the value is the
mean of its values measured in [T-6, T) that have arrived; if none arrived, the latest
arrived value from the last 24 h (the same horizon as the NIOVS memory) is used.
If the new station has already delivered some of its own values for [max(t0, T-6), T),
their mean is used ("partial" rule of experiment 11); otherwise the estimate is a spatial
interpolation of the base-station values.  Units: ug/m3.
"""
import numpy as np
from scipy.optimize import minimize, least_squares

R_EARTH = 6371.0


def to_km(latlon, ref):
    lat0 = np.deg2rad(np.asarray(ref)[:, 0].mean())
    lat = np.deg2rad(np.asarray(latlon)[:, 0]); lon = np.deg2rad(np.asarray(latlon)[:, 1])
    return np.c_[lon * R_EARTH * np.cos(lat0), lat * R_EARTH]


def base_values(raw, lag, cols, T, horizon=24, width=6):
    """Value of every base station available at time T (nan if nothing arrived in `horizon` h)."""
    s = np.arange(max(0, T - horizon), T)
    v = raw[np.ix_(s, cols)]
    a = s[:, None] + lag[np.ix_(s, cols)]
    ok = np.isfinite(v) & (a < T)
    cur = ok & (s[:, None] >= T - width)
    n_cur = cur.sum(0)
    mean_cur = np.where(n_cur > 0, np.where(cur, v, 0).sum(0) / np.maximum(n_cur, 1), np.nan)
    # latest arrived value in the horizon (by measurement time)
    idx = np.where(ok, np.arange(len(s))[:, None], -1).max(0)
    latest = np.where(idx >= 0, v[np.maximum(idx, 0), np.arange(v.shape[1])], np.nan)
    return np.where(n_cur > 0, mean_cur, latest)


def own_partial(raw, lag, col, t0, T, width=6):
    s = np.arange(max(t0, T - width), T)
    if len(s) == 0:
        return np.nan, 0
    v = raw[s, col]; a = s + lag[s, col]
    ok = np.isfinite(v) & (a < T)
    return (v[ok].mean() if ok.any() else np.nan), int(ok.sum())


# ---------------------------------------------------------------- spatial predictors
def idw(xy_base, z, xy_new, power=2.0):
    ok = np.isfinite(z)
    d = np.sqrt(((xy_base[ok] - xy_new) ** 2).sum(1))
    if (d < 1e-9).any():
        return float(z[ok][d < 1e-9].mean())
    w = 1.0 / d ** power
    return float(w @ z[ok] / w.sum())


def spherical(h, nugget, psill, rng):
    h = np.asarray(h, float)
    g = np.where(h < rng, nugget + psill * (1.5 * h / rng - 0.5 * (h / rng) ** 3), nugget + psill)
    return np.where(h == 0, 0.0, g)


def fit_spherical(xy, windows):
    """Pooled empirical semivariogram of window means (one point per station pair), WLS fit."""
    n = xy.shape[0]
    iu = np.triu_indices(n, 1)
    h = np.sqrt(((xy[iu[0]] - xy[iu[1]]) ** 2).sum(1))
    W = np.asarray(windows)
    diff = (W[:, iu[0]] - W[:, iu[1]]) ** 2 / 2
    cnt = np.isfinite(diff).sum(0)
    gam = np.nanmean(np.where(np.isfinite(diff), diff, np.nan), 0)
    keep = cnt > 10
    h, gam, cnt = h[keep], gam[keep], cnt[keep]
    if len(h) > 60:  # bin by distance for large networks
        edges = np.quantile(h, np.linspace(0, 1, 31))
        b = np.clip(np.searchsorted(edges, h, side="right") - 1, 0, 29)
        hb = np.array([h[b == k].mean() for k in range(30) if (b == k).any()])
        gb = np.array([np.average(gam[b == k], weights=cnt[b == k]) for k in range(30) if (b == k).any()])
        nb = np.array([cnt[b == k].sum() for k in range(30) if (b == k).any()])
        h, gam, cnt = hb, gb, nb
    tot = np.nanvar(W)

    def res(p):
        nug, ps, r = np.exp(p)
        model = spherical(h, nug, ps, r)
        return np.sqrt(cnt) * (gam - model) / np.maximum(model, 1e-6)
    p0 = np.log([0.1 * tot + 1e-3, 0.9 * tot + 1e-3, np.median(h) + 1e-3])
    sol = least_squares(res, p0, bounds=(np.log([1e-6, 1e-6, 1e-3]), np.log([10 * tot + 1, 10 * tot + 1, 50 * h.max() + 1])))
    return dict(zip(["nugget", "psill", "rng"], np.exp(sol.x)))


def ordinary_kriging(xy_base, z, xy_new, vg):
    ok = np.isfinite(z)
    P = xy_base[ok]; v = z[ok]; n = len(v)
    if n == 1:
        return float(v[0])
    D = np.sqrt(((P[:, None] - P[None]) ** 2).sum(-1))
    G = spherical(D, **vg)
    A = np.ones((n + 1, n + 1)); A[:n, :n] = G; A[n, n] = 0.0
    g0 = spherical(np.sqrt(((P - xy_new) ** 2).sum(1)), **vg)
    lam = np.linalg.lstsq(A, np.r_[g0, 1.0], rcond=None)[0][:n]
    return float(lam @ v)


def _gp_cov(D, sig2, ell, tau2):
    return sig2 * np.exp(-0.5 * (D / ell) ** 2) + tau2 * (D == 0)


def fit_gp(xy, windows, max_windows=400, seed=0):
    """Squared-exponential GP with nugget and an unknown constant mean per window
    (restricted likelihood pooled over training windows)."""
    W = np.asarray(windows)
    W = W[np.isfinite(W).sum(1) >= 3]
    if len(W) > max_windows:
        W = W[np.random.default_rng(seed).choice(len(W), max_windows, replace=False)]
    D = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1))
    tot = np.nanvar(W)

    def nll(p):
        sig2, ell, tau2 = np.exp(p)
        C = _gp_cov(D, sig2, ell, tau2)
        out = 0.0
        for w in W:
            ok = np.isfinite(w)
            Ck = C[np.ix_(ok, ok)]; y = w[ok]; n = len(y)
            try:
                L = np.linalg.cholesky(Ck + 1e-9 * np.eye(n))
            except np.linalg.LinAlgError:
                return 1e12
            one = np.ones(n)
            a1 = np.linalg.solve(L, one); ay = np.linalg.solve(L, y)
            s11 = a1 @ a1; m = (a1 @ ay) / s11
            r = ay - m * a1
            out += 0.5 * (r @ r) + np.log(np.diag(L)).sum() + 0.5 * np.log(s11)
        return out
    med = np.median(D[np.triu_indices(len(D), 1)])
    best = None
    for ell0 in (0.3 * med, med, 3 * med):
        sol = minimize(nll, np.log([0.7 * tot + 1e-3, ell0, 0.3 * tot + 1e-3]), method="Nelder-Mead",
                       options=dict(maxiter=600, xatol=1e-4, fatol=1e-4))
        if best is None or sol.fun < best.fun:
            best = sol
    return dict(zip(["sig2", "ell", "tau2"], np.exp(best.x)))


def gp_predict(xy_base, z, xy_new, hp):
    ok = np.isfinite(z)
    P = xy_base[ok]; y = z[ok]; n = len(y)
    if n == 1:
        return float(y[0])
    D = np.sqrt(((P[:, None] - P[None]) ** 2).sum(-1))
    C = _gp_cov(D, **hp) + 1e-9 * np.eye(n)
    c0 = hp["sig2"] * np.exp(-0.5 * (np.sqrt(((P - xy_new) ** 2).sum(1)) / hp["ell"]) ** 2)
    Ci = np.linalg.inv(C); one = np.ones(n)
    m = (one @ Ci @ y) / (one @ Ci @ one)
    return float(m + c0 @ Ci @ (y - m))


def training_windows(raw, cols, end, start=0, width=6):
    """6-h means of fully observed hours of base stations (no delays), for fitting."""
    out = []
    for t in range(start + width, end + 1, width):
        blk = raw[t - width:t][:, cols]
        n = np.isfinite(blk).sum(0)
        out.append(np.where(n == width, np.nanmean(np.where(np.isfinite(blk), blk, np.nan), 0), np.nan))
    return np.array(out)


def estimate(raw, lag, base_cols, new_col, xy_base, xy_new, t0, T, vg, gp_hp):
    zb = base_values(raw, lag, base_cols, T)
    own, n_own = own_partial(raw, lag, new_col, t0, T)
    spatial = dict(IDW=idw(xy_base, zb, xy_new), OK=ordinary_kriging(xy_base, zb, xy_new, vg),
                   GP=gp_predict(xy_base, zb, xy_new, gp_hp))
    res = {k: (own if n_own > 0 else v) for k, v in spatial.items()}
    res.update({k + "_spatial": v for k, v in spatial.items()})
    res["n_own"] = n_own
    return res
