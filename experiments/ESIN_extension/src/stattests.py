"""Statistical comparison of forecast errors: Diebold-Mariano, Wilcoxon, Holm, block bootstrap, Friedman-Nemenyi."""
import numpy as np
import pandas as pd
from scipy import stats


def newey_west_var(d, lag=None):
    d = np.asarray(d, float); n = len(d); d = d - d.mean()
    if lag is None:
        lag = int(np.floor(4 * (n / 100) ** (2 / 9)))
    g0 = d @ d / n
    s = g0
    for k in range(1, lag + 1):
        w = 1 - k / (lag + 1)
        s += 2 * w * (d[k:] @ d[:-k]) / n
    return max(s, 1e-18), lag


def diebold_mariano(loss_a, loss_b, h=1):
    """DM test of equal expected loss, Newey-West long-run variance, Harvey-Leybourne-Newbold
    small-sample correction, Student t with n-1 df.  d = loss_a - loss_b; negative mean favours a."""
    d = np.asarray(loss_a, float) - np.asarray(loss_b, float)
    n = len(d)
    lrv, lag = newey_west_var(d)
    dm = d.mean() / np.sqrt(lrv / n)
    k = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat = dm * k
    p = 2 * stats.t.sf(abs(stat), n - 1)
    return dict(n=n, mean_diff=d.mean(), dm=stat, p=p, nw_lag=lag)


def holm(pvals):
    p = np.asarray(pvals, float); m = len(p); order = np.argsort(p)
    adj = np.empty(m); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def block_bootstrap_rmse_diff(err_a, err_b, block_id, block_len=7, reps=2000, seed=2026):
    """Circular block bootstrap over ordered blocks (e.g. days): RMSE_a - RMSE_b and 95 % CI."""
    blocks = np.asarray(block_id); ub = np.unique(blocks); nb = len(ub)
    idx = {b: np.where(blocks == b)[0] for b in ub}
    ea, eb = np.asarray(err_a, float) ** 2, np.asarray(err_b, float) ** 2
    rng = np.random.default_rng(seed); out = np.empty(reps)
    nstart = int(np.ceil(nb / block_len))
    for r in range(reps):
        st = rng.integers(nb, size=nstart)
        pick = np.concatenate([(s + np.arange(block_len)) % nb for s in st])[:nb]
        ii = np.concatenate([idx[ub[k]] for k in pick])
        out[r] = np.sqrt(ea[ii].mean()) - np.sqrt(eb[ii].mean())
    est = np.sqrt(ea.mean()) - np.sqrt(eb.mean())
    lo, hi = np.percentile(out, [2.5, 97.5])
    return dict(diff=est, lo=lo, hi=hi)


def friedman_nemenyi(table, alpha=0.05):
    """table: blocks x methods of a loss (lower is better).  Returns mean ranks, Friedman chi2/p,
    Iman-Davenport F/p and the Nemenyi critical difference of mean ranks."""
    X = np.asarray(table, float); N, k = X.shape
    R = np.apply_along_axis(stats.rankdata, 1, X)
    mr = R.mean(0)
    chi2 = 12 * N / (k * (k + 1)) * (np.sum(mr ** 2) - k * (k + 1) ** 2 / 4)
    p = stats.chi2.sf(chi2, k - 1)
    F = (N - 1) * chi2 / (N * (k - 1) - chi2)
    pF = stats.f.sf(F, k - 1, (k - 1) * (N - 1))
    q = stats.studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2)
    cd = q * np.sqrt(k * (k + 1) / (6 * N))
    return dict(mean_rank=mr, chi2=chi2, p=p, F=F, pF=pF, cd=cd, N=N, k=k)


def compare(df, ref, others, truth="truth", block="day", block_len=7, time_col=None):
    """Pairwise tests of `ref` against each method in `others` on the same rows."""
    rows = []
    d = df[df[truth].notna()].copy()
    if time_col is not None:
        d = d.sort_values(time_col)
    for o in others:
        ea = d[ref] - d[truth]; eb = d[o] - d[truth]
        daily = pd.DataFrame({block: d[block], "a": ea ** 2, "b": eb ** 2}).groupby(block).mean()
        dm = diebold_mariano(daily.a.to_numpy(), daily.b.to_numpy())
        w = stats.wilcoxon((ea ** 2 - eb ** 2).to_numpy())
        bb = block_bootstrap_rmse_diff(ea, eb, d[block].to_numpy(), block_len)
        rows.append(dict(reference=ref, method=o, n=len(d), rmse_ref=float(np.sqrt((ea ** 2).mean())),
                         rmse_method=float(np.sqrt((eb ** 2).mean())), rmse_diff=bb["diff"], ci_lo=bb["lo"], ci_hi=bb["hi"],
                         dm_blocks=dm["n"], dm_stat=dm["dm"], dm_p=dm["p"], wilcoxon_p=w.pvalue))
    out = pd.DataFrame(rows)
    out["dm_p_holm"] = holm(out.dm_p); out["wilcoxon_p_holm"] = holm(out.wilcoxon_p)
    return out
