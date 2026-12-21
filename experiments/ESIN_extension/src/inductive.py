"""Inductive kriging baselines for a station that joins without history.

IGNNK  - Wu Y. et al., AAAI 2021 [3]: three diffusion graph-convolution layers over a
         distance-kernel graph; unknown nodes enter with zeros, the network reconstructs
         the whole input window of every node; trained by masking random nodes.
INCREASE - Zheng C. et al., WWW 2023 [4]: for every target node the observed neighbours are
         aggregated with relation-aware weights, a GRU models the temporal dynamics and an MLP
         forms the estimate.  Only the spatial-proximity relation is available here (the data
         have no POI or trajectory relations), so the functional and transition relations of
         the original are omitted.

Both models see exactly the information that NIOVS sees at decision time T: hourly values of
the last L hours whose simulated arrival a = s + D is earlier than T; the new station
contributes only its own values measured after it joined.  Values are standardised with the
training mean/sd.  Neither model is retrained when a station joins: the graph is extended
with the distances of the new node.
"""
import math
import numpy as np
import torch
from torch import nn


# ------------------------------------------------------------------ inputs
def window_inputs(z, lagblk, cols, T, L=24, join=None):
    """z: (time, stations) standardised values; lagblk: (L, len(cols)) arrival delays (hours) of the
    hours T-L..T-1 for the columns `cols`. join: dict node index -> first hour the node may report.
    Returns x, m of shape (len(cols), L): value (0 where missing) and availability mask."""
    s = np.arange(T - L, T)
    v = z[np.ix_(s, cols)]
    m = np.isfinite(v) & (s[:, None] + lagblk < T)
    if join:
        for k, jh in join.items():
            m[:, k] &= s >= jh
    x = np.where(m, v, 0.0)
    return x.T.astype(np.float32), m.T.astype(np.float32)


def kernel_graph(xy):
    d = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1))
    off = d[np.triu_indices(len(d), 1)]
    sig = float(np.std(off)) if len(off) > 1 else 1.0
    A = np.exp(-(d / max(sig, 1e-6)) ** 2)
    np.fill_diagonal(A, 0.0)
    return A, sig


def transitions(A):
    """Forward and backward random-walk matrices of a (possibly symmetric) graph."""
    deg = A.sum(1, keepdims=True)
    P = A / np.maximum(deg, 1e-9)
    degT = A.T.sum(1, keepdims=True)
    Pb = A.T / np.maximum(degT, 1e-9)
    return torch.from_numpy(P.astype(np.float32)), torch.from_numpy(Pb.astype(np.float32))


# ------------------------------------------------------------------ IGNNK
class DGC(nn.Module):
    def __init__(self, fin, fout, K=2):
        super().__init__()
        self.K = K
        self.lin = nn.Linear(fin * (2 * K + 1), fout)

    def forward(self, x, P, Pb):          # x: (B, N, F)
        out = [x]
        for T_ in (P, Pb):
            h = x
            for _ in range(self.K):
                h = torch.einsum("nm,bmf->bnf", T_, h)
                out.append(h)
        return self.lin(torch.cat(out, -1))


class IGNNK(nn.Module):
    def __init__(self, L=24, hidden=64, K=2):
        super().__init__()
        self.g1 = DGC(2 * L, hidden, K)
        self.g2 = DGC(hidden, hidden, K)
        self.g3 = DGC(hidden, L, K)

    def forward(self, x, m, P, Pb):       # x, m: (B, N, L)
        h = torch.relu(self.g1(torch.cat([x, m], -1), P, Pb))
        h = torch.relu(self.g2(h, P, Pb)) + h
        return self.g3(h, P, Pb)          # reconstruction (B, N, L)


# ------------------------------------------------------------------ INCREASE (spatial relation)
class INCREASE(nn.Module):
    def __init__(self, L=24, hidden=64, knn=10):
        super().__init__()
        self.knn = knn
        self.scale = nn.Parameter(torch.tensor(1.0))       # learnable distance decay
        self.inp = nn.Linear(4, hidden)
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.out = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, L))

    def forward(self, x, m, D, target):   # x,m: (B,N,L); D: (N,N) distances/sigma; target: (B,) node index
        B, N, L = x.shape
        dt = D[target]                                       # (B, N)
        logit = -torch.nn.functional.softplus(self.scale) * dt ** 2
        eye = torch.nn.functional.one_hot(target, N).bool()
        if N - 1 > self.knn:
            kth = torch.topk(-dt.masked_fill(eye, float("inf")), self.knn, dim=1).values[:, -1:]
            logit = logit.masked_fill(-dt < kth, -1e9)
        logit = logit.masked_fill(eye, -1e9)
        w = logit.unsqueeze(-1) + torch.log(m.clamp_min(1e-9))   # only observed hours count
        a = torch.softmax(w, dim=1)                               # (B, N, L)
        agg = (a * x).sum(1)                                      # (B, L)
        cover = (torch.softmax(logit, 1).unsqueeze(-1) * m).sum(1)  # share of neighbour weight observed
        own_x = x[torch.arange(B), target]; own_m = m[torch.arange(B), target]
        h = torch.relu(self.inp(torch.stack([agg, cover, own_x, own_m], -1)))
        h, _ = self.gru(h)
        return self.out(h[:, -1])                                 # (B, L) series of the target node


# ------------------------------------------------------------------ training data
def sample_batch(z, cols, times, rng, L=24, p_delay=0.15, horizons=(6, 12, 18, 24)):
    """Random training cases on base stations only: a random node plays the joining station."""
    N = len(cols)
    X, M, Y, YM, TG = [], [], [], [], []
    for T in times:
        lagblk = rng.geometric(p_delay, size=(L, N)) - 1
        k = int(rng.integers(N))
        x, m = window_inputs(z, lagblk, cols, T, L, {k: T - int(rng.choice(horizons))})
        truth = z[T - L:T][:, cols].T
        X.append(x); M.append(m); Y.append(np.nan_to_num(truth).astype(np.float32))
        YM.append(np.isfinite(truth).astype(np.float32)); TG.append(k)
    f = lambda a: torch.from_numpy(np.stack(a))
    return f(X), f(M), f(Y), f(YM), torch.tensor(TG)


def target_loss(rec, Y, YM, TG, last=6):
    """MSE on the joining node: its hourly values and the mean of the last `last` hours."""
    b = torch.arange(len(TG))
    if rec.dim() == 3:
        rec = rec[b, TG]
    y = Y[b, TG]; ym = YM[b, TG]
    hourly = ((rec - y) ** 2 * ym).sum() / ym.sum().clamp_min(1)
    ok = ym[:, -last:].sum(1) == last
    mean_err = ((rec[:, -last:].mean(1) - y[:, -last:].mean(1)) ** 2)[ok].mean() if ok.any() else rec.sum() * 0
    return hourly + mean_err


def fit(kind, z, xy_base, cols, train_times, val_cases, seed=2026, L=24, epochs=40, per_epoch=1024, batch=64,
        lr=0.003, patience=8, log=None):
    """Training only on base stations. val_cases: list of (T, k, join_hour) scored on the 6-h mean
    of node k (standardised RMSE), with delays drawn once from a fixed seed."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    A, sig = kernel_graph(xy_base)
    P, Pb = transitions(A)
    Dn = torch.from_numpy((np.sqrt(((xy_base[:, None] - xy_base[None]) ** 2).sum(-1)) / sig).astype(np.float32))
    model = IGNNK(L) if kind == "IGNNK" else INCREASE(L)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    vrng = np.random.default_rng(seed + 1)
    vin = []
    for T, k, jh in val_cases:
        y = z[T - 6:T, cols[k]]
        if np.isfinite(y).all():
            x, m = window_inputs(z, vrng.geometric(0.15, size=(L, len(cols))) - 1, cols, T, L, {k: jh})
            vin.append((x, m, k, float(y.mean())))
    VX = torch.from_numpy(np.stack([v[0] for v in vin])); VM = torch.from_numpy(np.stack([v[1] for v in vin]))
    VK = torch.tensor([v[2] for v in vin]); VY = torch.tensor([v[3] for v in vin])
    best, keep, at, hist = np.inf, None, 0, []
    for ep in range(1, epochs + 1):
        model.train()
        for _ in range(per_epoch // batch):
            X, M, Y, YM, TG = sample_batch(z, cols, rng.choice(train_times, size=batch), rng, L)
            rec = model(X, M, P, Pb) if kind == "IGNNK" else model(X, M, Dn, TG)
            loss = target_loss(rec, Y, YM, TG)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        sched.step()
        model.eval()
        with torch.inference_mode():
            if kind == "IGNNK":
                rec = model(VX, VM, P, Pb)[torch.arange(len(VK)), VK]
            else:
                rec = model(VX, VM, Dn, VK)
            err = float(((rec[:, -6:].mean(1) - VY) ** 2).mean().sqrt())
        hist.append(dict(model=kind, seed=seed, epoch=ep, rmse_val_std=err))
        if log:
            log(kind, seed, ep, round(err, 5))
        if err < best:
            best, at = err, ep
            keep = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if ep - at >= patience:
            break
    model.load_state_dict(keep)
    return model.eval(), dict(best=best, epoch=at, sigma=sig, history=hist)


class Joined:
    """Deployment wrapper: extend the graph by one node and read the first estimate."""
    def __init__(self, kind, model, sigma, L=24):
        self.kind, self.model, self.sigma, self.L = kind, model, sigma, L

    def join(self, xy_all):                 # timed: graph of base + new node
        d = np.sqrt(((xy_all[:, None] - xy_all[None]) ** 2).sum(-1))
        if self.kind == "IGNNK":
            A = np.exp(-(d / self.sigma) ** 2); np.fill_diagonal(A, 0.0)
            self.P, self.Pb = transitions(A)
        else:
            self.Dn = torch.from_numpy((d / self.sigma).astype(np.float32))

    @torch.inference_mode()
    def estimate(self, x, m):               # x, m: (N, L), new node last; returns its 6-h mean
        X = torch.from_numpy(x)[None]; M = torch.from_numpy(m)[None]
        k = x.shape[0] - 1
        if self.kind == "IGNNK":
            rec = self.model(X, M, self.P, self.Pb)[0, k]
        else:
            rec = self.model(X, M, self.Dn, torch.tensor([k]))[0]
        return float(rec[-6:].mean())
