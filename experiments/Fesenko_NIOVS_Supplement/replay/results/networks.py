"""Network definitions from exp3b_run_modern_baselines.py. Source SHA256 1bbce158ab2626fa6cd6106589838bdc7a8ffe90826556994cadf0665945bc49."""
from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

def normalize_adj(A: np.ndarray) -> torch.Tensor:
    A_t = torch.from_numpy(A.astype(np.float32))
    deg = A_t.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    return A_t / deg


# ==============================================================================
# 1. Causal-GRIN (Cini et al., ICLR 2022 — strictly causal forward pass)
# ==============================================================================
class SpatialMPNN(nn.Module):
    def __init__(self, d_in: int, d_out: int):
        super().__init__()
        self.lin_self = nn.Linear(d_in, d_out)
        self.lin_nb = nn.Linear(d_in, d_out)

    def forward(self, x: torch.Tensor, A_off: torch.Tensor) -> torch.Tensor:
        # x: (B, M, d_in), A_off: (M, M) with zero diagonal row-normalized
        nb = torch.einsum("mn,bnd->bmd", A_off, x)
        return self.lin_self(x) + self.lin_nb(nb)


class CausalGRIN(nn.Module):
    def __init__(self, M: int, D: int, T_out: int, A_adj: np.ndarray, hidden: int = 48):
        super().__init__()
        A_off = A_adj.copy()
        np.fill_diagonal(A_off, 0.0)
        rs = A_off.sum(axis=-1, keepdims=True)
        A_off = np.where(rs > 1e-6, A_off / np.maximum(rs, 1e-6), 0.0).astype(np.float32)
        self.register_buffer("A_off", torch.from_numpy(A_off))
        self.M = M
        self.hidden = hidden
        self.in_proj = nn.Linear(2 * D + 1, hidden)
        self.mp_first = SpatialMPNN(hidden, hidden)
        self.gru_cell = nn.GRUCell(hidden, hidden)
        self.mp_out = SpatialMPNN(hidden, hidden)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, T_out))

    def forward(self, x: torch.Tensor, mask: torch.Tensor, lag: torch.Tensor) -> torch.Tensor:
        # x, mask: (B, L, M, D), lag: (B, L, M)
        B, L, M, D = x.shape
        h = torch.zeros(B * M, self.hidden, device=x.device)
        for t in range(L):
            inp = torch.cat([x[:, t], mask[:, t], lag[:, t].unsqueeze(-1)], dim=-1)  # (B, M, 2D+1)
            e = F.gelu(self.in_proj(inp))
            # Spatial message passing fills unobserved sensors from fresher neighbors
            e_sp = F.gelu(self.mp_first(e, self.A_off))
            h = self.gru_cell(e_sp.reshape(B * M, self.hidden), h)
            h_sp = h.view(B, M, self.hidden)
            h = (h_sp + 0.25 * F.gelu(self.mp_out(h_sp, self.A_off))).reshape(B * M, self.hidden)
        h_final = h.view(B, M, self.hidden)
        return self.head(h_final)  # (B, M, T_out)


# ==============================================================================
# 2. Causal-CSDI (Tashiro et al., NeurIPS 2021 — causal conditional diffusion)
# ==============================================================================
class CausalCSDI(nn.Module):
    def __init__(self, M: int, D: int, T_out: int, A_adj: np.ndarray, d_model: int = 48, n_steps: int = 20):
        super().__init__()
        self.M = M
        self.T_out = T_out
        self.n_steps = n_steps
        self.register_buffer("A_norm", normalize_adj(A_adj))

        # Cosine-like linear beta schedule
        betas = torch.linspace(1e-3, 0.15, n_steps)
        alphas = 1.0 - betas
        alpha_bar = torch.cumprod(alphas, dim=0)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_bar", alpha_bar)

        # Causal spatio-temporal context encoder
        self.ctx_in = nn.Linear(2 * D + 2, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, 24, 1, d_model) * 0.02)
        self.temp_attn = nn.MultiheadAttention(d_model, num_heads=4, batch_first=True)
        self.spat_attn = nn.MultiheadAttention(d_model, num_heads=4, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        # Conditional score / epsilon predictor network
        self.step_emb = nn.Embedding(n_steps, d_model)
        self.y_proj = nn.Linear(T_out, d_model)
        self.denoise_spat = nn.MultiheadAttention(d_model, num_heads=4, batch_first=True)
        self.denoise_mlp = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * 2),
            nn.SiLU(),
            nn.Linear(d_model * 2, T_out),
        )

    def encode_context(self, x: torch.Tensor, mask: torch.Tensor, lag: torch.Tensor) -> torch.Tensor:
        B, L, M, D = x.shape
        t_rel = torch.linspace(0.0, 1.0, L, device=x.device).view(1, L, 1, 1).expand(B, L, M, 1)
        h = F.silu(self.ctx_in(torch.cat([x, mask, lag.unsqueeze(-1), t_rel], dim=-1))) + self.pos_emb[:, :L]
        # Temporal attention per sensor (causal summary to last 6h)
        ht = h.permute(0, 2, 1, 3).reshape(B * M, L, -1)
        q = ht[:, -6:, :]
        at, _ = self.temp_attn(q, ht, ht)
        c = self.norm1(q + at).mean(dim=1).view(B, M, -1)
        # Spatial attention across sensors
        as_, _ = self.spat_attn(c, c, c)
        c = self.norm2(c + as_)
        return c  # (B, M, d_model)

    def predict_eps(self, y_noisy: torch.Tensor, step: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        # y_noisy: (B, M, T_out), step: (B,), ctx: (B, M, d_model)
        se = self.step_emb(step).unsqueeze(1)  # (B, 1, d_model)
        h = ctx + self.y_proj(y_noisy) + se
        ha, _ = self.denoise_spat(h, h, h)
        return self.denoise_mlp(h + ha)

    def training_loss(self, x: torch.Tensor, mask: torch.Tensor, lag: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        B = y_true.shape[0]
        ctx = self.encode_context(x, mask, lag)
        k = torch.randint(0, self.n_steps, (B,), device=y_true.device)
        ab = self.alpha_bar[k].view(B, 1, 1)
        eps = torch.randn_like(y_true)
        y_k = torch.sqrt(ab) * y_true + torch.sqrt(1.0 - ab) * eps
        eps_hat = self.predict_eps(y_k, k, ctx)
        return F.mse_loss(eps_hat, eps)

    @torch.no_grad()
    def forward(self, x: torch.Tensor, mask: torch.Tensor, lag: torch.Tensor, n_samples: int = 5) -> torch.Tensor:
        B, _, M, _ = x.shape
        ctx = self.encode_context(x, mask, lag)
        # Deterministic DDIM (eta=0) + small ensemble average over fixed generator seeds
        gen = torch.Generator(device=x.device)
        gen.manual_seed(2026)
        preds = []
        # 10 evenly spaced DDIM steps from n_steps-1 down to 0
        seq = list(range(0, self.n_steps, 2))
        seq_rev = list(reversed(seq))
        for _ in range(n_samples):
            y = torch.randn((B, M, self.T_out), generator=gen, device=x.device)
            for idx_i, k in enumerate(seq_rev):
                k_t = torch.full((B,), k, dtype=torch.long, device=x.device)
                eps_hat = self.predict_eps(y, k_t, ctx)
                ab_k = self.alpha_bar[k]
                y0_hat = (y - torch.sqrt(1.0 - ab_k) * eps_hat) / torch.sqrt(ab_k).clamp_min(1e-4)
                y0_hat = y0_hat.clamp(-12.0, 12.0)
                if idx_i == len(seq_rev) - 1:
                    y = y0_hat
                else:
                    k_prev = seq_rev[idx_i + 1]
                    ab_prev = self.alpha_bar[k_prev]
                    y = torch.sqrt(ab_prev) * y0_hat + torch.sqrt(1.0 - ab_prev) * eps_hat
            preds.append(y)
        return torch.stack(preds, dim=0).mean(dim=0)


# ==============================================================================
# 3. Causal-ContiFormer (Chen et al., NeurIPS 2023 — continuous-time attention)
# ==============================================================================
class ContinuousTimeAttnLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)
        # Learnable continuous-time ODE-like decay rates per head
        self.log_decay = nn.Parameter(torch.linspace(-2.5, -0.5, n_heads))
        self.dt_bias = nn.Sequential(nn.Linear(2, n_heads), nn.Tanh())
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Linear(d_model * 2, d_model)
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, h: torch.Tensor, dt_mat: torch.Tensor, valid_k: torch.Tensor) -> torch.Tensor:
        # h: (N, L, d), dt_mat: (L, L) >= 0 for j <= i, valid_k: (N, L) bool
        N, L, d = h.shape
        Q = self.q_proj(h).view(N, L, self.n_heads, self.d_k).transpose(1, 2)
        K = self.k_proj(h).view(N, L, self.n_heads, self.d_k).transpose(1, 2)
        V = self.v_proj(h).view(N, L, self.n_heads, self.d_k).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)  # (N, H, L, L)
        decay = F.softplus(self.log_decay).view(1, self.n_heads, 1, 1)
        scores = scores - decay * dt_mat.unsqueeze(0).unsqueeze(0)
        # Causal mask: strictly j <= i
        causal = torch.triu(torch.ones(L, L, device=h.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal.unsqueeze(0).unsqueeze(0), -1e4)
        # Mask unobserved timesteps (keep self-step to avoid all-inf)
        inv_k = (~valid_k).unsqueeze(1).unsqueeze(2)  # (N, 1, 1, L)
        diag_eye = torch.eye(L, device=h.device, dtype=torch.bool).unsqueeze(0).unsqueeze(0)
        scores = scores.masked_fill(inv_k & (~diag_eye), -1e4)

        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, V).transpose(1, 2).reshape(N, L, d)
        h = self.norm1(h + self.o_proj(out))
        h = self.norm2(h + self.ffn(h))
        return h


class CausalContiFormer(nn.Module):
    def __init__(self, M: int, D: int, T_out: int, d_model: int = 48, n_heads: int = 4):
        super().__init__()
        self.M = M
        self.in_proj = nn.Linear(2 * D + 3, d_model)
        self.sensor_emb = nn.Embedding(M, d_model)
        self.ct1 = ContinuousTimeAttnLayer(d_model, n_heads)
        self.ct2 = ContinuousTimeAttnLayer(d_model, n_heads)
        self.spat_attn = nn.MultiheadAttention(d_model, num_heads=n_heads, batch_first=True)
        self.spat_norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, T_out))

    def forward(self, x: torch.Tensor, mask: torch.Tensor, lag: torch.Tensor) -> torch.Tensor:
        B, L, M, D = x.shape
        t_age = torch.linspace(float(L - 1), 0.0, L, device=x.device) / float(L)
        t_sin = torch.sin(2.0 * math.pi * t_age).view(1, L, 1, 1).expand(B, L, M, 1)
        t_cos = torch.cos(2.0 * math.pi * t_age).view(1, L, 1, 1).expand(B, L, M, 1)
        inp = torch.cat([x, mask, lag.unsqueeze(-1), t_sin, t_cos], dim=-1)
        s_ids = torch.arange(M, device=x.device)
        h = self.in_proj(inp) + self.sensor_emb(s_ids).view(1, 1, M, -1)

        ht = h.permute(0, 2, 1, 3).reshape(B * M, L, -1)
        valid_k = (mask.sum(dim=-1) > 0).permute(0, 2, 1).reshape(B * M, L)
        idx = torch.arange(L, device=x.device, dtype=torch.float32)
        dt_mat = (idx.unsqueeze(1) - idx.unsqueeze(0)).clamp_min(0.0) / 6.0

        ht = self.ct1(ht, dt_mat, valid_k)
        ht = self.ct2(ht, dt_mat, valid_k)
        h_last = ht[:, -1, :].view(B, M, -1)
        hs, _ = self.spat_attn(h_last, h_last, h_last)
        h_out = self.spat_norm(h_last + hs)
        return self.head(h_out)


# ==============================================================================
# 4. Causal-GraFITi (Yalavarthi et al., AAAI 2024 — bipartite irregular GNN)
# ==============================================================================
class CausalGraFITi(nn.Module):
    """
    Bipartite graph over observed (time, sensor) observation nodes connected to
    query sensor nodes at decision time T with continuous time-lag edge features.
    """
    def __init__(self, M: int, D: int, T_out: int, d_model: int = 48, n_heads: int = 4):
        super().__init__()
        self.M = M
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.obs_enc = nn.Linear(2 * D + 2, d_model)
        self.node_emb = nn.Embedding(M, d_model)
        # Factorized continuous edge bias: f_time(dt_dec, arr_lag) + f_same(m==n, dt_dec)
        self.edge_obs = nn.Sequential(nn.Linear(2, d_model), nn.GELU(), nn.Linear(d_model, n_heads))
        self.edge_same = nn.Sequential(nn.Linear(1, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, n_heads))

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)
        self.norm1 = nn.LayerNorm(d_model)

        self.q_self = nn.MultiheadAttention(d_model, num_heads=n_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, T_out))

    def forward(self, x: torch.Tensor, mask: torch.Tensor, lag: torch.Tensor) -> torch.Tensor:
        B, L, M, D = x.shape
        dt_dec = torch.linspace(float(L), 1.0, L, device=x.device) / float(L)  # (L,)
        dt_grid = dt_dec.view(1, L, 1, 1).expand(B, L, M, 1)
        s_ids = torch.arange(M, device=x.device)
        s_emb = self.node_emb(s_ids)  # (M, d)

        obs_in = torch.cat([x, mask, lag.unsqueeze(-1), dt_grid], dim=-1)
        h_obs = F.gelu(self.obs_enc(obs_in)) + s_emb.view(1, 1, M, -1)
        h_obs = h_obs.reshape(B, L * M, self.d_model)
        obs_valid = (mask.sum(dim=-1) > 0).reshape(B, L * M)

        h_q = s_emb.unsqueeze(0).expand(B, M, -1)

        # Fast factorized bipartite edge bias: O(B * L * M) instead of O(B * M^2 * L)
        e_obs_feat = torch.cat([dt_grid, lag.unsqueeze(-1)], dim=-1).reshape(B, L * M, 2)
        b_obs = self.edge_obs(e_obs_feat).permute(0, 2, 1).unsqueeze(2)  # (B, H, 1, LM)
        same_w = self.edge_same(dt_dec.unsqueeze(-1))  # (L, H)
        eye_m = torch.eye(M, device=x.device)  # (M_q, M_o)
        # (H, M_q, L, M_o) -> (1, H, M, LM)
        b_same = torch.einsum("lh,mn->hmln", same_w, eye_m).reshape(1, self.n_heads, M, L * M)
        edge_bias = b_obs + b_same

        Q = self.q_proj(h_q).view(B, M, self.n_heads, self.d_k).transpose(1, 2)
        K = self.k_proj(h_obs).view(B, L * M, self.n_heads, self.d_k).transpose(1, 2)
        V = self.v_proj(h_obs).view(B, L * M, self.n_heads, self.d_k).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k) + edge_bias
        any_valid = obs_valid.any(dim=-1, keepdim=True)
        eff_valid = torch.where(any_valid, obs_valid, torch.ones_like(obs_valid))
        scores = scores.masked_fill(~eff_valid.unsqueeze(1).unsqueeze(2), -1e4)
        attn = F.softmax(scores, dim=-1)
        agg = torch.matmul(attn, V).transpose(1, 2).reshape(B, M, self.d_model)
        h_q = self.norm1(h_q + self.o_proj(agg))

        hq2, _ = self.q_self(h_q, h_q, h_q)
        h_q = self.norm2(h_q + hq2)
        return self.head(h_q)


# ==============================================================================
# 5. Causal-ImputeFormer (Nie et al., KDD 2024 — Low-Rankness-Induced Transformer)
# ==============================================================================
class LowRankProjectedAttention(nn.Module):
    """Temporal attention projected through r_rank learned low-rank tokens (ImputeFormer)."""
    def __init__(self, d_model: int, n_heads: int = 4, r_rank: int = 6):
        super().__init__()
        self.proj_tokens = nn.Parameter(torch.randn(1, r_rank, d_model) * 0.02)
        self.attn_in = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.attn_out = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: (N, L, d)
        N = h.shape[0]
        p = self.proj_tokens.expand(N, -1, -1)
        z, _ = self.attn_in(p, h, h)
        out, _ = self.attn_out(h, z, z)
        return self.norm(h + out)


class CausalImputeFormer(nn.Module):
    def __init__(self, M: int, D: int, T_out: int, d_model: int = 48, r_rank: int = 6):
        super().__init__()
        self.M = M
        self.in_proj = nn.Linear(2 * D + 1, d_model)
        self.node_emb = nn.Parameter(torch.randn(1, 1, M, d_model) * 0.02)
        self.time_emb = nn.Parameter(torch.randn(1, 24, 1, d_model) * 0.02)
        self.lr_temp1 = LowRankProjectedAttention(d_model, n_heads=4, r_rank=r_rank)
        self.spat1 = nn.MultiheadAttention(d_model, num_heads=4, batch_first=True)
        self.norm_s1 = nn.LayerNorm(d_model)
        self.lr_temp2 = LowRankProjectedAttention(d_model, n_heads=4, r_rank=r_rank)
        self.spat2 = nn.MultiheadAttention(d_model, num_heads=4, batch_first=True)
        self.norm_s2 = nn.LayerNorm(d_model)
        # Fourier spectral gating on temporal axis (low-frequency bias)
        self.freq_gate = nn.Parameter(torch.ones(1, 13, 1, d_model))
        self.head = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.GELU(), nn.Linear(d_model, T_out))

    def forward(self, x: torch.Tensor, mask: torch.Tensor, lag: torch.Tensor) -> torch.Tensor:
        B, L, M, D = x.shape
        h = F.gelu(self.in_proj(torch.cat([x, mask, lag.unsqueeze(-1)], dim=-1))) + self.node_emb + self.time_emb[:, :L]

        # Layer 1: Low-rank temporal -> Embedded spatial
        ht = self.lr_temp1(h.permute(0, 2, 1, 3).reshape(B * M, L, -1)).view(B, M, L, -1).permute(0, 2, 1, 3)
        hs_in = ht.reshape(B * L, M, -1)
        hs, _ = self.spat1(hs_in, hs_in, hs_in)
        h = self.norm_s1(hs_in + hs).view(B, L, M, -1)

        # Fourier low-rank temporal filtering
        hf = torch.fft.rfft(h, dim=1)
        hf = hf * torch.sigmoid(self.freq_gate[:, : hf.shape[1]])
        h = h + 0.25 * torch.fft.irfft(hf, n=L, dim=1)

        # Layer 2
        ht = self.lr_temp2(h.permute(0, 2, 1, 3).reshape(B * M, L, -1)).view(B, M, L, -1).permute(0, 2, 1, 3)
        hs_in = ht.reshape(B * L, M, -1)
        hs, _ = self.spat2(hs_in, hs_in, hs_in)
        h = self.norm_s2(hs_in + hs).view(B, L, M, -1)

        # Readout from target bin window (last 6h mean + last step)
        h_read = torch.cat([h[:, -6:, :, :].mean(dim=1), h[:, -1, :, :]], dim=-1)
        return self.head(h_read)


# ==============================================================================
# 6. Causal-MSAGNN (Sun et al., ESWA 2026 — Multi-Scale Adaptive GNN)
# ==============================================================================
class CausalMSAGNN(nn.Module):
    def __init__(self, M: int, D: int, T_out: int, A_adj: np.ndarray, d_model: int = 48, emb_dim: int = 12):
        super().__init__()
        self.M = M
        self.register_buffer("A_stat", normalize_adj(A_adj))
        self.in_proj = nn.Linear(2 * D + 1, d_model)

        # Multi-scale strictly causal 1D convolutions (receptive fields: 1h, 3h, 6h)
        self.conv_s1 = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.conv_s3 = nn.Conv1d(d_model, d_model, kernel_size=3)
        self.conv_s6 = nn.Conv1d(d_model, d_model, kernel_size=6)
        self.scale_fuse = nn.Linear(3 * d_model, d_model)

        # Dynamic adaptive graph parameters E1, E2 (per scale fusion)
        self.E1 = nn.Parameter(torch.randn(M, emb_dim) * 0.1)
        self.E2 = nn.Parameter(torch.randn(M, emb_dim) * 0.1)
        self.dyn_q = nn.Linear(d_model, emb_dim)
        self.dyn_k = nn.Linear(d_model, emb_dim)

        self.gcn1 = nn.Linear(d_model * 2, d_model)
        self.gcn2 = nn.Linear(d_model * 2, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.GELU(), nn.Linear(d_model, T_out))

    def forward(self, x: torch.Tensor, mask: torch.Tensor, lag: torch.Tensor) -> torch.Tensor:
        B, L, M, D = x.shape
        h = F.gelu(self.in_proj(torch.cat([x, mask, lag.unsqueeze(-1)], dim=-1)))  # (B, L, M, d)

        # Multi-scale causal convolutions along time axis (left-padded only!)
        hc = h.permute(0, 2, 3, 1).reshape(B * M, -1, L)  # (BM, d, L)
        c1 = F.gelu(self.conv_s1(hc))
        c3 = F.gelu(self.conv_s3(F.pad(hc, (2, 0))))
        c6 = F.gelu(self.conv_s6(F.pad(hc, (5, 0))))
        hm = torch.cat([c1, c3, c6], dim=1).permute(0, 2, 1).reshape(B, M, L, -1).permute(0, 2, 1, 3)
        hm = F.gelu(self.scale_fuse(hm))  # (B, L, M, d)

        # Summary over recent 6h + last hour
        h_rec = hm[:, -6:, :, :].mean(dim=1)  # (B, M, d)
        h_last = hm[:, -1, :, :]              # (B, M, d)

        # Static + Learned Adaptive + Input-Dependent Dynamic Graph Adjacency
        A_adap = F.softmax(F.relu(self.E1 @ self.E2.T), dim=-1)  # (M, M)
        A_dyn = F.softmax(
            torch.matmul(self.dyn_q(h_rec), self.dyn_k(h_rec).transpose(-2, -1)) / math.sqrt(self.E1.shape[1]),
            dim=-1,
        )  # (B, M, M)
        A_comb = 0.4 * self.A_stat.unsqueeze(0) + 0.3 * A_adap.unsqueeze(0) + 0.3 * A_dyn

        # 2-hop adaptive graph propagation
        g1 = torch.matmul(A_comb, h_rec)
        h1 = self.norm1(h_rec + F.gelu(self.gcn1(torch.cat([h_rec, g1], dim=-1))))
        g2 = torch.matmul(A_comb, h1)
        h2 = self.norm2(h1 + F.gelu(self.gcn2(torch.cat([h1, g2], dim=-1))))

        return self.head(torch.cat([h2, h_last], dim=-1))


# ==============================================================================
# Unified training, evaluation, timing & invariance audit
# ==============================================================================
def build_model(name: str, M: int, D: int, T_out: int, A_adj: np.ndarray) -> nn.Module:
    if name == "Causal_GRIN":
        return CausalGRIN(M, D, T_out, A_adj, hidden=48)
    if name == "Causal_CSDI":
        return CausalCSDI(M, D, T_out, A_adj, d_model=48, n_steps=20)
    if name == "Causal_ContiFormer":
        return CausalContiFormer(M, D, T_out, d_model=48, n_heads=4)
    if name == "Causal_GraFITi":
        return CausalGraFITi(M, D, T_out, d_model=48, n_heads=4)
    if name == "Causal_ImputeFormer":
        return CausalImputeFormer(M, D, T_out, d_model=48, r_rank=6)
    if name == "Causal_MSAGNN":
        return CausalMSAGNN(M, D, T_out, A_adj, d_model=48, emb_dim=12)
    raise ValueError(name)


