"""alpha-MDF building blocks (Liu et al., CoRL 2023), scaled down for a CPU demo.

Shapes follow the paper: an ensemble of E latent states, each of dimension dx.
    latent state ensemble   X : [B, E, dx]
    latent window           X : [B, E, N, dx]
Stochasticity (process noise, observation uncertainty) comes from MC-dropout, which stays
active at inference so repeated forward passes sample an ensemble (paper App. A.2).
Demo-specific choice: every latent producer (A, f_theta, s_m) ends in tanh, so the latent space is the
cube [-1, 1]^dx. The attention-gain update is a convex combination, so the recursive filter can never
leave that cube, which keeps long open-loop stretches from exploding.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class MCDropout(nn.Module):
    """Dropout that is always on -> a stochastic neural network (SNN)."""

    def __init__(self, p: float = 0.1):
        super().__init__()
        self.p = p

    def forward(self, x):
        return F.dropout(x, self.p, training=True)


def sinusoid(n: int, d: int) -> torch.Tensor:
    pos = torch.arange(n, dtype=torch.float32)[:, None]
    div = torch.exp(torch.arange(0, d, 2, dtype=torch.float32) * (-math.log(10000.0) / d))
    pe = torch.zeros(n, d)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


def snn_mlp(d_in: int, d_out: int, hidden: int = 128, p: float = 0.1) -> nn.Sequential:
    return nn.Sequential(nn.Linear(d_in, hidden), nn.LeakyReLU(), MCDropout(p),
                         nn.Linear(hidden, hidden), nn.LeakyReLU(), MCDropout(p),
                         nn.Linear(hidden, d_out))


# ---------------------------------------------------------------- auxiliary model A  (Eq. 7)
class AuxiliaryModel(nn.Module):
    """Lifts the actual (low-dim) state window into an ensemble of latent states for training."""

    def __init__(self, dim_gt: int, dx: int, E: int):
        super().__init__()
        self.E = E
        self.net = snn_mlp(dim_gt, dx, 128)

    def forward(self, x_gt):  # [B, N, dim_gt] -> [B, E, N, dx]
        return torch.tanh(self.net(x_gt[:, None].expand(-1, self.E, -1, -1)))


# ---------------------------------------------------------- transformer process model f_theta (Eq. 3)
class ProcessModel(nn.Module):
    """x_t ~ f(x_t | a_t, x_{t-N:t-1}): a transformer over the latent window plus an action token,
    with positional embeddings (time index) and type embeddings (state=0, action=1)."""

    def __init__(self, dx: int, da: int, N: int, d_model: int = 64, heads: int = 4, layers: int = 2):
        super().__init__()
        self.N = N
        self.embed_x = nn.Sequential(nn.Linear(dx, d_model), nn.LeakyReLU(), MCDropout(0.1))
        self.embed_a = nn.Linear(da, d_model)
        self.register_buffer("pos", sinusoid(N + 1, d_model))
        self.register_buffer("typ", sinusoid(2, d_model))
        layer = nn.TransformerEncoderLayer(d_model, heads, 4 * d_model, dropout=0.0, batch_first=True,
                                           norm_first=True)
        self.tf = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.Linear(d_model, 128), nn.LeakyReLU(), MCDropout(0.1), nn.Linear(128, dx))

    def forward(self, X_win, a):  # [B,E,N,dx], [B,da] -> [B,E,dx]
        B, E, N, dx = X_win.shape
        hx = self.embed_x(X_win.reshape(B * E, N, dx))
        ha = self.embed_a(a)[:, None, None].expand(-1, E, -1, -1).reshape(B * E, 1, -1)
        h = torch.cat([hx, ha], 1)
        h = h + self.pos[None] + torch.cat([self.typ[:1].expand(N, -1), self.typ[1:]], 0)[None]
        h = self.tf(h)[:, N - 1]  # read out at the most recent state token
        return torch.tanh(torch.atanh(X_win[:, :, -1].clamp(-0.999, 0.999)) + self.head(h).reshape(B, E, dx))  # residual


# ------------------------------------------------------------------- sensor encoders s_m (Eq. 4)
def gaussian_sample(h: torch.Tensor) -> torch.Tensor:
    """Stochastic encoder head: h = [mu, log_sigma] per member -> tanh(mu + sigma * eps).
    sigma depends on the input, so an encoder can *say* when its reading is unreliable by widening its
    ensemble; the attention gain learns to read that spread (trained end-to-end through L_e2e)."""
    mu, log_sigma = h.chunk(2, -1)
    return torch.tanh(mu + log_sigma.clamp(-6, 1).exp() * torch.randn_like(mu))


class ImageEncoder(nn.Module):
    def __init__(self, dx: int, E: int):
        super().__init__()
        self.E = E
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, 3, 2, 1), nn.LeakyReLU(),
            nn.Conv2d(16, 32, 3, 2, 1), nn.LeakyReLU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.LeakyReLU(), nn.Flatten(),
            nn.Linear(64 * 16, 256), nn.LeakyReLU())
        self.head = snn_mlp(256, 2 * dx, 256, p=0.2)

    def forward(self, img):  # [B, H, W] -> [B, E, dx]
        f = self.cnn(img[:, None])
        return gaussian_sample(self.head(f[:, None].expand(-1, self.E, -1)))


class VectorEncoder(nn.Module):
    def __init__(self, d_in: int, dx: int, E: int):
        super().__init__()
        self.E = E
        self.head = snn_mlp(d_in, 2 * dx, 128, p=0.05)

    def forward(self, y):  # [B, d_in] -> [B, E, dx]
        return gaussian_sample(self.head(y[:, None].expand(-1, self.E, -1)))


# ------------------------------------------------------------------ attention gain (Eq. 5)
class AttentionGain(nn.Module):
    """Replaces the Kalman gain.

    Tokens are *latent dimensions*; each token's feature vector is the E-member ensemble along
    that dimension (so the token "is" a distribution).
      K = zero-centred [X' ; Y'_1 ; ... ; Y'_M]    ((M+1)dx tokens, each in R^E)   -> uncertainty
      V = raw          [X  ; Y_1  ; ... ; Y_M ]
      Q = learned auxiliary query tokens           (dx tokens in R^E)
    A causality mask M~ keeps only the diagonal of every (dx x dx) block, so latent index i of the
    state can only attend to index i of the prediction and of each observation. Missing
    modalities are handled by masking their block entirely.
    The output is a per-dimension, context-dependent convex combination of prediction and
    observations, i.e. a learned, input-dependent gain.

    Demo-specific detail: each key token (a centred ensemble) is *sorted* before projection and no
    LayerNorm is applied to it. Ensemble members are exchangeable, so their order carries no meaning;
    sorted, the token is an empirical quantile function and a linear projection can read its spread
    (= uncertainty). Unsorted, a linear map of a zero-mean random-order vector is just noise, and a
    LayerNorm would divide the spread away. Without this the learned gain collapsed to a constant.
    """

    def __init__(self, dx: int, E: int, M: int):
        super().__init__()
        self.dx, self.E, self.M = dx, E, M
        self.Q = nn.Parameter(torch.rand(dx, E))
        self.register_buffer("pe", sinusoid((M + 1) * dx, E))
        self.ln = nn.LayerNorm(E)
        self.k_scale = nn.Parameter(torch.tensor(10.0))  # latent ensembles are tight; start sensitive
        self.Wq = nn.Linear(E, E)
        self.Wk = nn.Linear(E, E)
        eye = torch.eye(dx, dtype=torch.bool)
        self.register_buffer("diag", eye.repeat(1, M + 1))  # [dx, (M+1)dx]

    def mask(self, avail: torch.Tensor) -> torch.Tensor:
        """avail: [B, M] bool -> allowed [B, dx, (M+1)dx] bool (state block is always allowed)."""
        B = avail.shape[0]
        block = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=avail.device), avail], 1)
        return self.diag[None] & block.repeat_interleave(self.dx, 1)[:, None, :]

    def forward(self, X, Ys, avail):
        """X: [B,E,dx]; Ys: list of M tensors [B,E,dx] (anything for missing ones); avail: [B,M]."""
        B = X.shape[0]
        Ys = [torch.where(avail[:, m, None, None], Y, torch.zeros_like(Y)) for m, Y in enumerate(Ys)]
        V = torch.cat([X] + Ys, 2).transpose(1, 2)  # [B, (M+1)dx, E]
        K = (V - V.mean(2, keepdim=True)).sort(-1).values  # zero-centred ensembles as quantile functions
        q = self.Wq(self.ln(self.Q + self.pe[: self.dx]))[None].expand(B, -1, -1)
        k = self.Wk(self.k_scale * K + self.pe[None])
        scores = q @ k.transpose(1, 2) / math.sqrt(self.E)  # [B, dx, (M+1)dx]
        scores = scores.masked_fill(~self.mask(avail), float("-inf"))
        attn = scores.softmax(-1)
        out = (attn @ V).transpose(1, 2)  # [B, E, dx]
        return out, attn

    @staticmethod
    def modality_weights(attn: torch.Tensor, dx: int) -> torch.Tensor:
        """Collapse [B, dx, (M+1)dx] -> [B, M+1]: average weight given to state / each modality."""
        B, _, L = attn.shape
        return attn.reshape(B, dx, L // dx, dx).sum(-1).mean(1)


class FixedGain(nn.Module):
    """Ablation: same update form but the per-dimension weights are learned *constants*
    (a steady-state, context-independent gain). Isolates the value of the attention."""

    def __init__(self, dx: int, E: int, M: int):
        super().__init__()
        self.dx, self.M = dx, M
        self.logits = nn.Parameter(torch.zeros(dx, M + 1))

    def forward(self, X, Ys, avail):
        B = X.shape[0]
        block = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=X.device), avail], 1)
        w = self.logits[None].masked_fill(~block[:, None, :], float("-inf")).softmax(-1)  # [B,dx,M+1]
        V = torch.stack([X] + list(Ys), -1)  # [B,E,dx,M+1]
        V = torch.where(block[:, None, None, :], V, torch.zeros_like(V))
        out = (V * w[:, None]).sum(-1)
        attn = torch.zeros(B, self.dx, (self.M + 1) * self.dx, device=X.device)
        idx = torch.arange(self.dx, device=X.device)
        for m in range(self.M + 1):
            attn[:, idx, m * self.dx + idx] = w[..., m]
        return out, attn


# ------------------------------------------------------------------------------- decoder D
class Decoder(nn.Module):
    def __init__(self, dx: int, dim_gt: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dx, 128), nn.LeakyReLU(), nn.Linear(128, 128), nn.LeakyReLU(),
                                 nn.Linear(128, dim_gt))

    def forward(self, X):  # [..., dx] -> [..., dim_gt]
        return self.net(X)


# ----------------------------------------------------------------------------- full filter
class AlphaMDF(nn.Module):
    def __init__(self, dim_gt=4, da=2, dim_joint=4, dx=64, E=16, N=8, gain="attention"):
        super().__init__()
        self.dx, self.E, self.N, self.M = dx, E, N, 2
        self.aux = AuxiliaryModel(dim_gt, dx, E)
        self.process = ProcessModel(dx, da, N)
        self.encoders = nn.ModuleList([ImageEncoder(dx, E), VectorEncoder(dim_joint, dx, E)])
        self.gain = (AttentionGain if gain == "attention" else FixedGain)(dx, E, self.M)
        self.decoder = Decoder(dx, dim_gt)

    def encode(self, obs):
        return [enc(o) for enc, o in zip(self.encoders, obs)]

    def step(self, X_win, a, obs, avail):
        """One predict + update step. Returns predicted, updated latent ensembles, latent obs, attention."""
        X_pred = self.process(X_win, a)
        Ys = self.encode(obs)
        X_upd, attn = self.gain(X_pred, Ys, avail)
        return X_pred, X_upd, Ys, attn
