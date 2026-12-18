"""Training (paper Eq. 6 losses + the official repo's unrolled curriculum) and recursive inference."""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F

from .model import AlphaMDF, AttentionGain


def to_torch(d: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
    return {k: torch.as_tensor(v) for k, v in d.items()}


def sample_modalities(B: int, M: int, gen: torch.Generator, p_full: float = 0.4) -> torch.Tensor:
    """Official recipe: all modalities with prob p_full, otherwise a random strict subset."""
    avail = torch.ones(B, M, dtype=torch.bool)
    partial = torch.rand(B, generator=gen) >= p_full
    drop = torch.randint(0, M, (B,), generator=gen)
    avail[partial, drop[partial]] = False
    return avail


def perturb_window(gt_win: torch.Tensor, max_sigma: float, gen: torch.Generator) -> torch.Tensor:
    """Offset the joint angles of a ground-truth window by a random drift (constant over the window, scale
    ~U(0, max_sigma) rad per sample) and recompute the end-effector, so the window looks like the output
    of an imperfect filter instead of perfect teacher forcing."""
    B = gt_win.shape[0]
    sig = torch.rand(B, 1, 1, generator=gen) * max_sigma
    q = gt_win[..., :2] + sig * torch.randn(B, 1, 2, generator=gen)
    q1, q2 = q[..., 0], q[..., 1]
    ee = torch.stack([torch.cos(q1) + torch.cos(q1 + q2), torch.sin(q1) + torch.sin(q1 + q2)], -1)
    return torch.cat([q, ee], -1)


def train(model: AlphaMDF, D: dict[str, torch.Tensor], steps: int = 3000, batch: int = 32, unroll: int = 6,
          win_noise: float = 0.4, align: float = 1.0, lr: float = 1e-3, seed: int = 0, log_every: int = 250,
          tag: str = "") -> list[float]:
    """L = L_f (prediction) + L_e2e (after attention gain) + L_s (each latent observation), per unrolled step.

    Step 1 starts from the auxiliary model's lift of the ground-truth window; each further step appends the
    filter's own updated latent state to the window, as in the official two-step curriculum (we use
    `unroll` steps, default 6) so the process model also learns to consume filtered latents.
    Demo addition: the starting window is perturbed (`perturb_window`). With a perfect teacher-forced window
    the prediction is always better than the sensors, the gain learns to ignore observations and the
    long recursive rollout at test time drifts away.
    Demo addition 2 (`align`): the decoder alone does not pin down a unique latent per state, so the
    camera encoder, joint encoder and A could encode the same arm pose as different latent vectors, and
    a per-dimension convex combination of them would decode to garbage. We pull each encoder's latent
    mean toward A(x_t) (the official repo has a similar, disabled, cross-encoder consistency term)."""
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=max(0.05, 3 / steps))
    S, T = D["state"].shape[:2]
    N = model.N
    hist, t0 = [], time.time()
    for it in range(1, steps + 1):
        si = torch.randint(0, S, (batch,), generator=gen)
        ti = torch.randint(N, T - unroll + 1, (batch,), generator=gen)
        win_idx = ti[:, None] + torch.arange(-N, 0)[None]
        gt_win = perturb_window(D["state"][si[:, None], win_idx], win_noise, gen)
        X_win = model.aux(gt_win)
        loss = F.mse_loss(model.decoder(X_win).mean(1), gt_win)  # keeps aux latents decodable
        for k in range(unroll):
            t = ti + k
            x = D["state"][si, t]
            avail = sample_modalities(batch, model.M, gen)
            obs = [D["camera"][si, t], D["joints"][si, t]]
            X_pred, X_upd, Ys, _ = model.step(X_win, D["action"][si, t], obs, avail)
            loss = loss + F.mse_loss(model.decoder(X_pred).mean(1), x)  # L_f
            loss = loss + F.mse_loss(model.decoder(X_upd).mean(1), x)  # L_e2e
            for Y in Ys:  # L_s
                loss = loss + F.mse_loss(model.decoder(Y).mean(1), x)
            if align > 0:  # demo addition: all latent sources share one "dialect" (see docstring)
                anchor = model.aux(x[:, None])[:, :, 0].mean(1)
                loss = loss + align * sum(F.mse_loss(Y.mean(1), anchor) for Y in Ys)
            X_win = torch.cat([X_win[:, :, 1:], X_upd[:, :, None]], 2)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        hist.append(loss.item())
        if it % log_every == 0 or it == steps:
            print(f"  [{tag}] step {it:5d}/{steps}  loss {np.mean(hist[-log_every:]):.4f}  ({time.time() - t0:.0f}s)",
                  flush=True)
    return hist


@torch.no_grad()
def run_filter(model: AlphaMDF, D: dict[str, torch.Tensor], avail: torch.Tensor) -> dict[str, np.ndarray]:
    """Recursive filtering over whole sequences (batched over sequences).

    avail: [S, T, M] bool, which modalities the filter may use at each step.
    Initialisation follows the official test loop: the first window is lifted from ground truth by A.
    """
    S, T = D["state"].shape[:2]
    N, dx = model.N, model.dx
    X_win = model.aux(D["state"][:, :N])
    ens = torch.zeros(S, T, model.E, D["state"].shape[-1])
    ens[:, :N] = model.decoder(X_win).permute(0, 2, 1, 3)
    w = torch.full((S, T, model.M + 1), float("nan"))
    attn_snap = None
    for t in range(N, T):
        obs = [D["camera"][:, t], D["joints"][:, t]]
        _, X_upd, _, attn = model.step(X_win, D["action"][:, t], obs, avail[:, t])
        ens[:, t] = model.decoder(X_upd)
        w[:, t] = AttentionGain.modality_weights(attn, dx)
        if t == T // 2:
            attn_snap = attn[0].numpy()
        X_win = torch.cat([X_win[:, :, 1:], X_upd[:, :, None]], 2)
    return {"ensemble": ens.numpy(), "mean": ens.mean(2).numpy(), "weights": w.numpy(), "attn": attn_snap}


@torch.no_grad()
def encoder_only(model: AlphaMDF, D: dict[str, torch.Tensor]) -> list[np.ndarray]:
    """Frame-wise estimate from each sensor encoder alone: D(s_m(y_t)), ensemble mean."""
    S, T = D["state"].shape[:2]
    outs = []
    for m, key in enumerate(["camera", "joints"]):
        y = D[key].reshape(S * T, *D[key].shape[2:])
        est = torch.cat([model.decoder(model.encoders[m](c)).mean(1) for c in y.split(1000)])
        outs.append(est.reshape(S, T, -1).numpy())
    return outs


def mae(est: np.ndarray, gt: np.ndarray, start: int) -> dict[str, float]:
    """Joint MAE in degrees and end-effector Euclidean error in cm, ignoring the first `start` steps."""
    e, g = est[:, start:], gt[:, start:]
    return {"joint_deg": float(np.degrees(np.abs(e[..., :2] - g[..., :2])).mean()),
            "ee_cm": float(100 * np.linalg.norm(e[..., 2:] - g[..., 2:], axis=-1).mean())}
