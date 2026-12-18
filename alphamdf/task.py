"""Toy multimodal state-estimation task: a planar 2-link arm observed by unreliable sensors.

State      x_t = [q1, q2, ee_x, ee_y]   (joint angles in rad, end-effector position in m)
Action     a_t = noisy, biased joint-velocity odometry (rad/s)  -> dead reckoning drifts
Modality 0 camera:  32x32 grey-scale rendering of the arm, pixel noise, random *occlusion* episodes
Modality 1 joints:  resolver-style encoders [sin q1, cos q1, sin q2, cos q2], random *noise-burst* faults

The two sensors fail at different, random times, so a good filter has to trust them in a
context-dependent way. That is exactly what alpha-MDF's attention gain is meant to learn.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

L1, L2 = 1.0, 1.0  # link lengths (m)
DT = 0.1  # s
IMG = 32  # image side (px)
MODALITIES = ("camera", "joints")


def forward_kinematics(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """q: [..., 2] -> elbow [..., 2], end-effector [..., 2]."""
    q1, q2 = q[..., 0], q[..., 1]
    elbow = np.stack([L1 * np.cos(q1), L1 * np.sin(q1)], -1)
    ee = elbow + np.stack([L2 * np.cos(q1 + q2), L2 * np.sin(q1 + q2)], -1)
    return elbow, ee


_YY, _XX = np.mgrid[0:IMG, 0:IMG].astype(np.float32)


def render(q: np.ndarray) -> np.ndarray:
    """Render arm configurations q [T, 2] to images [T, IMG, IMG] in [0, 1]."""
    elbow, ee = forward_kinematics(q)
    scale = (IMG / 2 - 2) / (L1 + L2)
    c = IMG / 2 - 0.5
    s = np.linspace(0, 1, 12, dtype=np.float32)[None, :, None]
    base = np.zeros_like(elbow)
    pts = np.concatenate([base[:, None] + s * (elbow - base)[:, None],
                          elbow[:, None] + s * (ee - elbow)[:, None]], 1)  # [T, 24, 2]
    px = c + scale * pts[..., 0]
    py = c - scale * pts[..., 1]
    d2 = (_XX[None, None] - px[..., None, None]) ** 2 + (_YY[None, None] - py[..., None, None]) ** 2
    img = np.exp(-d2 / (2 * 0.7**2)).max(1)
    # brighter end-effector marker
    ex, ey = c + scale * ee[:, 0], c - scale * ee[:, 1]
    d2e = (_XX[None] - ex[:, None, None]) ** 2 + (_YY[None] - ey[:, None, None]) ** 2
    img = np.maximum(img, 1.0 * np.exp(-d2e / (2 * 1.3**2)))
    return img.astype(np.float32)


def _episodes(rng, T, n_range=(1, 3), len_range=(10, 30)):
    mask = np.zeros(T, bool)
    for _ in range(rng.integers(*n_range, endpoint=True)):
        ln = rng.integers(*len_range, endpoint=True)
        s = rng.integers(10, T - ln)
        mask[s:s + ln] = True
    return mask


@dataclass
class Sequence:
    state: np.ndarray  # [T, 4]
    action: np.ndarray  # [T, 2]   a_t drives x_{t-1} -> x_t
    camera: np.ndarray  # [T, IMG, IMG]
    joints: np.ndarray  # [T, 4]
    cam_bad: np.ndarray  # [T] bool, occlusion episode
    joint_bad: np.ndarray  # [T] bool, noise-burst fault


def make_sequence(rng: np.random.Generator, T: int = 200) -> Sequence:
    t = np.arange(T) * DT
    q = np.zeros((T, 2))
    for j, (c_lim, a_tot) in enumerate([(1.4, 1.2), (1.3, 1.2)]):
        amps = rng.dirichlet(np.ones(3)) * a_tot
        w = rng.uniform(0.15, 0.9, 3)
        ph = rng.uniform(0, 2 * np.pi, 3)
        q[:, j] = rng.uniform(-c_lim, c_lim) + (amps * np.sin(w * t[:, None] + ph)).sum(1)
    _, ee = forward_kinematics(q)
    state = np.concatenate([q, ee], 1).astype(np.float32)

    # odometry: true velocity + per-sequence bias + white noise
    vel = np.diff(q, axis=0, prepend=q[:1]) / DT
    action = vel + rng.normal(0, 0.08, (1, 2)) + rng.normal(0, 0.25, (T, 2))

    # camera with occlusions
    cam = render(q)
    cam_bad = _episodes(rng, T)
    for i in np.flatnonzero(cam_bad):
        h, w_ = rng.integers(16, 26, 2)
        y0, x0 = rng.integers(0, IMG - h), rng.integers(0, IMG - w_)
        cam[i, y0:y0 + h, x0:x0 + w_] = rng.uniform(0.2, 0.8) + rng.normal(0, 0.2, (h, w_))
    cam = np.clip(cam + rng.normal(0, 0.12, cam.shape), 0, 1.2).astype(np.float32)

    # resolver joint encoders with noise-burst faults
    joints = np.stack([np.sin(q[:, 0]), np.cos(q[:, 0]), np.sin(q[:, 1]), np.cos(q[:, 1])], 1)
    joints = joints + rng.normal(0, 0.03, joints.shape)
    joint_bad = _episodes(rng, T)
    joints[joint_bad] += rng.normal(0, 0.6, (joint_bad.sum(), 4))
    return Sequence(state, action.astype(np.float32), cam, joints.astype(np.float32), cam_bad, joint_bad)


def make_dataset(n: int, T: int = 200, seed: int = 0) -> list[Sequence]:
    rng = np.random.default_rng(seed)
    return [make_sequence(rng, T) for _ in range(n)]


def stack(seqs: list[Sequence]) -> dict[str, np.ndarray]:
    return {k: np.stack([getattr(s, k) for s in seqs]) for k in Sequence.__dataclass_fields__}
