import numpy as np
import torch

from alphamdf.filtering import run_filter, to_torch
from alphamdf.model import AlphaMDF, AttentionGain
from alphamdf.task import make_dataset, stack

DX, E = 8, 6


def test_attention_gain_is_diagonal_and_convex():
    torch.manual_seed(0)
    ag = AttentionGain(DX, E, M=2)
    X, Y1, Y2 = (torch.randn(3, E, DX) for _ in range(3))
    avail = torch.tensor([[True, True], [True, False], [False, False]])
    out, attn = ag(X, [Y1, Y2], avail)
    assert out.shape == (3, E, DX) and attn.shape == (3, DX, 3 * DX)
    # rows are distributions
    assert torch.allclose(attn.sum(-1), torch.ones(3, DX), atol=1e-5)
    # causality mask: latent index i only attends to index i of each block
    blocks = attn.reshape(3, DX, 3, DX)
    off = blocks * (1 - torch.eye(DX))[None, :, None, :]
    assert off.abs().max() == 0
    # missing modalities receive zero weight; with nothing available the update returns the prediction
    assert blocks[1, :, 2].abs().max() == 0
    assert torch.allclose(out[2], X[2], atol=1e-5)
    # output is a per-dimension convex combination of the (state, obs) values
    w = torch.diagonal(blocks[0], dim1=0, dim2=2)  # [3, DX]
    expected = w[0] * X[0] + w[1] * Y1[0] + w[2] * Y2[0]
    assert torch.allclose(out[0], expected, atol=1e-5)


def test_modality_weights_sum_to_one():
    attn = torch.softmax(torch.randn(2, DX, 3 * DX), -1)
    assert torch.allclose(AttentionGain.modality_weights(attn, DX).sum(-1), torch.ones(2), atol=1e-5)


def test_filter_runs_end_to_end():
    D = to_torch(stack(make_dataset(2, T=60, seed=0)))
    for gain in ("attention", "fixed"):
        model = AlphaMDF(dx=16, E=4, N=4, gain=gain)
        avail = torch.ones(2, 60, 2, dtype=torch.bool)
        avail[:, 8:12, 0] = False
        r = run_filter(model, D, avail)
        assert r["mean"].shape == (2, 60, 4) and r["ensemble"].shape == (2, 60, 4, 4)
        assert np.isfinite(r["mean"]).all()
        assert np.allclose(np.nansum(r["weights"][:, 4:], -1), 1, atol=1e-4)
