"""alpha-MDF toy demo: train an attention-gain differentiable filter and a fixed-gain ablation on a
2-link arm observed by an occluded camera and faulty joint encoders, then compare.

    python run_demo.py                  # train (or load cached checkpoints) + evaluate + figures
    python run_demo.py --steps 1000     # quicker, lower quality
    python run_demo.py --retrain        # ignore cached checkpoints
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from alphamdf.filtering import encoder_only, mae, run_filter, to_torch, train  # noqa: E402
from alphamdf.model import AlphaMDF  # noqa: E402
from alphamdf.task import make_dataset, stack  # noqa: E402

# colours (validated categorical palette: slots blue / orange / aqua / yellow)
C_GT, C_AMDF, C_FIX, C_CAM, C_JNT, C_STATE = "#0b0b0b", "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#6250d6"
INK2 = "#52514e"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#9a9993", "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6,
                     "legend.frameon": False, "savefig.dpi": 140})


def get_model(gain, D, args, ckpt_dir):
    path = os.path.join(ckpt_dir, f"{gain}.pt")
    torch.manual_seed(0)
    model = AlphaMDF(gain=gain, E=args.ensemble)
    if os.path.exists(path) and not args.retrain:
        model.load_state_dict(torch.load(path))
        print(f"[{gain}] loaded {path}")
    else:
        print(f"[{gain}] training for {args.steps} steps")
        train(model, D, steps=args.steps, unroll=args.unroll, win_noise=args.win_noise, align=args.align, tag=gain)
        torch.save(model.state_dict(), path)
    return model.eval()


def shade(ax, mask, color, alpha=0.18):
    on = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    for s, e in zip(on[::2], on[1::2]):
        ax.axvspan(s - 0.5, e - 0.5, color=color, alpha=alpha, lw=0)


def tracking_figure(path, i, gt, cam_bad, joint_bad, res_a, res_f, title, missing=None):
    fig, axs = plt.subplots(4, 1, figsize=(9, 8.4), sharex=True, gridspec_kw={"height_ratios": [1, 1, 1, 0.8]})
    T = gt.shape[1]
    t = np.arange(T)
    for ax in axs:
        shade(ax, cam_bad[i], C_CAM)
        shade(ax, joint_bad[i], C_JNT)
        if missing is not None:
            for (s, e), c in missing:
                ax.axvspan(s, e, facecolor="none", edgecolor=c, hatch="///", lw=0, alpha=0.5)
    ens = res_a["ensemble"][i]
    for k, (ax, lab) in enumerate(zip(axs[:2], ["q1 (deg)", "q2 (deg)"])):
        ax.fill_between(t, np.degrees(ens[:, :, k].min(1)), np.degrees(ens[:, :, k].max(1)), color=C_AMDF,
                        alpha=0.2, lw=0, label="α-MDF ensemble")
        ax.plot(t, np.degrees(gt[i, :, k]), color=C_GT, lw=1.6, ls="--", label="ground truth")
        ax.plot(t, np.degrees(res_f["mean"][i, :, k]), color=C_FIX, lw=1.4, label="fixed gain (ablation)")
        ax.plot(t, np.degrees(res_a["mean"][i, :, k]), color=C_AMDF, lw=1.8, label="α-MDF (attention gain)")
        ax.set_ylabel(lab)
    axs[0].legend(ncol=4, loc="upper left", bbox_to_anchor=(0, 1.32))
    for res, c, lab in [(res_f, C_FIX, "fixed gain"), (res_a, C_AMDF, "α-MDF")]:
        err = 100 * np.linalg.norm(res["mean"][i, :, 2:] - gt[i, :, 2:], axis=-1)
        axs[2].plot(t, err, color=c, lw=1.6, label=lab)
    axs[2].set_ylabel("EE error (cm)")
    w = res_a["weights"][i]
    axs[3].stackplot(t, w[:, 0], w[:, 1], w[:, 2], colors=[C_STATE, C_CAM, C_JNT], alpha=0.85,
                     labels=["prediction", "camera", "joint encoders"], edgecolor="white", linewidth=0.3)
    axs[3].set_ylim(0, 1)
    axs[3].set_ylabel("attention weight")
    axs[3].legend(ncol=3, loc="upper left", bbox_to_anchor=(0, 1.3))
    axs[3].set_xlabel("time step (0.1 s)")
    axs[3].set_xlim(0, T - 1)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, y=0.995)
    note = "shaded: green = camera occluded, yellow = joint-encoder fault"
    if missing is not None:
        note += ";  hatched = modality removed (masked in the attention gain)"
    fig.text(0.01, 0.005, note, color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.015, 1, 0.97))
    fig.savefig(path)
    plt.close(fig)


def sensors_figure(path, test, i):
    cam, cam_bad, jt, jb = test["camera"][i], test["cam_bad"][i], test["joints"][i], test["joint_bad"][i]
    clean = np.flatnonzero(~cam_bad)[[5, 40, 90]]
    occl = np.flatnonzero(cam_bad)[[0, len(np.flatnonzero(cam_bad)) // 2, -1]]
    fig = plt.figure(figsize=(9, 3.4))
    for k, ti in enumerate(list(clean) + list(occl)):
        ax = fig.add_axes((0.01 + k * 0.165, 0.45, 0.15, 0.5))
        ax.imshow(cam[ti], cmap="gray", vmin=0, vmax=1)
        ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
        ax.set_title(f"t={ti}" + ("  occluded" if cam_bad[ti] else ""), fontsize=8, color=INK2)
    ax = fig.add_axes((0.06, 0.1, 0.92, 0.27))
    shade(ax, jb, C_JNT, 0.3)
    ax.plot(jt[:, 0], color=C_AMDF, lw=1, label="sin q1 reading")
    ax.plot(jt[:, 2], color=C_FIX, lw=1, label="sin q2 reading")
    ax.set_xlim(0, len(jt) - 1)
    ax.legend(ncol=2, loc="upper right", fontsize=8)
    ax.set_title("joint encoders (yellow = noise-burst fault)", fontsize=8, color=INK2, loc="left")
    fig.savefig(path)
    plt.close(fig)


def mae_figure(path, table):
    names = list(table)
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    y = np.arange(len(names))[::-1]
    for ax, key, lab in [(axs[0], "ee_cm", "end-effector error (cm)"), (axs[1], "joint_deg", "joint error (deg)")]:
        vals = [table[n][key] for n in names]
        cols = [C_AMDF if n.startswith("α-MDF (camera + joints)") else "#b9b8b1" for n in names]
        ax.barh(y, vals, color=cols, height=0.62)
        for yy, v in zip(y, vals):
            ax.text(v, yy, f" {v:.1f}", va="center", fontsize=8, color=INK2)
        ax.set_xlabel(lab)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, max(vals) * 1.18)
    axs[0].set_yticks(y, names)
    fig.suptitle("Test-set mean absolute error (lower is better)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def attn_map_figure(path, attn, dx, show=16):
    """Crop the first `show` latent dims of the [dx, 3dx] attention map so the diagonal blocks are visible."""
    cols = np.concatenate([np.arange(show) + m * dx for m in range(3)])
    A = attn[:show][:, cols]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    im = ax.imshow(A, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for m in (1, 2):
        ax.axvline(m * show - 0.5, color=INK2, lw=0.8)
    ax.set_xticks([show / 2 - 0.5, 1.5 * show - 0.5, 2.5 * show - 0.5],
                  ["keys: predicted state X′", "keys: camera latent Ỹ′₁", "keys: joint latent Ỹ′₂"])
    ax.set_ylabel("query = latent index i")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.03, label="attention")
    ax.set_title(f"Attention-gain map (first {show} of {dx} latent dims): each row only attends to index i "
                 "of every block", fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--unroll", type=int, default=6)
    ap.add_argument("--win-noise", type=float, default=0.4)
    ap.add_argument("--align", type=float, default=1.0)
    ap.add_argument("--train-only", choices=["attention", "fixed"], help="train one model and exit (for parallel runs)")
    ap.add_argument("--ensemble", type=int, default=16)
    ap.add_argument("--train-seqs", type=int, default=200)
    ap.add_argument("--test-seqs", type=int, default=30)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--retrain", action="store_true")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    ckpt_dir = os.path.join(args.out, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    train_np, test_np = stack(make_dataset(args.train_seqs, seed=0)), stack(make_dataset(args.test_seqs, seed=1))
    Dtr, Dte = to_torch(train_np), to_torch(test_np)
    if args.train_only:
        get_model(args.train_only, Dtr, args, ckpt_dir)
        return
    models = {g: get_model(g, Dtr, args, ckpt_dir) for g in ("attention", "fixed")}
    amdf, fixed = models["attention"], models["fixed"]
    gt = test_np["state"]
    S, T = gt.shape[:2]
    N = amdf.N

    def avail(cam=True, jnt=True):
        a = torch.zeros(S, T, 2, dtype=torch.bool)
        a[..., 0], a[..., 1] = cam, jnt
        return a

    torch.manual_seed(1)
    res = {
        "camera encoder only (per frame)": None,
        "joint encoder only (per frame)": None,
        "dead reckoning (process model only)": run_filter(amdf, Dte, avail(False, False)),
        "α-MDF, camera only": run_filter(amdf, Dte, avail(True, False)),
        "α-MDF, joints only": run_filter(amdf, Dte, avail(False, True)),
        "fixed-gain filter (camera + joints)": run_filter(fixed, Dte, avail()),
        "α-MDF (camera + joints)": run_filter(amdf, Dte, avail()),
    }
    enc_cam, enc_jnt = encoder_only(amdf, Dte)
    est = {k: (v["mean"] if v is not None else None) for k, v in res.items()}
    est["camera encoder only (per frame)"], est["joint encoder only (per frame)"] = enc_cam, enc_jnt
    table = {k: mae(v, gt, N) for k, v in est.items()}

    # error split by sensor condition, and attention response to sensor condition
    cb, jb = test_np["cam_bad"], test_np["joint_bad"]
    valid = np.zeros((S, T), bool)
    valid[:, N:] = True
    conds = {"both clean": ~cb & ~jb, "camera occluded": cb & ~jb, "joint fault": jb & ~cb}

    def ee_err(e, m):
        return float(100 * np.linalg.norm(e[..., 2:] - gt[..., 2:], axis=-1)[m & valid].mean())

    split = {c: {k: ee_err(est[k], m) for k in ["camera encoder only (per frame)", "joint encoder only (per frame)",
                                                 "fixed-gain filter (camera + joints)", "α-MDF (camera + joints)"]}
             for c, m in conds.items()}
    w = res["α-MDF (camera + joints)"]["weights"]
    attn_resp = {c: {"prediction": float(w[..., 0][m & valid].mean()), "camera": float(w[..., 1][m & valid].mean()),
                     "joints": float(w[..., 2][m & valid].mean())} for c, m in conds.items()}

    # missing-modality stress test: camera removed for t in [60,110), joints removed for [130,180)
    miss = avail()
    miss[:, 60:110, 0] = False
    miss[:, 130:180, 1] = False
    res_ma, res_mf = run_filter(amdf, Dte, miss), run_filter(fixed, Dte, miss)
    missing = {}
    for name, (s, e) in {"camera removed (t=60-110)": (60, 110), "joints removed (t=130-180)": (130, 180)}.items():
        m = np.zeros((S, T), bool)
        m[:, s:e] = True
        missing[name] = {"α-MDF": ee_err(res_ma["mean"], m), "fixed gain": ee_err(res_mf["mean"], m),
                         "α-MDF, nothing removed": ee_err(est["α-MDF (camera + joints)"], m)}

    metrics = {"mae": table, "ee_cm_by_condition": split, "attention_by_condition": attn_resp,
               "missing_modality_ee_cm": missing, "config": vars(args)}
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    # figures
    i = int(np.argmax(cb.sum(1) + jb.sum(1)))  # a sequence with plenty of sensor trouble
    out = args.out
    sensors_figure(os.path.join(out, "sensors.png"), test_np, i)
    tracking_figure(os.path.join(out, "tracking.png"), i, gt, cb, jb, res["α-MDF (camera + joints)"],
                    res["fixed-gain filter (camera + joints)"], "α-MDF vs fixed-gain filter on a test sequence")
    tracking_figure(os.path.join(out, "missing_modality.png"), i, gt, cb, jb, res_ma, res_mf,
                    "Missing modalities at test time: camera removed t=60–110, joints removed t=130–180",
                    missing=[((60, 110), C_CAM), ((130, 180), C_JNT)])
    mae_figure(os.path.join(out, "mae.png"), table)
    attn_map_figure(os.path.join(out, "attention_map.png"), res["α-MDF (camera + joints)"]["attn"], amdf.dx)

    print("\n=== test MAE (joint deg / EE cm) ===")
    for k, v in table.items():
        print(f"  {k:40s} {v['joint_deg']:6.2f}  {v['ee_cm']:6.2f}")
    print("\n=== EE error (cm) by sensor condition ===")
    for c, d in split.items():
        print(f"  {c:16s} " + "  ".join(f"{k.split(' (')[0]}={v:.2f}" for k, v in d.items()))
    print("\n=== mean attention weight by sensor condition ===")
    for c, d in attn_resp.items():
        print(f"  {c:16s} " + "  ".join(f"{k}={v:.3f}" for k, v in d.items()))
    print("\n=== missing modality (EE cm) ===")
    for c, d in missing.items():
        print(f"  {c:28s} " + "  ".join(f"{k}={v:.2f}" for k, v in d.items()))


if __name__ == "__main__":
    main()
