"""U-Net 복원 영상을 눈으로 확인하고, PSNR·SSIM을 함께 낸다.

그림: 한 줄에 FBP | (TV) | U-Net | 360 view | |U-Net-360| , 각 칸 아래에 그 슬라이스의 PSNR/SSIM
수치: val 슬라이스 N장에서 FBP·(TV)·U-Net의 평균 PSNR/SSIM (CSV + 화면 출력)

지표 정의는 tv_tune.py, analysis/fig_views_psnr.py 와 같음:
  원형 FOV 밖을 0, brain window(40/80 HU)로 [0,1], 기준은 같은 슬라이스의 360-view FBP, data_range 1,
  brain window 안 조직 비율이 min_tissue(0.05) 미만인 슬라이스는 제외.
  (train_unet.py 로그의 PSNR은 proxy 전 범위 MSE라 이 값과 다름)

TV 칸은 img_restore/tv/tv_weights.json 이 있을 때만 그림.

사용:
  python img_restore/show_restored.py --views 6 23 90 --n 8 --n_metric 1000
출력: img_restore/preview/unet_pixel_nv{V}.png, img_restore/preview/metrics.csv
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from make_pairs import SCALE                                   # noqa: E402
from unet import ArtifactUNet                                  # noqa: E402
from tv_tune import circle_mask, brain, tv                     # noqa: E402


def to_view(x, m):
    return brain(np.where(m, x, 0.0))


def metric(gt_v, r, m):
    rv = to_view(r, m)
    return ssim(gt_v, rv, data_range=1.0), psnr(gt_v, rv, data_range=1.0)


def run_unet(net, xs, dev, bs=32):
    out = []
    with torch.no_grad():
        for s in range(0, len(xs), bs):
            t = torch.from_numpy(xs[s:s + bs])[:, None].to(dev)
            out.append(net(t).clamp_min(0)[:, 0].float().cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--views", type=int, nargs="+", default=[6, 23, 90])
    ap.add_argument("--n", type=int, default=8, help="그림에 넣을 slice 수")
    ap.add_argument("--n_metric", type=int, default=1000, help="평균 PSNR/SSIM을 낼 val slice 수 (0이면 생략)")
    ap.add_argument("--min_tissue", type=float, default=0.05)
    ap.add_argument("--pairs_dir", default="/data0/hayeon/img_pairs")
    ap.add_argument("--run_fmt", default=str(HERE / "runs" / "unet_pixel_nv{v}_s42" / "best.pt"))
    ap.add_argument("--tv_weights", default=str(HERE / "tv" / "tv_weights.json"))
    ap.add_argument("--out_dir", default=str(HERE / "preview"))
    ap.add_argument("--split", default="val")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    p = Path(a.pairs_dir)
    ref = np.load(p / f"{a.split}_ref360.u16.npy", mmap_mode="r")
    m = circle_mask(ref.shape[-1])
    tvw = json.load(open(a.tv_weights)) if Path(a.tv_weights).exists() else {}

    def tissue_ok(i):
        g = to_view(ref[i].astype(np.float32) / SCALE, m)
        return ((g > 0) & (g < 1) & m).sum() / m.sum() >= a.min_tissue

    # 그림용: 조직이 충분한 slice 중 고르게 n장 (모든 view에서 같은 slice)
    cand = np.linspace(0, len(ref) - 1, 400).astype(int)
    good = np.array([i for i in cand if tissue_ok(i)])
    fig_idx = good[np.linspace(0, len(good) - 1, a.n).astype(int)]
    # 수치용: 고르게 n_metric장 뽑아 조직 기준으로 거름
    met_idx = np.array([i for i in np.linspace(0, len(ref) - 1, a.n_metric).astype(int) if tissue_ok(i)]) if a.n_metric else []

    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for v in a.views:
        ck = torch.load(a.run_fmt.format(v=v), map_location="cpu")
        net = ArtifactUNet().to(dev).eval(); net.load_state_dict(ck["model"])
        x = np.load(p / f"{a.split}_nv{v}.u16.npy", mmap_mode="r")
        w = tvw.get(str(v), {}).get("weight")

        # ---- 평균 지표
        if len(met_idx):
            xs = np.stack([x[i] for i in met_idx]).astype(np.float32) / SCALE
            ys = np.stack([ref[i] for i in met_idx]).astype(np.float32) / SCALE
            rs = run_unet(net, xs, dev)
            acc = {"FBP": [], "U-Net": []}
            if w:
                acc["TV"] = []
            for k in range(len(xs)):
                g = to_view(ys[k], m)
                acc["FBP"].append(metric(g, xs[k], m))
                acc["U-Net"].append(metric(g, rs[k], m))
                if w:
                    acc["TV"].append(metric(g, tv(xs[k], w), m))
            for name, vals in acc.items():
                s = np.array(vals)
                rows.append({"views": v, "method": name, "n": len(s),
                             "ssim": round(float(s[:, 0].mean()), 4), "ssim_sd": round(float(s[:, 0].std()), 4),
                             "psnr": round(float(s[:, 1].mean()), 2), "psnr_sd": round(float(s[:, 1].std()), 2)})
                print(f"nv{v:<3d} {name:6s} n={len(s):4d}  SSIM {s[:, 0].mean():.4f}  PSNR {s[:, 1].mean():.2f} dB")

        # ---- 그림
        xs = np.stack([x[i] for i in fig_idx]).astype(np.float32) / SCALE
        ys = np.stack([ref[i] for i in fig_idx]).astype(np.float32) / SCALE
        rs = run_unet(net, xs, dev)
        cols = [f"FBP {v} view"] + ([f"TV (w={w:.3g})"] if w else []) + ["U-Net (pixel)", "360 view", "|U-Net - 360|"]
        fig, ax = plt.subplots(a.n, len(cols), figsize=(2.1 * len(cols), 2.25 * a.n))
        for k in range(a.n):
            g = to_view(ys[k], m)
            imgs = [xs[k]] + ([tv(xs[k], w)] if w else []) + [rs[k]]
            for j, im in enumerate(imgs):
                ax[k, j].imshow(to_view(im, m), cmap="gray", vmin=0, vmax=1)
                s, pn = metric(g, im, m)
                ax[k, j].set_xlabel(f"{pn:.1f} dB / {s:.3f}", fontsize=7)
            ax[k, len(imgs)].imshow(g, cmap="gray", vmin=0, vmax=1)
            ax[k, len(imgs) + 1].imshow(np.abs(to_view(rs[k], m) - g), cmap="magma", vmin=0, vmax=0.5)
            for j in range(len(cols)):
                ax[k, j].set_xticks([]); ax[k, j].set_yticks([])
            ax[k, 0].set_ylabel(f"slice {fig_idx[k]}", fontsize=7)
        for j, t in enumerate(cols):
            ax[0, j].set_title(t, fontsize=9)
        fig.suptitle(f"{v} view, best epoch {ck.get('epoch')}, brain window 40/80, under each panel: PSNR / SSIM vs 360 view",
                     fontsize=9)
        fig.tight_layout()
        f = out / f"unet_pixel_nv{v}.png"; fig.savefig(f, dpi=130); plt.close(fig)
        print("saved", f)

    if rows:
        with open(out / "metrics.csv", "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
        print("saved", out / "metrics.csv")


if __name__ == "__main__":
    main()
