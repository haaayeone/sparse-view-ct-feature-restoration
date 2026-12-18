"""보충자료용 예시 그림: 같은 슬라이스에서 FBP | TV | U-Net(픽셀) | U-Net(임베딩) | 360 view, 아래에 확대 비교.

show_restored.py 와 같은 지표·표시 방식(원형 FOV, brain window 40/80 HU, 기준은 360-view FBP)을 쓴다.
두 체크포인트를 같은 슬라이스에 적용해, 임베딩 손실 U-Net의 격자 무늬를 픽셀 손실 U-Net·기준과 나란히 보인다.

사용:
  python img_restore/fair_compare/fig_examples.py
  python img_restore/fair_compare/fig_examples.py --slices 2968 4452 7473 --zoom_slice 2968 --zoom 80 176 80 176
출력: img_restore/preview/figS_examples_nv6.png (300 dpi, 폭 183 mm)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent          # img_restore/fair_compare
IMG = HERE.parent                               # img_restore
sys.path.insert(0, str(IMG)); sys.path.insert(0, str(IMG.parent))
from make_pairs import SCALE                    # noqa: E402
from unet import ArtifactUNet                   # noqa: E402
from tv_tune import circle_mask, tv             # noqa: E402
from show_restored import to_view, metric, run_unet   # noqa: E402


def load(path, dev):
    ck = torch.load(path, map_location="cpu")
    net = ArtifactUNet().to(dev).eval()
    net.load_state_dict(ck["model"])
    return net, ck.get("epoch")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--views", type=int, default=6)
    ap.add_argument("--slices", type=int, nargs="+", default=[2968, 4452, 7473], help="val 슬라이스 번호")
    ap.add_argument("--zoom_slice", type=int, default=2968)
    ap.add_argument("--zoom", type=int, nargs=4, default=[80, 176, 80, 176], help="확대 영역 r0 r1 c0 c1 (픽셀)")
    ap.add_argument("--pixel_ckpt", default=str(IMG / "runs" / "unet_pixel_nv{v}_s42" / "best.pt"))
    ap.add_argument("--feature_ckpt", default=str(IMG / "runs" / "unet_feature_medsiglip_after_nv{v}_s42_init_lp1" / "best.pt"))
    ap.add_argument("--pairs_dir", default="/data0/hayeon/img_pairs")
    ap.add_argument("--tv_weights", default=str(IMG / "tv" / "tv_weights.json"))
    ap.add_argument("--split", default="val")
    ap.add_argument("--out", default=str(IMG / "preview" / "figS_examples_nv{v}.png"))
    a = ap.parse_args()
    v = a.views
    assert a.zoom_slice in a.slices, "--zoom_slice 는 --slices 중 하나여야 함"

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    p = Path(a.pairs_dir)
    ref = np.load(p / f"{a.split}_ref360.u16.npy", mmap_mode="r")
    x = np.load(p / f"{a.split}_nv{v}.u16.npy", mmap_mode="r")
    m = circle_mask(ref.shape[-1])
    w = json.load(open(a.tv_weights))[str(v)]["weight"]

    xs = np.stack([x[i] for i in a.slices]).astype(np.float32) / SCALE
    ys = np.stack([ref[i] for i in a.slices]).astype(np.float32) / SCALE
    net_p, ep_p = load(a.pixel_ckpt.format(v=v), dev)
    net_f, ep_f = load(a.feature_ckpt.format(v=v), dev)
    rp = run_unet(net_p, xs, dev)
    rf = run_unet(net_f, xs, dev)
    print(f"pixel-loss U-Net epoch {ep_p}, embedding-loss U-Net epoch {ep_f}, TV weight {w}")

    cols = [f"FBP\n{v} views", "TV\n(Chambolle)", "U-Net\npixel loss", "U-Net\nembedding loss", "Reference\n360 views"]
    plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5})
    n = len(a.slices)
    fig = plt.figure(figsize=(7.2, 1.55 * n + 1.75))
    gs = fig.add_gridspec(n + 1, 5, height_ratios=[1] * n + [1.12], hspace=0.32, wspace=0.04)

    zr0, zr1, zc0, zc1 = a.zoom
    zk = a.slices.index(a.zoom_slice)
    for k in range(n):
        g = to_view(ys[k], m)
        imgs = [xs[k], tv(xs[k], w), rp[k], rf[k]]
        for j in range(5):
            ax = fig.add_subplot(gs[k, j])
            if j < 4:
                ax.imshow(to_view(imgs[j], m), cmap="gray", vmin=0, vmax=1)
                s, pn = metric(g, imgs[j], m)
                ax.set_xlabel(f"{pn:.1f} dB / {s:.3f}", fontsize=7, labelpad=2)
            else:
                ax.imshow(g, cmap="gray", vmin=0, vmax=1)
            if k == zk and j in (2, 3, 4):
                ax.add_patch(Rectangle((zc0, zr0), zc1 - zc0, zr1 - zr0, fill=False, ec="#E8B517", lw=0.8))
            ax.set_xticks([]); ax.set_yticks([])
            if k == 0:
                ax.set_title(cols[j], pad=3)
            if j == 0:
                ax.set_ylabel(f"slice {a.slices[k]}", fontsize=7)

    # 확대 비교: 픽셀 손실 | 임베딩 손실 | 기준 (같은 영역)
    g = to_view(ys[zk], m)
    zooms = [(to_view(rp[zk], m), "U-Net, pixel loss (enlarged)"),
             (to_view(rf[zk], m), "U-Net, embedding loss (enlarged)"),
             (g, "Reference (enlarged)")]
    sub = gs[n, :].subgridspec(1, 3, wspace=0.04)
    for j, (im, t) in enumerate(zooms):
        ax = fig.add_subplot(sub[0, j])
        ax.imshow(im[zr0:zr1, zc0:zc1], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(t, pad=3)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#E8B517"); sp.set_linewidth(0.8)

    out = Path(a.out.format(v=v)); out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    main()
