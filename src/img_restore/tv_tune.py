"""
tv_tune.py — TV(total variation) 후처리 기준선의 가중치를 view 수마다 고른다.

비교군의 정의는 Thalhammer et al. (2024, Sec. 2.4)을 따른다: sparse-view FBP 영상에 Chambolle의 등방성 TV
잡음 제거(scikit-image denoise_tv_chambolle)를 적용하고, 가중치는 view 수마다 U-Net 학습 영상 일부에서
SSIM이 최대가 되도록 고른다 (그 논문은 PSNR로 고르면 영상이 눈에 띄게 뭉개졌다고 보고).
  ※ 사이노그램 데이터 항이 있는 반복 재구성(TV 정규화 재구성)이 아니라 영상 후처리다. 원고에도 그렇게 적을 것.
  ※ 원 논문은 0.001–1.000을 0.001 간격으로 훑었다. 여기서는 로그 간격 격자(기본 25개) 뒤 최댓값 주변을
     한 번 더 촘촘히 본다. 원 논문의 SSIM은 영상 전체, 여기서는 원고 Fig. 2·S1과 같게 brain window·원형 FOV 안.

지표 (analysis/fig_views_psnr.py 와 같은 정의): 원형 FOV 밖을 0으로, brain window(40/80 HU)로 [0,1] 변환,
PSNR·SSIM(data_range 1). 기준 영상은 같은 슬라이스의 360-view FBP (U-Net의 학습 표적과 같음).
윈도우 안 조직이 거의 없는 슬라이스는 뺀다.

입력: make_pairs.py 의 영상 쌍 (--pairs_dir). 학습은 없다. CPU만 사용.
출력: {out_dir}/tv_weights.json  {"6": {"weight": w, "ssim": .., "psnr": .., "ssim_fbp": .., "psnr_fbp": ..}, ...}
      {out_dir}/tv_tune_nv{V}.csv  (가중치별 평균 SSIM·PSNR)
고른 가중치는 extract_unet_features.py --tv_weights img_restore/tv/tv_weights.json 으로 쓴다.

실행 위치: 서버 (저장소 루트). 1,000장 × 가중치 약 35개 × view 3개 → 워커 32개로 수 분–수십 분 (측정 전).
Usage (서버):
  conda activate hayeon
  cd ~/hayeon/ich_cf_clean
  python img_restore/tv_tune.py --views 6 23 90 --n 1000 --workers 32
"""
import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_pairs import SCALE   # noqa: E402

HU_MIN, HU_RANGE = -1024.0, 3072.0
_X = _Y = None


def circle_mask(n):
    yy, xx = np.mgrid[:n, :n]
    c = (n - 1) / 2.0
    return ((yy - c) ** 2 + (xx - c) ** 2) <= (n / 2.0) ** 2


def brain(x, level=40.0, width=80.0):
    lo, hi = (level - width / 2 - HU_MIN) / HU_RANGE, (level + width / 2 - HU_MIN) / HU_RANGE
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0)


def tv(x, weight):
    """extract_unet_features.py 가 쓰는 것과 같은 연산. 입력·출력 모두 proxy 스케일, 음수만 clip."""
    from skimage.restoration import denoise_tv_chambolle
    return np.clip(denoise_tv_chambolle(x.astype(np.float32), weight=weight), 0.0, None).astype(np.float32)


def _init(xp, yp):
    global _X, _Y
    _X, _Y = np.load(xp, mmap_mode="r"), np.load(yp, mmap_mode="r")


def _one(task):
    i, weights, min_tissue = task
    from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim
    x, y = _X[i].astype(np.float32) / SCALE, _Y[i].astype(np.float32) / SCALE
    m = circle_mask(x.shape[0])
    gt = brain(np.where(m, y, 0.0))
    if ((gt > 0) & (gt < 1) & m).sum() / m.sum() < min_tissue:
        return None
    out = []
    for w in weights:
        r = brain(np.where(m, x if w == 0 else tv(x, w), 0.0))
        out.append((ssim(gt, r, data_range=1.0), psnr(gt, r, data_range=1.0)))
    return out


def sweep(pool, idx, weights, min_tissue):
    res = [r for r in pool.map(_one, [(int(i), weights, min_tissue) for i in idx], chunksize=8) if r is not None]
    a = np.array(res)                                   # (n_used, n_weights, 2)
    return a.mean(0), len(res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs_dir", default="/data0/hayeon/img_pairs")
    ap.add_argument("--views", nargs="+", type=int, default=[6, 23, 90])
    ap.add_argument("--n", type=int, default=1000, help="가중치를 고르는 데 쓸 train 슬라이스 수 (고르게 추출)")
    ap.add_argument("--n_grid", type=int, default=25, help="1차 로그 격자 개수 (0.001–1)")
    ap.add_argument("--w_max", type=float, default=1.0, help="1차 격자의 최댓값 (기본 1). 최대가 격자 끝에서 나오면 키워서 다시 실행 (예: 6 view는 --w_max 10)")
    ap.add_argument("--min_tissue", type=float, default=0.05, help="brain window 안 조직 비율이 이보다 작으면 제외 (fig_views_psnr.py 의 기본값과 맞출 것)")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--out_dir", default="img_restore/tv")
    a = ap.parse_args()
    p, out = Path(a.pairs_dir), Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    yp = p / "train_ref360.u16.npy"
    N = np.load(yp, mmap_mode="r").shape[0]
    idx = np.linspace(0, N - 1, min(a.n, N)).astype(int)
    best_path = out / "tv_weights.json"
    best = json.load(open(best_path)) if best_path.exists() else {}
    for v in a.views:
        xp = p / f"train_nv{v}.u16.npy"
        with ProcessPoolExecutor(max_workers=a.workers, initializer=_init, initargs=(str(xp), str(yp))) as pool:
            grid = [0.0] + list(np.round(np.logspace(-3, np.log10(a.w_max), a.n_grid), 5))
            m1, n_used = sweep(pool, idx, grid, a.min_tissue)
            k = int(np.argmax(m1[1:, 0])) + 1                            # 0(TV 없음)은 후보에서 제외
            lo, hi = grid[max(k - 1, 1)], grid[min(k + 1, len(grid) - 1)]
            fine = list(np.round(np.linspace(lo, hi, 11), 5))
            m2, _ = sweep(pool, idx, fine, a.min_tissue)
        rows = sorted(set(zip(grid + fine, map(tuple, np.vstack([m1, m2]).round(5).tolist()))))
        with open(out / f"tv_tune_nv{v}.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["weight", "ssim", "psnr"])
            w.writerows([wt, s, q] for wt, (s, q) in rows)
        cand = [(s, wt, q) for wt, (s, q) in rows if wt > 0]
        s_best, w_best, q_best = max(cand)
        best[str(v)] = {"weight": float(w_best), "ssim": float(s_best), "psnr": float(q_best),
                        "ssim_fbp": float(m1[0, 0]), "psnr_fbp": float(m1[0, 1]), "n_used": n_used}
        edge = "  !! 격자의 끝에서 최대 — 범위를 넓혀 다시 볼 것" if w_best in (grid[1], grid[-1]) else ""
        print(f"nv{v}: weight={w_best:g}  SSIM {m1[0, 0]:.4f} → {s_best:.4f}  PSNR {m1[0, 1]:.2f} → {q_best:.2f} dB  (n={n_used}){edge}")
        json.dump(best, open(best_path, "w"), indent=1)
    print(f"→ {best_path}")


if __name__ == "__main__":
    main()
