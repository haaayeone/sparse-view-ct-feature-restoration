"""
apply_g_hybrid.py — 하이브리드(U-Net → 인코더 → g)를 평가한다. (재투고용 새 코드, 2026-12-11)

U-Net으로 복원한 영상의 임베딩(extract_unet_features.py 출력)에, 이미 학습된 g를 그대로 한 번 더 적용하고
고정 프로브로 예측을 저장한다. 학습은 없다.
  ※ g는 FBP 영상의 임베딩(E_u)으로 학습된 것이라, U-Net 임베딩은 g가 본 적 없는 입력이다.
     이 결과가 좋으면 "두 보정이 겹치지 않는다"는 근거가 되고, 나쁘면 U-Net 임베딩으로 g를 다시 학습하는
     하이브리드(학습 임베딩 추출 필요, 비용 큼)를 검토한다.

입력
  --feat_dir   U-Net 임베딩 폴더 (…/feature_nv{V}, test/ 아래 {slice_id}.npy)
  --g_weights  g 가중치. 기본: 제출본 g  compare/weights/{tag}__mlp__s42.pt
               같은 데이터 g:  compare_fair/weights/{tag}_unet3k__mlp__s42.pt  (train_g_matched.py --save_weights)
출력 (기존 compare/ 와 분리)
  compare_fair/preds/{tag}__{name}__s{seed}_test.npz   p_rest, cos_r  (paired_bootstrap.py 가 읽음)

실행 위치: 서버, 저장소 루트. 수 분.
Usage:
  python img_restore/fair_compare/apply_g_hybrid.py configs/medsiglip_after/train_medsiglip_after_nv6.yaml \
      --feat_dir /data0/hayeon/features_img/unet_pixel_s42/medsiglip_after/feature_nv6 --name hybrid
  # 같은 데이터로 학습한 g를 쓰는 경우
  python img_restore/fair_compare/apply_g_hybrid.py configs/medsiglip_after/train_medsiglip_after_nv6.yaml \
      --feat_dir ... --g_weights compare_fair/weights/medsiglip_after_r360_nv6_unet3k__mlp__s42.pt --name hybrid_3k
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
from probe import LinearProbe              # noqa: E402
from train_baselines import ResidualMLP    # noqa: E402  (제출본 g와 같은 클래스)
from utils import get_config               # noqa: E402


def mean_auroc(p, y):
    return float(np.mean([roc_auc_score(y[:, j], p[:, j]) for j in range(y.shape[1])]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--feat_dir", required=True)
    ap.add_argument("--g_weights", default=None)
    ap.add_argument("--name", default="hybrid")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ref_dir", default="compare/preds")
    ap.add_argument("--out_dir", default="compare_fair/preds")
    a = ap.parse_args()
    opt = get_config(a.config)
    tag, pooling = opt.tag, getattr(opt, "pooling", "none")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gw = a.g_weights or f"compare/weights/{tag}__mlp__s42.pt"

    ref = np.load(Path(a.ref_dir) / f"{tag}__ref_test.npz", allow_pickle=True)
    ids, y = [str(s) for s in ref["slice_id"]], ref["y"]
    load = lambda d: np.stack([np.load(Path(d) / "test" / f"{s}.npy").astype(np.float32) for s in ids])
    e_unet, e_f = load(a.feat_dir), load(opt.full_feature_dir)
    D = e_unet.shape[1]

    g = ResidualMLP(D, int(getattr(opt, "diffusion_hidden", 1024)), int(getattr(opt, "diffusion_depth", 4)))
    g.load_state_dict({k: v.float() for k, v in torch.load(gw, map_location="cpu").items()})
    g.to(device).eval()
    probe = LinearProbe(D, y.shape[1]).to(device).eval()
    probe.load_state_dict(torch.load(f"weights/linprobe_{tag}_{pooling}.best.pt", map_location=device,
                                     weights_only=True))
    with torch.no_grad():
        e_h = torch.cat([g(torch.from_numpy(e_unet[i:i + 8192]).to(device)).cpu()
                         for i in range(0, len(e_unet), 8192)]).numpy()
        prob = lambda e: torch.sigmoid(torch.cat(probe(torch.from_numpy(e).to(device)), dim=1)).cpu().numpy()
        p_h, p_unet = prob(e_h), prob(e_unet)
    cos = lambda x: (x * e_f).sum(1) / (np.linalg.norm(x, axis=1) * np.linalg.norm(e_f, axis=1) + 1e-12)

    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    f = out / f"{tag}__{a.name}__s{a.seed}_test.npz"
    np.savez_compressed(f, p_rest=p_h.astype(np.float32), cos_r=cos(e_h).astype(np.float32))
    au_f, au_u = mean_auroc(ref["p_full"], y), mean_auroc(ref["p_under"], y)
    au_n, au_h = mean_auroc(p_unet, y), mean_auroc(p_h, y)
    print(f"{tag}  g={gw}")
    print(f"  AUROC  E_f={au_f:.4f}  E_u={au_u:.4f}  U-Net={au_n:.4f}  U-Net→g={au_h:.4f}  "
          f"(Δ {au_h - au_n:+.4f})  R={(au_h - au_u) / (au_f - au_u) * 100:.1f}%  "
          f"cos  U-Net={cos(e_unet).mean():.4f} → {cos(e_h).mean():.4f}  → {f}")


if __name__ == "__main__":
    main()
