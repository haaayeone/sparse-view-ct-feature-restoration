"""
make_unet_preds.py — 이미지 복원기의 임베딩을 고정 프로브에 넣어 예측을 저장한다 (원고와 같은 프로브, 재학습 없음).

compare_restorers.py 가 저장한 기준 파일 compare/preds/{tag}__ref_test.npz (slice_id, y, p_full, p_under, cos_u)의
슬라이스 순서를 그대로 쓰고, 새 임베딩으로 p_rest · cos_r 만 계산해
  compare/preds/{tag}__{name}__s{seed}_test.npz
로 저장한다. 이 형식은 기존 평가 코드가 그대로 읽는다:
  python analysis/make_mlp_preds.py --method {name} --seed {seed} --out_dir preds_{name}
  python analysis/bootstrap_study.py --pred_dir preds_{name} --B 2000 --out_dir eval_{name}     # 슬라이스 AUROC + CI (표 2 형식)
  python analysis/study_level_eval.py --pred_dir preds_{name} --B 2000 --out_dir eval_{name}    # 검사 단위, 고정 특이도 민감도
(make_mlp_preds.py 는 compare/preds 에 있는 모든 tag를 훑으므로, 이 방법이 없는 tag는 "결과 없음"으로 건너뛴다.)

실행 위치: 서버 (GPU 또는 CPU, 저장소 루트). 수 분.
Usage (서버):
  python img_restore/make_unet_preds.py configs/medsiglip_after/train_medsiglip_after_nv6.yaml \
      --feat_dir /data0/hayeon/features_img/unet_pixel_s42/medsiglip_after/feature_nv6 --name unet_pixel --seed 42
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from probe import LinearProbe        # noqa: E402
from utils import get_config         # noqa: E402


def load_embs(d, ids):
    return np.stack([np.load(Path(d) / "test" / f"{s}.npy").astype(np.float32) for s in ids])


def mean_auroc(p, y):
    return float(np.mean([roc_auc_score(y[:, j], p[:, j]) for j in range(y.shape[1])]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config", help="train yaml (tag, full_feature_dir, pooling)")
    ap.add_argument("--feat_dir", required=True, help="extract_unet_features.py 의 --output_dir")
    ap.add_argument("--name", required=True, help="방법 이름 (예: unet_pixel, unet_feature, tv)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--compare_dir", default="compare/preds")
    a = ap.parse_args()
    opt = get_config(a.config)
    tag, device = opt.tag, torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ref = np.load(Path(a.compare_dir) / f"{tag}__ref_test.npz", allow_pickle=True)
    ids, y = [str(s) for s in ref["slice_id"]], ref["y"]
    e_r = load_embs(a.feat_dir, ids)
    e_f = load_embs(opt.full_feature_dir, ids)

    probe = LinearProbe(e_r.shape[1], y.shape[1]).to(device).eval()
    probe.load_state_dict(torch.load(f"weights/linprobe_{tag}_{getattr(opt, 'pooling', 'none')}.best.pt",
                                     map_location=device, weights_only=True))
    with torch.no_grad():
        prob = lambda e: torch.sigmoid(torch.cat(probe(torch.from_numpy(e).to(device)), dim=1)).cpu().numpy()
        p_rest, p_full_chk = prob(e_r), prob(e_f)
    cos_r = (e_r * e_f).sum(1) / (np.linalg.norm(e_r, axis=1) * np.linalg.norm(e_f, axis=1) + 1e-12)

    out = Path(a.compare_dir) / f"{tag}__{a.name}__s{a.seed}_test.npz"
    np.savez_compressed(out, p_rest=p_rest.astype(np.float32), cos_r=cos_r.astype(np.float32))
    au_f, au_u, au_r = mean_auroc(ref["p_full"], y), mean_auroc(ref["p_under"], y), mean_auroc(p_rest, y)
    print(f"{tag}  {a.name} s{a.seed}:  AUROC E_f={au_f:.4f}  E_u={au_u:.4f}  E_r={au_r:.4f}  "
          f"R={(au_r - au_u) / (au_f - au_u) * 100:.1f}%  cos_r={cos_r.mean():.4f}  → {out}")
    d = float(np.abs(p_full_chk - ref["p_full"]).max())
    print(f"  확인: 이 스크립트로 다시 계산한 E_f 확률과 기준 파일의 차이 최대 {d:.2e}"
          + ("  (OK)" if d < 1e-3 else "  !! 프로브나 임베딩 경로가 원고와 다름 — 결과를 쓰지 말 것"))


if __name__ == "__main__":
    main()
