"""
paired_bootstrap.py — 복원 방법끼리 같은 테스트 study 표본에서 AUROC를 비교한다. (재투고용 새 코드)

무엇을 하나
  - 테스트 study를 복원추출(B회)하고, 그 같은 표본을 모든 방법에 적용(paired)해 6개 라벨 평균 AUROC를 낸다.
  - 방법별 AUROC 95% CI, 손실 회복률 R, 그리고 방법 쌍마다 차이 Δ = A − B 의 95% CI와 p를 낸다.
  - AUROC·CI·p 계산은 원고 Table 2와 같은 함수(analysis/bootstrap_study.py 의 weighted_auc, ci, p_two_sided)를
    import 해서 쓴다. 기존 파일은 수정하지 않는다. p는 원고와 같이 z 기준(p_z), percentile p도 함께 저장.

비교 대상 (파일이 없으면 그 방법은 건너뜀)
  none        보정 없음 (E_u)                          compare/preds/{tag}__ref_test.npz 의 p_under
  g           제출본 g, 전체 train                      compare/preds/{tag}__mlp__s42_test.npz
  g_3k        g, U-Net과 같은 3,000 study               compare_fair/preds/{tag}_unet3k__mlp__s42_test.npz
  unet_pixel  U-Net 픽셀 손실 (A)                       compare/preds/{tag}__unet_pixel__s42_test.npz
  tv          TV 후처리                                 compare/preds/{tag}__tv__s0_test.npz
  hybrid      U-Net → g(제출본)                         compare_fair/preds/{tag}__hybrid__s42_test.npz
  hybrid_3k   U-Net → g_3k                              compare_fair/preds/{tag}__hybrid_3k__s42_test.npz
  unet_feature U-Net feature 손실 (B)                   compare/preds/{tag}__unet_feature__s42_test.npz
  ref360      360 view 기준 (E_f)                       ref 파일의 p_full
  --extra name=경로템플릿 로 추가 가능 (예: --extra "hybrid=compare/preds/{tag}__hybrid__s42_test.npz")

출력 (--out_dir, 기본 fair_eval/; 기존 결과 폴더와 별개)
  fair_auroc.csv   tag, views, method, auroc, ci_lo, ci_hi, R_pct, R_lo, R_hi
  fair_pairs.csv   tag, views, a, b, diff(a−b), ci_lo, ci_hi, se, p_z, p_perc
  화면에도 view별 표와 주요 쌍(g−unet_pixel, g_3k−unet_pixel, g−g_3k 등)을 출력

실행 위치: 서버 또는 로컬, CPU만. tag당 B=2000에서 수 분.
Usage:
  python img_restore/fair_compare/paired_bootstrap.py --views 6 23 90 --B 2000
  python img_restore/fair_compare/paired_bootstrap.py --views 6 --B 200        # 빠른 확인
"""
import argparse
import csv
import itertools
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis"))
from bootstrap_study import weighted_auc, ci, p_two_sided   # noqa: E402  (원고와 같은 정의)

METHODS = {
    "g": "compare/preds/{tag}__mlp__s42_test.npz",
    "g_3k": "compare_fair/preds/{tag}_unet3k__mlp__s42_test.npz",
    "unet_pixel": "compare/preds/{tag}__unet_pixel__s42_test.npz",
    "tv": "compare/preds/{tag}__tv__s0_test.npz",
    "hybrid": "compare_fair/preds/{tag}__hybrid__s42_test.npz",
    "hybrid_3k": "compare_fair/preds/{tag}__hybrid_3k__s42_test.npz",
    "unet_feature": "compare/preds/{tag}__unet_feature__s42_test.npz",
}
# 화면에 먼저 보여줄 쌍 (a − b)
KEY_PAIRS = [("g", "unet_pixel"), ("g_3k", "unet_pixel"), ("g", "g_3k"), ("unet_pixel", "tv"), ("g_3k", "tv"),
             ("g", "none"), ("unet_pixel", "none"),
             ("hybrid", "g"), ("hybrid", "unet_pixel"), ("g", "unet_feature"), ("unet_feature", "unet_pixel")]


def load_tag(tag, methods, root):
    ref = np.load(root / f"compare/preds/{tag}__ref_test.npz", allow_pickle=True)
    y = ref["y"].astype(bool)
    n = len(y)
    probs = {"none": ref["p_under"].astype(np.float64)}
    for name, tmpl in methods.items():
        p = root / tmpl.format(tag=tag)
        if not p.exists():
            print(f"  [{tag}] {name}: 파일 없음 → 건너뜀 ({p.relative_to(root)})")
            continue
        d = np.load(p, allow_pickle=True)
        if len(d["p_rest"]) != n:
            raise SystemExit(f"{p}: slice 수 {len(d['p_rest'])} ≠ 기준 {n}")
        probs[name] = d["p_rest"].astype(np.float64)
    probs["ref360"] = ref["p_full"].astype(np.float64)
    _, sidx = np.unique(ref["study_id"].astype(str), return_inverse=True)
    return y, probs, sidx


def boot(y, probs, sidx, B, seed, chunk):
    S, L = sidx.max() + 1, y.shape[1]
    rng = np.random.default_rng(seed)
    auc = {k: np.empty((B, L)) for k in probs}
    for b0 in range(0, B, chunk):
        b1 = min(B, b0 + chunk)
        counts = np.stack([np.bincount(rng.integers(0, S, S), minlength=S) for _ in range(b1 - b0)])
        W = counts[:, sidx].astype(np.float64)
        for k, p in probs.items():
            for c in range(L):
                auc[k][b0:b1, c] = weighted_auc(p[:, c], y[:, c], W)
    ones = np.ones((1, len(sidx)))
    point = {k: float(np.mean([weighted_auc(p[:, c], y[:, c], ones)[0] for c in range(L)])) for k, p in probs.items()}
    mean_b = {k: np.nanmean(v, axis=1) for k, v in auc.items()}          # 라벨 평균 (B,)
    return point, mean_b


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--encoder_tag", default="medsiglip_after_r360")
    ap.add_argument("--views", nargs="+", type=int, default=[6, 23, 90])
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0, help="모든 view·방법에 같은 seed → 같은 study 표본")
    ap.add_argument("--chunk", type=int, default=50)
    ap.add_argument("--extra", nargs="*", default=[], help="name=경로템플릿 ({tag} 포함)")
    ap.add_argument("--out_dir", default="fair_eval")
    a = ap.parse_args()

    methods = dict(METHODS)
    for e in a.extra:
        k, v = e.split("=", 1)
        methods[k] = v
    out = ROOT / a.out_dir
    out.mkdir(parents=True, exist_ok=True)
    rows_a, rows_p = [], []

    for v in a.views:
        tag = f"{a.encoder_tag}_nv{v}"
        y, probs, sidx = load_tag(tag, methods, ROOT)
        print(f"\n==== {tag}: {len(sidx):,} slices, {sidx.max() + 1:,} studies, 방법 {list(probs)}  (B={a.B})")
        point, mb = boot(y, probs, sidx, a.B, a.seed, a.chunk)

        gap_b = mb["ref360"] - mb["none"]
        print(f"  {'method':<11} {'AUROC':>7}  {'95% CI':^17}  {'R%':>6}")
        for k in probs:
            lo, hi = ci(mb[k])
            r = 100 * (point[k] - point["none"]) / (point["ref360"] - point["none"])
            rb = 100 * (mb[k] - mb["none"]) / gap_b
            rlo, rhi = ci(rb)
            rows_a.append(dict(tag=tag, views=v, method=k, auroc=round(point[k], 4), ci_lo=round(lo, 4),
                               ci_hi=round(hi, 4), R_pct=round(r, 1), R_lo=round(rlo, 1), R_hi=round(rhi, 1)))
            print(f"  {k:<11} {point[k]:.4f}  [{lo:.4f}, {hi:.4f}]  {r:6.1f}")

        names = [k for k in probs if k not in ("ref360",)]
        pairs = [p for p in KEY_PAIRS if p[0] in probs and p[1] in probs]
        pairs += [p for p in itertools.combinations(names, 2) if p not in pairs and p[::-1] not in pairs]
        print(f"  {'a − b':<24} {'Δ':>8}  {'95% CI':^19}  {'p_z':>8}")
        for i, (x, z) in enumerate(pairs):
            d_point, d_boot = point[x] - point[z], mb[x] - mb[z]
            lo, hi = ci(d_boot)
            se, p_z, p_perc = p_two_sided(d_point, d_boot)
            rows_p.append(dict(tag=tag, views=v, a=x, b=z, diff=round(d_point, 4), ci_lo=round(lo, 4),
                               ci_hi=round(hi, 4), se=round(se, 5), p_z=f"{p_z:.3g}", p_perc=f"{p_perc:.3g}"))
            if i < len([p for p in KEY_PAIRS if p[0] in probs and p[1] in probs]):
                print(f"  {x + ' − ' + z:<24} {d_point:+.4f}  [{lo:+.4f}, {hi:+.4f}]  {p_z:8.2g}")

    for name, rows in (("fair_auroc.csv", rows_a), ("fair_pairs.csv", rows_p)):
        with open(out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"saved {out / name}")


if __name__ == "__main__":
    main()
