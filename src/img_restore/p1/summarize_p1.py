"""
summarize_p1.py — run_p1.sh compare 가 만든 fair_eval_p1/fair_auroc.csv · fair_pairs.csv 에서 P1 질문에 필요한 줄만 뽑아 보여 준다.
계산은 하지 않는다 (AUROC·CI·p는 paired_bootstrap.py 가 원고와 같은 함수로 낸 값). seed 평균과 표준편차만 여기서 낸다.

Usage: python img_restore/p1/summarize_p1.py --dir fair_eval_p1 --offset 15
"""
import argparse
import csv
import statistics as st
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="fair_eval_p1")
    ap.add_argument("--offset", type=int, default=15)
    a = ap.parse_args()
    d = Path(a.dir)
    au = {r["method"]: r for r in csv.DictReader(open(d / "fair_auroc.csv", encoding="utf-8"))}
    pairs = {(r["a"], r["b"]): r for r in csv.DictReader(open(d / "fair_pairs.csv", encoding="utf-8"))}

    def pair(x, y):
        """x − y 의 (Δ, lo, hi, p) — 파일에 y − x 로 들어 있으면 부호를 뒤집는다."""
        if (x, y) in pairs:
            r = pairs[(x, y)]
            return float(r["diff"]), float(r["ci_lo"]), float(r["ci_hi"]), r["p_z"]
        if (y, x) in pairs:
            r = pairs[(y, x)]
            return -float(r["diff"]), -float(r["ci_hi"]), -float(r["ci_lo"]), r["p_z"]
        return None

    def show(x, y, note=""):
        p = pair(x, y)
        if p is None:
            print(f"  {x + ' − ' + y:<32} (결과 없음)")
        else:
            print(f"  {x + ' − ' + y:<32} {p[0]:+.4f}  [{p[1]:+.4f}, {p[2]:+.4f}]  p={p[3]:<9} {note}")

    print("\n== AUROC (6개 라벨 평균, test 3,262 study) ==")
    for m, r in au.items():
        print(f"  {m:<16} {float(r['auroc']):.4f}  [{float(r['ci_lo']):.4f}, {float(r['ci_hi']):.4f}]  R={r['R_pct']}%")

    print("\n== 1) seed 반복: 차이가 seed 차이보다 큰가 ==")
    groups = {"U-Net 픽셀 손실": ["unet_pixel", "unet_pixel_s43", "unet_pixel_s44"],
              "g_3k (같은 3,000 study)": ["g_3k", "g_3k_s43", "g_3k_s44"]}
    means = {}
    for name, ms in groups.items():
        vals = [float(au[m]["auroc"]) for m in ms if m in au]
        if not vals:
            print(f"  {name}: 결과 없음"); continue
        means[name] = st.mean(vals)
        sd = f"{st.stdev(vals):.4f}" if len(vals) > 1 else "n/a"
        print(f"  {name:<24} n={len(vals)}  seed별 {['%.4f' % v for v in vals]}  평균 {means[name]:.4f}  SD {sd}")
    if len(means) == 2:
        k = list(means)
        print(f"  평균의 차이 (g_3k − U-Net) = {means[k[1]] - means[k[0]]:+.4f}")
        ds = [pair(g, u)[0] for g in groups[k[1]] for u in groups[k[0]] if pair(g, u)]
        if ds:
            print(f"  seed 조합 {len(ds)}개의 Δ 범위: {min(ds):+.4f} ~ {max(ds):+.4f}  (전부 같은 부호면 seed와 무관하게 유지)")

    print("\n== 2) 윈도우 손실 U-Net ==")
    show("unet_window", "unet_pixel", "윈도우 손실로 U-Net이 얼마나 좋아졌나")
    show("g_3k", "unet_window", "그래도 임베딩 복원이 높은가 (핵심)")
    show("unet_feature", "unet_window", "임베딩 손실 U-Net과의 차이")

    o = a.offset
    print(f"\n== 3) 각도 오프셋 {o}° (기존 g를 재학습 없이 적용) ==")
    show("none", f"none_off{o}", "오프셋이 복원 전 성능을 바꾸는가")
    show("g", f"g_off{o}", "g의 성능이 얼마나 떨어지는가 (핵심)")
    show(f"g_off{o}", f"none_off{o}", "오프셋에서도 g가 도움이 되는가")


if __name__ == "__main__":
    main()
