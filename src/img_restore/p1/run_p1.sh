#!/usr/bin/env bash
# img_restore/p1/run_p1.sh — CMPB 검토의견 P1 실험 묶음 (2026-12-20). MedSigLIP, 6 view.
# 기존 결과는 건드리지 않는다: 새 U-Net은 img_restore/runs/ 의 새 폴더, 새 예측은 새 파일 이름,
# 비교 결과는 fair_eval_p1/ 에 쓴다 (원고 Table 7의 fair_eval/ 은 그대로).
#
# 사용 (src/ 에서, tmux 안에서). GPU는 CUDA_VISIBLE_DEVICES 로 고른다.
# 경로는 환경 변수로 준다: PAIRS_DIR = make_pairs.py 의 --out_dir (기본 img_pairs),
#                          FEAT_DIR  = 새 임베딩을 쓸 폴더 (기본 features_img)
#   CUDA_VISIBLE_DEVICES=1 bash img_restore/p1/run_p1.sh seeds     # U-Net 픽셀 손실 seed 43·44 (각 20 에폭) → 평가
#   CUDA_VISIBLE_DEVICES=1 bash img_restore/p1/run_p1.sh window    # U-Net 윈도우 손실 seed 42 (30 에폭) → 평가
#   CUDA_VISIBLE_DEVICES=1 bash img_restore/p1/run_p1.sh gseeds    # g_3k(U-Net과 같은 3,000 study) seed 43·44
#   CUDA_VISIBLE_DEVICES=1 bash img_restore/p1/run_p1.sh offset    # 각도 오프셋 15°: test 임베딩 → 고정 probe, g 적용
#   bash img_restore/p1/run_p1.sh compare                           # 전부 모아 paired bootstrap + 요약 (CPU)
# 끊기면 같은 명령을 다시 실행하면 이어서 한다 (학습은 last.pt, 추출은 저장된 파일을 건너뜀).
#
# seed 42의 U-Net은 50 에폭 중 12 에폭이 선택됐다. 학습률이 일정하므로 20 에폭 실행은 그 실행의 앞 20 에폭과 같은 조건이다.
set -euo pipefail
cd "$(dirname "$0")/../.."

V=6
ENC=medsiglip_after
XCFG=configs/$ENC/extract_${ENC}_nv$V.yaml
TCFG=configs/$ENC/train_${ENC}_nv$V.yaml
PAIRS=${PAIRS_DIR:-img_pairs}
FEAT=${FEAT_DIR:-features_img}
OFF=15

eval_unet () {                      # $1 = runs/ 아래 폴더, $2 = 방법 이름, $3 = seed
  local out=$FEAT/${2}_s$3/$ENC/feature_nv$V
  python img_restore/extract_unet_features.py $XCFG --unet_ckpt img_restore/runs/$1/best.pt --output_dir $out
  python img_restore/make_unet_preds.py $TCFG --feat_dir $out --name $2 --seed $3
}

case "${1:-}" in
  seeds)
    for S in 43 44; do
      python img_restore/train_unet.py --loss pixel --views $V --seed $S --epochs 20 --pairs_dir $PAIRS
      eval_unet unet_pixel_nv${V}_s$S unet_pixel $S
    done ;;
  window)
    python img_restore/train_unet.py --loss window --views $V --seed 42 --epochs 30 --pairs_dir $PAIRS
    eval_unet unet_window_nv${V}_s42_lp1 unet_window 42 ;;
  gseeds)
    python img_restore/fair_compare/train_g_matched.py $TCFG --seeds 43 44 --save_weights --pairs_dir $PAIRS ;;
  offset)
    out=$FEAT/offset$OFF/$ENC/feature_nv$V
    python img_restore/extract_unet_features.py $XCFG --unet_ckpt none --angle_offset $OFF --output_dir $out
    python img_restore/make_unet_preds.py $TCFG --feat_dir $out --name none_off$OFF --seed 0        # 고정 probe만
    python img_restore/fair_compare/apply_g_hybrid.py $TCFG --feat_dir $out --name g_off$OFF        # 기존 g(seed 42) 적용
    echo "※ apply_g_hybrid 출력의 'U-Net'은 여기서는 '오프셋 E_u(복원 없음)', 'U-Net→g'는 '오프셋 E_u에 g 적용'이다." ;;
  compare)
    python img_restore/fair_compare/paired_bootstrap.py --views $V --B "${B:-2000}" --out_dir fair_eval_p1 --extra \
      "unet_pixel_s43=compare/preds/{tag}__unet_pixel__s43_test.npz" \
      "unet_pixel_s44=compare/preds/{tag}__unet_pixel__s44_test.npz" \
      "g_3k_s43=compare_fair/preds/{tag}_unet3k__mlp__s43_test.npz" \
      "g_3k_s44=compare_fair/preds/{tag}_unet3k__mlp__s44_test.npz" \
      "unet_window=compare/preds/{tag}__unet_window__s42_test.npz" \
      "none_off$OFF=compare/preds/{tag}__none_off${OFF}__s0_test.npz" \
      "g_off$OFF=compare_fair/preds/{tag}__g_off${OFF}__s42_test.npz"
    python img_restore/p1/summarize_p1.py --dir fair_eval_p1 --offset $OFF ;;
  *)
    echo "사용: bash img_restore/p1/run_p1.sh {seeds|window|gseeds|offset|compare}"; exit 1 ;;
esac
