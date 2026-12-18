# img_restore — 이미지 도메인 비교군 (U-Net, TV 후처리)

원고 Table 7, Table 8 의 영상 영역 비교 결과(pixel loss·embedding loss U-Net, TV 후처리)는 이 폴더의 코드로 냈다.
같은 데이터로 학습한 g(gm), 하이브리드, 방법 간 쌍체 bootstrap, 비용 측정은 `fair_compare/` 에 있다.
기존 코드는 수정하지 않고 import만 한다. 이 폴더를 서버 `~/hayeon/ich_cf_clean/img_restore/`에 올려서 쓴다.

| 파일 | 역할 |
|---|---|
| unet.py | U-Net 구조 (Thalhammer et al. 2024 공개 코드의 구조를 층 단위로 옮김, 약 1억 1,130만 파라미터) |
| make_pairs.py | (sparse FBP, 360-view FBP) 영상 쌍 저장. 원고와 같은 재구성 |
| diff_encoder.py | frozen 인코더까지 미분 가능한 전처리 (feature 손실용) |
| train_unet.py | 학습. `--loss pixel` / `--loss feature` |
| extract_unet_features.py | 재구성 → U-Net → 인코더 → 임베딩 저장 (기존 추출과 같은 형식) |
| tv_tune.py | TV 후처리 기준선(Chambolle TV)의 가중치를 view 수마다 선택. 적용은 extract_unet_features.py `--tv_weights` |
| make_unet_preds.py | 고정 프로브로 예측 저장 → 기존 bootstrap·검사 단위 평가 코드로 연결 |
| show_restored.py | 복원 영상 미리보기와 brain-window PSNR·SSIM (Table 8 의 영상 지표) |
| curves/ | U-Net 학습·검증 loss 곡선 (Supplementary Fig. S2) |
| fair_compare/ | gm 학습, 하이브리드, 쌍체 bootstrap, 비용 측정, 예시 그림 (Fig. S3) |

## 실행 순서 (각 단계의 확인을 통과한 뒤 다음으로)

```bash
conda activate hayeon && cd ~/hayeon/ich_cf_clean
# 1) 재구성 일치 확인 → 영상 쌍 만들기
python img_restore/make_pairs.py --verify 8
python img_restore/make_pairs.py --views 6 23 90 --out_dir /data0/hayeon/img_pairs
# 2) 추출 경로 일치 확인 (U-Net 없이 기존 임베딩과 같은지)
python img_restore/extract_unet_features.py configs/medsiglip_after/extract_medsiglip_after_nv6.yaml --unet_ckpt none --limit 200 \
    --output_dir /data0/hayeon/features_img/_check_nv6 --compare_dir /data0/hayeon/features_v2/medsiglip_after/feature_nv6
# 3) feature 손실의 전처리 경로 확인 (cos ≥ 0.99)
python img_restore/train_unet.py --loss feature --views 6 --extract_config configs/medsiglip_after/extract_medsiglip_after_ref360.yaml --check_encoder 256
# 4) 동작 확인 후 본 학습
python img_restore/train_unet.py --loss pixel --views 6 --epochs 1 --max_train 2000 --out_dir img_restore/runs_debug
python img_restore/train_unet.py --loss pixel --views 6 --seed 42
python img_restore/train_unet.py --loss feature --views 6 --seed 42 --bs 16 --extract_config configs/medsiglip_after/extract_medsiglip_after_ref360.yaml
# 5) test 임베딩 추출 → 고정 프로브 평가
python img_restore/extract_unet_features.py configs/medsiglip_after/extract_medsiglip_after_nv6.yaml \
    --unet_ckpt img_restore/runs/unet_pixel_nv6_s42/best.pt --output_dir /data0/hayeon/features_img/unet_pixel_s42/medsiglip_after/feature_nv6
python img_restore/make_unet_preds.py configs/medsiglip_after/train_medsiglip_after_nv6.yaml \
    --feat_dir /data0/hayeon/features_img/unet_pixel_s42/medsiglip_after/feature_nv6 --name unet_pixel --seed 42
python analysis/make_mlp_preds.py --method unet_pixel --seed 42 --out_dir preds_unet_pixel
python analysis/bootstrap_study.py --pred_dir preds_unet_pixel --B 2000 --out_dir eval_unet_pixel
python analysis/study_level_eval.py --pred_dir preds_unet_pixel --B 2000 --out_dir eval_unet_pixel
```

## 참고·알려진 한계

1. **U-Net 구조**: 원 저장소 models.py를 확인해 층 단위로 맞췄다(2026-12-02). 원 학습 설정은 `train_unet.py --recipe original`로 재현할 수 있다(남는 차이는 그 파일 머리말 참고).
2. **학습 데이터 양**: 기본은 train 3,000 study(약 10만 장). g는 전체 52.6만 장으로 학습했으므로, 같은 3,000 study로 다시 학습한 gm(`fair_compare/train_g_matched.py`)을 함께 비교한다.
3. **에폭 수**: g는 200, U-Net 기본 50. 수렴 여부를 curves.json으로 확인.
4. **feature 손실의 메모리**: MedSigLIP(448 입력)까지 역전파하므로 배치 16도 클 수 있다. OOM이면 --bs를 줄일 것.
5. **feature 손실은 인코더마다 따로 학습**해야 한다 (pixel 손실 U-Net은 하나로 다섯 인코더에 쓴다). 이 차이 자체가 비용 비교 항목이다.
6. **방법 간 bootstrap 비교**(collect_restorers.py)는 compare/results의 json도 읽으므로, U-Net 결과는 그 표에 들어가지 않는다. U-Net·TV·g·gm 사이의 쌍체 비교는 `fair_compare/paired_bootstrap.py` 로 한다.
7. PSNR/SSIM은 `show_restored.py`, 하이브리드는 `fair_compare/apply_g_hybrid.py`, 비용 측정은 `fair_compare/cost_measure.py` 에 있다.
8. **TV 기준선은 영상 후처리**다(Thalhammer et al. 2024와 같은 정의). 사이노그램 데이터 항이 있는 TV 정규화 반복 재구성이 아니므로 원고에 "TV post-processing"으로 적을 것.

## TV 기준선 실행

```bash
python img_restore/tv_tune.py --views 6 23 90 --n 1000 --workers 32          # → img_restore/tv/tv_weights.json
python img_restore/extract_unet_features.py configs/medsiglip_after/extract_medsiglip_after_nv6.yaml \
    --unet_ckpt none --tv_weights img_restore/tv/tv_weights.json --output_dir /data0/hayeon/features_img/tv/medsiglip_after/feature_nv6
python img_restore/make_unet_preds.py configs/medsiglip_after/train_medsiglip_after_nv6.yaml \
    --feat_dir /data0/hayeon/features_img/tv/medsiglip_after/feature_nv6 --name tv --seed 0
```
