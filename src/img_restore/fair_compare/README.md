# fair_compare — 재투고용 공정 비교 (2026-12-07 새로 만든 코드)

기존 코드(compare_restorers.py, analysis/bootstrap_study.py 등)는 **수정하지 않고** 함수만 import 해서 쓴다.
결과는 기존 폴더(compare/, mlp_eval/ 등)와 섞이지 않게 **compare_fair/**, **fair_eval/** 에만 쓴다.

| 파일 | 하는 일 | 출력 |
|---|---|---|
| train_g_matched.py | g를 U-Net과 같은 3,000 study(img_pairs/train_ids.csv)로 재학습. 선택용 val도 U-Net과 같은 300 study | compare_fair/{results,preds,weights,logs}/ , tag 끝에 `_unet3k` |
| apply_g_hybrid.py | 하이브리드(U-Net 임베딩에 학습된 g를 한 번 더 적용) 평가. 학습 없음 | compare_fair/preds/{tag}__hybrid__s42_test.npz |
| cost_measure.py | 경로별 추론 지연·FLOPs·메모리·학습 스텝 시간을 같은 GPU에서 측정 (GPU가 빌 때 실행) | img_restore/fair_compare/cost/cost_nv{V}.json |
| paired_bootstrap.py | 같은 테스트 study 표본에서 none·g·g_3k·unet_pixel·tv·ref360의 AUROC CI와 쌍별 차이 Δ의 CI·p | fair_eval/fair_auroc.csv, fair_pairs.csv |

## 실행 순서 (서버, 저장소 루트)

```bash
conda activate hayeon && cd ~/hayeon/ich_cf_clean
# 1) 동작 확인 (2 에폭, 결과는 compare_fair_smoke/ → 확인 후 지워도 됨)
python img_restore/fair_compare/train_g_matched.py configs/medsiglip_after/train_medsiglip_after_nv6.yaml --epochs 2 --out_dir compare_fair_smoke
# 2) 본 학습 (6·23·90 view, seed 42)
python img_restore/fair_compare/train_g_matched.py configs/medsiglip_after/train_medsiglip_after_nv{6,23,90}.yaml --seeds 42 --save_weights
# 3) 비교
python img_restore/fair_compare/paired_bootstrap.py --views 6 23 90 --B 2000
```

## 비교 조건 정리

| | 학습 데이터 | 선택용 val | 프로브·테스트 |
|---|---|---|---|
| g (제출본) | 전체 train 52.6만 장 | 전체 val | 고정 프로브, 테스트 3,262 study |
| g_3k (이 폴더) | U-Net과 같은 3,000 study ≈ 10.4만 장 | U-Net과 같은 300 study | 같음 |
| unet_pixel | 3,000 study 영상 쌍 | 300 study | 같음 |

- 레시피(AdamW 1e-4, 배치 256, 200 에폭, EMA, val 복원 MSE로 선택)는 제출본 g와 같다. 데이터가 적어 에폭당 스텝 수는 1/5.
- 테스트 slice 순서가 compare/preds/{tag}__ref_test.npz 와 다르면 train_g_matched.py 가 멈춘다 (짝지은 비교 보장).
- `--full_val` 을 주면 선택용 val을 전체 val로 쓴다 (tag 에 `_fullval` 이 붙어 따로 저장).
