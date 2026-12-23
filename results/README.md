# results/

논문의 각 표를 만든 수치입니다. 모든 AUROC는 테스트 분할 기준이고,
신뢰구간은 검사(study) 단위 paired bootstrap 2,000회에서 나왔습니다.

| 파일 | 논문 | 내용 |
|---|---|---|
| `table2_summary.csv` | Table 2, Fig. 3 | 인코더 x 투영 수 평균 AUROC (E_f / E_u / E_r), Δ, R |
| `table3_tableS1_perlabel.csv` | Table 3, Table S1 | 라벨별 AUROC, Δ, 95% CI, Holm 보정 p |
| `table4_restorers.csv` | Table 4 | 복원기 비교, seed 42/43/44 평균 ± 표준편차 |
| `table4_restorers_runs.csv` | Table 4 | seed별 개별 실행값 |
| `table4_restorers_bootstrap.csv` | Table 4 | 복원기 간 차이의 CI 와 Holm p |
| `table5_probe_matrix.csv` | Table 5 | 프로브를 무엇으로 학습했는지에 따른 행렬 (고정 / 재학습 / 복원) |
| `table5_probe_bootstrap.csv` | Table 5 | 위 조건들의 CI 와 Holm p |
| `table5_tableS4_probe_controls_matrix.csv` | Table 5, Table S4 | 대조군 probe (MedSigLIP, 6·23·45·90 view) 의 평균 AUROC. 열: `Pf_on_f`·`Pf_on_u`·`Pf_on_r_mlp` (기준 probe 를 E_f·E_u·복원 E_r 에 적용), `Pu_on_u` (같은 레시피로 E_u 에 재학습), `PuStd_on_u` (표준화 + L2 조정), `Pfu_on_u`·`Pfu_on_f` (E_f 와 E_u 를 합쳐 학습), `MLPu_on_u` (복원기와 같은 몸통의 MLP probe), `PfStd_on_*` (조정한 기준 probe). 선택된 λ·weight decay·에폭과 파라미터 수 포함 |
| `table5_tableS4_probe_controls_bootstrap.csv` | Table 5, Table S4 | 위 조건들의 AUROC 95% CI 와 Δ = AUROC(`ref`) − AUROC(조건) 의 CI, Holm p |
| `table6_study_auroc.csv` | Table 6 | 검사 단위 AUROC (슬라이스 확률 최댓값으로 집계) |
| `table6_study_auroc_perlabel.csv` | Table 6 | 위의 라벨별 분해 |
| `table7_tableS5_fair_auroc_6view.csv` | Table 7 (6 view, "U-Net, windowed loss" 행 포함), Table S5 | MedSigLIP 6 view 에서 방법별 AUROC, 95% CI, R. `unet_pixel_s43`·`unet_pixel_s44`·`g_3k_s43`·`g_3k_s44` = seed 반복, `unet_window` = window loss U-Net, `none_off15`·`g_off15` = 투영 각도를 15° 옮긴 test 임베딩에 기준 probe 만 / 기존 g 를 재학습 없이 적용. `g_3k` 는 원고의 gm |
| `table7_tableS5_fair_pairs_6view.csv` | Table 7, Table S5 | 위 방법들의 쌍별 차이 (`a` − `b`) 와 95% CI, p |
| `tableS2_tableS3_sens_at_spec.csv` | Table S2, Table S3 | 고정 동작점에서의 민감도·특이도 (목표 특이도 0.90 / 0.95). Table S3 의 양성 검사 수(`n_pos`)와 민감도 95% CI(`sens_lo`, `sens_hi`)도 이 파일에 있음 (`level=study`, `mode=fixed`) |
| `raw_test_perlabel.csv` | — | 부트스트랩 이전의 원시 라벨별 AUROC |
| `raw_test_summary.csv` | — | 부트스트랩 이전의 원시 요약 |
| `steps_sweep.csv` | §3.4 | 확산 복원기의 샘플링 단계 수 비교 |
| `per_condition_json/` | — | 조건별 원본 JSON (지표, 학습 곡선, 선택된 epoch) |
| `per_condition_probe_json/` | Table 5 | 프로브 변형 실험의 조건별 JSON |

표 번호는 원고 v2.10 기준입니다. Table 7 의 23·90 view 수치와 Table 8 의 수치 파일은 아직 이 폴더에 없습니다 (not in this repository yet).
U-Net 학습 곡선(Fig. S2)과 비용 측정값은 `src/img_restore/curves/`, `src/img_restore/fair_compare/cost_nv6.json` 에 있습니다.
Table S5 의 선택 에폭은 `src/img_restore/curves/` 의 `log_A_nv6_s43.txt`, `log_A_nv6_s44.txt`, `log_C_nv6_lp1.txt` 마지막 줄에 있습니다.

## 주의

`table3_tableS1_perlabel.csv` 는 **MLP 복원기 기준**입니다. 과거 확산 복원기 기준으로
만든 동명 파일이 저장소에 함께 있었으나 혼동을 피하기 위해 제거했습니다.
논문 Table 3 과 일치하는 것은 이 파일입니다.
