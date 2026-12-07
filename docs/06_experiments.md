# 📈 06. 실험 기록

전체 제출 기록: [`results/submissions.csv`](../results/submissions.csv) (64건)

## 7단계로 Public 0.69 → 0.97825

<img src="../assets/slides/02_overview.png" width="90%">

<img src="../assets/charts/score_progression.png" width="100%">

| 단계 | 한 일 | 대표 수치 |
|---|---|---|
| ① 진단 | 입력 해상도와 오답 패턴 분석 | Public 0.69 |
| ② 모델 키우기 | Qwen2.5-VL-3B → Qwen3-VL-4B/8B → Gemma4-31B | 0.91480 → 0.93684 → 0.95 |
| ③ 파인튜닝 | Gemma4-31B BF16 LoRA + 보기 셔플 | Public 0.96693 |
| ④ 해상도 | 저신뢰 문항만 1120 토큰으로 재추론 | holdout 636 → 646 / 671 |
| ⑤ 앙상블 | 0.6 Gemma + 0.4 Qwen27B 확률 평균 | Public 0.97765 |
| ⑥ 5-Fold 재검증 | 같은 fold로 재학습해 보완성 검증 | OOF 6,547 / 6,714 |
| ⑦ 최종 혼합 | 기존 80% + 5-Fold 보완 블록 20% (T48) | **Public 0.97825** |

이후 T56(T48 + 저신뢰 358행 TTA)으로 Public 최고점 **0.97855**를 기록했다.

## 제출 점수 변화

| 날짜 | 단계 | 대표 제출 | Public | Private |
|---|---|---|---|---|
| 09.21 | 베이스라인 | `sample_submission` | 0.69973 | 0.70271 |
| 09.21 | Zero-shot Qwen3-VL-4B | `0921_1801_Qwen3VL4B_BF16_P2_1024tok` | 0.91480 | 0.92672 |
| 09.21 | Zero-shot Qwen3-VL-8B | `0921_1655_Qwen3VL8B_4bit_P2_1024tok` | 0.93684 | 0.93774 |
| 09.22 | Zero-shot Gemma4-31B | `0922_0801_Gemma4_31B_BF16_P2_280tok_ZS` | 0.95442 | 0.95650 |
| 09.23 | Gemma4-31B LoRA | `0923_2134_Gemma4_31B_LoRA_w1.0` | 0.96693 | 0.96663 |
| 09.23 | Qwen3.8-27B QLoRA + 1.4MP | `submission_px1400000` | 0.96723 | 0.96901 |
| 09.25 | Gemma 고해상도(1120) | `0925_0141_Gemma4_LoRA_HR1120_avg` | 0.97199 | 0.97646 |
| 09.25 | 0.6 Gemma + 0.4 Qwen | `0925_0241_ENS_gemmaHR_qwenPX_prob_w0.6` | 0.97765 | 0.97676 |
| 09.26 | T31 (기존 80% + 5-Fold 20%) | `CHAMP80_GQ20_EXPLORATORY` | 0.97795 | 0.97765 |
| 09.27 | **T48** (최종 발표 기준) | `..._T48_OLD80_EQUAL3_20` | 0.97825 | 0.97765 |
| 09.27 | **T56** (Public 최고) | `submission_T56` | **0.97855** | 0.97765 |

## Public과 Private의 차이

| 제출 | Public | Private | 차이 |
|---|---|---|---|
| `SUB_A_plus_VARCO_w10_ch15` | 0.97706 | **0.97914** | +0.21%p |
| `submission_ens3_eq` | 0.97319 | 0.97885 | +0.57%p |
| `SUB_Q4_Qheavy_ch39` | 0.97170 | 0.97825 | +0.66%p |
| `submission_T56` | 0.97855 | 0.97765 | −0.09%p |

- 테스트 데이터 절반은 약 3,357문항이다. 0.1%p는 3~4문항 차이에 불과했다.
- 상위권 점수가 0.977~0.983에 몰려 있어서, Public 점수만으로는 후보들의 우열을 가릴 수 없었다.
