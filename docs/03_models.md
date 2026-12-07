# 🧠 03. 모델 선정과 학습

## 1. 모델을 키울수록 글자를 더 잘 읽었다

| 모델 | 방식 | Public |
|---|---|---|
| Qwen2.5-VL-3B | 베이스라인 | 0.69 |
| Qwen3-VL-4B | zero-shot (BF16, 1024 tok) | 0.91480 |
| Qwen3-VL-8B | zero-shot (4bit, 1024 tok) | 0.93684 |
| **Gemma4-31B** | zero-shot (BF16, 280 tok) | **0.95442** |

- 3B는 해상도와 QLoRA를 개선해도 0.816 수준에 머물렀다. 그래서 규모를 키우는 쪽으로 갔다.
- 같은 조건 비교(SCREEN1000 zero-shot)에서 Gemma4-31B가 966/1000, Qwen3.8-27B가 949/1000이었다. 그래서 **Gemma 학습을 먼저** 진행했다.

## 2. 단독 점수보다 "다르게 틀리는지"로 골랐다

<img src="../assets/slides/03_complementarity.png" width="90%">

최종 조합은 **Gemma4-31B (BF16 LoRA) + Qwen3.8-27B (4bit QLoRA)** 다.

- Qwen 두 모델(8B, 27B)이 함께 틀린 158문항 중 **59개를 Gemma가 맞혔다.**
- 5-Fold OOF에서 Gemma와 Qwen27B의 답이 다른 문항은 267개였다. 둘 중 하나라도 맞힌 비율은 0.9814로, 앙상블의 여지가 컸다.
- 반대로 Qwen3-VL-8B는 27B와만 합치면 +22문항이었지만, Gemma까지 넣으면 **−16문항**이었다. 보완성이 없어서 뺐다.

## 3. 검토 후 제외한 후보

| 모델 | 결과 | 제외 이유 |
|---|---|---|
| Qwen2.5-VL-3B | 해상도·QLoRA 개선 후 0.816 | 규모 한계 |
| Qwen3-VL-4B / 8B | FIXED500 454 / 458 | 대형 모델보다 약함 |
| Qwen3.5-9B | SCREEN1000 252, 1000개 중 998개를 a로 예측 | 출력 붕괴 |
| Qwen3-VL-8B (5-fold) | Gemma 포함 조합에 추가하면 −16 | 보완성 없음 |
| EXAONE-4.5-33B | H500 409/500, 망친 문항 78 | 섞으면 Public 하락 |
| GLM-4.6V-Flash | H500 429/500, 고친 문항 5 / 망친 문항 60 | 순이득 없음 |
| VARCO-VISION-2.0-14B | 불일치 207행 중재, 순증감 −19 | 점수 하락 |

## 4. 학습 설정과 그 이유

| 항목 | Gemma4-31B | Qwen3.8-27B | 이렇게 정한 이유 |
|---|---|---|---|
| 학습 방식 | BF16 LoRA, 비전 인코더 동결 | 4bit NF4 QLoRA, 비전 제외 | Gemma는 80GB GPU에 BF16으로 올라갔고, Qwen은 40GB GPU에서 돌리려고 4bit로 학습했다 |
| LoRA r / α / dropout | 16 / 32 / 0.05 | 16 / 32 / 0.05 | 작은 용량으로 과적합을 막았다 |
| LR | 5e-5, cosine, warmup 5% | 1e-4, cosine, warmup 3% | 31B는 짧게, 낮은 LR로 학습했다 |
| batch × accum | 1 × 16 | 1 × 16 | 메모리 안에서 실효 배치 16을 맞췄다 |
| epoch | 1 (505 step) | 1 | 학습 중 평가로 best step 450을 골랐다 |
| loss | 정답 글자 1토큰 CE (전체 vocab) | a~d 4개 logit만 쓰는 choice CE | 답을 고르는 위치에만 학습을 집중했다 |

- 공통: seed 42, 이미지 단위 분할
- Gemma 학습은 A100 80GB에서 205.6분 걸렸고, 모델 로드 후 메모리를 58.7GiB 썼다.
- v2 LoRA 학습 중 600문항 평가: step 150 **0.9400** → 300 **0.9467** → 450 **0.9517** → 505 **0.9500**

### 보기 순서 셔플 (데이터 증강)

<img src="../assets/slides/06_choice_shuffle.png" width="90%">

- 매 샘플마다 보기 순서를 무작위로 섞고, 정답 라벨도 그에 맞춰 바꿨다.
- 위치가 아니라 내용을 보고 고르게 만들기 위해서였다. Gemma, Qwen27B, Qwen8B 학습에 모두 적용했다.
- 좌우반전, 회전, 크롭은 글자를 훼손하기 때문에 쓰지 않았다.

### 모델별 특이사항
- **Qwen3.8-27B**
  - Gated DeltaNet과 Attention이 섞인 구조라 transformers 개발판이 필요했다.
  - 기본이 사고 모드(`<think>`)라서 `enable_thinking=False`로 껐다. 켜 두면 다음 토큰이 a~d가 아니게 되어 채점이 어긋난다.
  - LoRA 대상에 DeltaNet 프로젝션(`in_proj_qkv`, `out_proj` 등)도 넣었다.
- **Canonical 5-Fold 모델 (T22 Qwen, T24 Gemma)**
  - 같은 레시피로 fold마다 다시 학습했다. holdout으로 고르지 않고 마지막 step의 adapter를 썼다.
  - 모델 revision, 패키지 버전, 하이퍼파라미터를 fold별 메타데이터로 남겼다 (`ensemble/provenance/`).

## 5. 더 많이, 더 어렵게 학습해도 오르지 않았다

| 실험 | 바꾼 것 | 결과 (고친 / 망친 문항) | 판단 |
|---|---|---|---|
| **v2 LoRA (기준)** | zero-shot → 1 epoch LoRA | holdout 632 → 636 (+7 / −3) | ✅ 채택 |
| hard example 2차 | 확신 오답 4배 + 일반 1,500개, LR 2.5e-5 | step 80: +6 / −10 | ❌ |
| v3 어려운 문항 + 560 | 3,038문항 이어 학습, LR 2.5e-5 | 고해상도 기준 +3 / −6 | ❌ |
| 1120 입력 추가 학습 | 고해상도로 adapter 이어 학습 | H500 479 → 481 (+2 / 0) | ❌ |
| label smoothing 0.03 | CE → LS 0.03 | H500 482 → 481 | ❌ |

학습을 더 늘리는 것보다, 다음 문서의 **추론 해상도**가 훨씬 효과적이었다.
