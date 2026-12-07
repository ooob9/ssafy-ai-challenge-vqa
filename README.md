# 간판·메뉴판 VQA, 0.69에서 0.978까지

> **SSAFY 16기 2회차 AI 챌린지** · 팀 B056_시원스쿨 (4인) · 2026.09.21 ~ 09.28 · Kaggle

간판, 메뉴판, 표지판 이미지를 보고 한국어 질문에 4지선다로 답하는 VQA 대회였습니다.
분석해 보니 이 문제는 **사실상 한국어 OCR 문제**였습니다. 그래서 큰 VLM을 LoRA로 파인튜닝하고, 입력 해상도를 높이고, 서로 다르게 틀리는 모델의 확률을 평균하는 방향으로 풀었습니다.

## 결과

| 리더보드 | 순위 | Accuracy |
|---|---|---|
| Public (테스트 데이터의 약 50%) | **5위** / 217팀 | 0.97855 |
| Private (나머지 50%, 최종) | **7위** / 217팀 | 0.97765 |

<img src="assets/leaderboard_public.png" width="49%"> <img src="assets/leaderboard_private.png" width="49%">

## 최종 파이프라인

```
이미지 + 질문 + 보기(a~d)
   │
   ├─ [앵커 80%] Gemma4-31B LoRA (BF16) ── 저신뢰 문항 1120 토큰 재추론 ── × 0.48
   │             Qwen3.8-27B QLoRA (4bit) ── 1.4MP 입력 ───────────────── × 0.32
   │
   └─ [보완 20%] Gemma4-31B 5-Fold 평균 (1120 토큰) ─┐
                 Qwen3.8-27B 5-Fold 평균 (1.4MP) ────┼─ 각 × 0.20/3
                 Qwen3-VL-32B QLoRA ─────────────────┘
                                   │
                    확률 가중 평균 → argmax → a / b / c / d
```

- **답을 생성하지 않습니다.** 다음 토큰 a/b/c/d의 logit 4개에 softmax를 적용해 확률로 고릅니다.
- **보기 순서를 섞어 학습했습니다.** 정답 위치를 외우지 않게 합니다.
- **이미지 단위로 나눈 5-Fold**로 누수 없이 모델과 앙상블을 비교했습니다.

## 7단계 요약

| 단계 | 한 일 | 대표 수치 |
|---|---|---|
| ① 진단 | 입력 해상도와 오답 패턴 분석 | Public 0.69 |
| ② 모델 키우기 | Qwen2.5-VL-3B → Qwen3-VL-4B/8B → Gemma4-31B | 0.915 → 0.937 → 0.95 |
| ③ 파인튜닝 | Gemma4-31B BF16 LoRA + 보기 셔플 | 0.96693 |
| ④ 해상도 | 저신뢰 문항만 1120 토큰 재추론 | holdout 636 → 646 / 671 |
| ⑤ 앙상블 | 0.6 Gemma + 0.4 Qwen27B | 0.97765 |
| ⑥ 5-Fold 재검증 | 같은 fold로 재학습, 보완성 검증 | OOF 6,547 / 6,714 |
| ⑦ 최종 혼합 | 기존 80% + 5-Fold 보완 20% | **0.97825** |

## 세 가지 발견
1. **재학습보다 추론 해상도.** visual token을 280에서 1120으로만 늘려도, 재학습 없이 OOF가 +69문항 올랐습니다.
2. **정확도보다 "다르게 틀리는 모델".** Qwen 두 모델이 함께 틀린 158문항 중 59개를 Gemma가 맞혔습니다.
3. **복잡한 결합보다 단순 평균.** stacking, router, verifier 모두 단순 확률 평균을 넘지 못했습니다.

## 문서

| 문서 | 내용 |
|---|---|
| [01. 대회 소개](docs/01_problem.md) | 과제, 평가 방식, 규모, 규정 |
| [02. 데이터](docs/02_data.md) | OCR 문제라는 진단, 누수 없는 검증셋 설계, 오류 분석 |
| [03. 모델](docs/03_models.md) | 모델 선정 근거, 제외한 후보, 하이퍼파라미터와 그 이유 |
| [04. 추론](docs/04_inference.md) | 확률 채점, 저신뢰 문항 재추론, 해상도 실험, TTA |
| [05. 앙상블](docs/05_ensemble.md) | 가중 평균, 실패한 결합 방법, 최종 T48 조합, 재현 스크립트 |
| [06. 실험 기록](docs/06_experiments.md) | 날짜별 점수 변화, Public과 Private 차이 |
| [07. 회고](docs/07_retrospective.md) | 잘된 점, 아쉬운 점, 다음에 할 것 |
| [발표 자료 (PDF)](assets/presentation.pdf) | 대회 종료 후 팀 발표 슬라이드 |

## 레포 구조

```
.
├── README.md
├── docs/                       # 섹션별 상세 문서
├── notebooks/                  # 학습·추론 노트북 (출력 제거본)
│   ├── 01_gemma_lora/          # Gemma4-31B LoRA 학습, 1120 토큰 재추론
│   ├── 02_qwen_qlora/          # Qwen3.8-27B QLoRA 학습, 해상도 비교
│   ├── 03_canonical_5fold/     # 이미지 그룹 5-Fold 학습, OOF, test 추론
│   └── 04_final_tta/           # T56: 저신뢰 문항 보기 순서 TTA
├── ensemble/                   # 최종 앙상블 재현 스크립트 + 학습 메타데이터
├── results/submissions.csv     # 제출 기록 (Public, Private)
└── assets/                     # 리더보드 캡처, 발표 PDF
```

## 기술 스택
`PyTorch` `Transformers` `PEFT (LoRA / QLoRA)` `bitsandbytes` `scikit-learn` `Google Colab (A100 40/80GB)`

> 대회 데이터, 모델 가중치(LoRA adapter), test 확률과 제출 파일은 대회 규정과 팀 방침에 따라 포함하지 않았습니다.
> 노트북은 저장된 출력과 실행 메타데이터를 지운 버전이며, 토큰은 Colab 보안 비밀로만 읽습니다.
