# SSAFY16-VQA-Challenge-2026

**대회 기간**: 2026.09.21 (월) ~ 09.28 (월) · 8일

## 📊 프로젝트 개요

간판·메뉴판·표지판 이미지를 보고 한국어 질문에 4지선다로 답하는 **텍스트 이미지 VQA 모델**을 개발했다.
데이터를 분석해 보니 이 문제는 사실상 **한국어 OCR 문제**였다. 그래서 큰 VLM을 파인튜닝하고, 입력 해상도를 높이고, 서로 다르게 틀리는 모델의 확률을 평균하는 방향으로 풀었다.

<img src="assets/banner.png" width="100%">

### 주요 성과
- **Public 5위** / 217팀 · Accuracy **0.97855**
- **Private 7위** / 217팀 · Accuracy **0.97765**
- **베이스라인 대비**: 0.69 → 0.97855 (**+28.9%p**)
- **최종 모델**: Gemma4-31B LoRA + Qwen3.8-27B QLoRA + 5-Fold 보완 블록 앙상블
- **핵심 최적화**: 저신뢰 문항 고해상도 재추론, 보기 순서 셔플, 이미지 단위 5-Fold 검증

### 기술 스택
- **모델**: Gemma4-31B-it, Qwen3.8-27B, Qwen3-VL-32B-Instruct (+ 후보 비교 7종)
- **학습**: LoRA (BF16), QLoRA (4bit NF4), PEFT
- **하드웨어**: Google Colab A100 80GB / 40GB, 로컬 RTX 5060 Ti
- **프레임워크**: PyTorch, Transformers, PEFT, bitsandbytes, scikit-learn

---

## 📁 프로젝트 구조

```
ssafy-ai-challenge-vqa/
├── README.md
├── requirements.txt
├── docs/                          # 섹션별 상세 문서
│   ├── 01_problem.md              # 대회 소개
│   ├── 02_data.md                 # 데이터 분석·검증셋 설계·오류 분석
│   ├── 03_models.md               # 모델 선정·하이퍼파라미터
│   ├── 04_inference.md            # 확률 채점·고해상도 재추론·TTA
│   ├── 05_ensemble.md             # 앙상블 실험·최종 조합
│   ├── 06_experiments.md          # 단계별 실험 기록
│   └── 07_retrospective.md        # 회고
├── notebooks/                     # 학습·추론 노트북 (출력 제거본)
│   ├── 01_gemma_lora/             # Gemma4-31B LoRA 학습, 1120 토큰 재추론
│   ├── 02_qwen_qlora/             # Qwen3.8-27B QLoRA 학습, 해상도 비교
│   ├── 03_canonical_5fold/        # 이미지 그룹 5-Fold 학습·OOF·test 추론
│   └── 04_final_tta/              # 저신뢰 문항 보기 순서 TTA (T56)
├── ensemble/                      # 최종 앙상블 재현 스크립트 + 학습 메타데이터
├── results/
│   └── submissions.csv            # 제출 기록 64건 (Public / Private)
└── assets/
    ├── charts/                    # 결과 그래프
    ├── slides/                    # 발표 슬라이드 이미지
    └── presentation.pdf           # 팀 발표 자료
```

---

## 🚀 빠른 시작

### 1. 환경 설정
```bash
pip install -r requirements.txt
```
> Qwen3.8-27B는 transformers 정식 릴리스에 아직 없는 구조라 GitHub main 브랜치 버전이 필요하다. 설치 셀은 `notebooks/02_qwen_qlora`에 있다.

### 2. 데이터 준비
대회 데이터는 재배포가 금지되어 레포에 포함하지 않았다.
- **Train**: 6,714문항 (이미지 + 질문 + 보기 4개 + 정답)
- **Test**: 6,714문항 (정답 없음)
- **Dev**: 2,683문항 (정답 없이 교육생 응답 5개)

Colab 보안 비밀에 `HF_TOKEN`, `ZIP_PASSWORD`를 등록하고, 각 노트북 설정 셀의 `DRIVE_ROOT`를 본인 Drive 경로로 바꾼다.

### 3. 모델 학습
<img src="assets/charts/resolution_vs_finetune.png" width="60%">

```python
# Gemma4-31B (notebooks/01_gemma_lora)
MODEL_ID = "google/gemma-4-31B-it"   # BF16 LoRA, 비전 인코더 동결
LORA_R, LORA_ALPHA, LORA_DROPOUT = 16, 32, 0.05
LR = 5e-5                           # cosine, warmup 5%
GRAD_ACC = 16                       # 실효 배치 16
EPOCHS = 1                          # 505 step, best step 450
PERM_AUG = True                     # 보기 순서 셔플

# Qwen3.8-27B (notebooks/02_qwen_qlora)
MODEL_ID = "Qwen/Qwen3.8-27B"       # 4bit NF4 QLoRA
LR = 1e-4                           # cosine, warmup 3%
LOSS_TYPE = "choice_ce"             # a~d 4개 logit만으로 CE
MAX_PIXELS = 1_400_000              # 추론 해상도 1.4MP
```

### 4. 추론 및 앙상블
```bash
# 노트북으로 모델별 test 확률(p_a ~ p_d) 생성 후
cd ensemble
python verify_fold_means.py      # 5-Fold 평균 확률 검산
python generate_submission.py    # 가중 평균 → 제출 CSV (원본과 byte 단위 일치 확인)
```

---

## 📈 주요 결과

<img src="assets/charts/score_progression.png" width="100%">

### 단계별 성능

| 단계 | 한 일 | Public | 비고 |
|---|---|---|---|
| ① 진단 | 입력 해상도·오답 패턴 분석 | 0.69 | 베이스라인 Qwen2.5-VL-3B |
| ② 모델 키우기 | Qwen3-VL-4B → 8B → Gemma4-31B | 0.91480 → 0.95442 | zero-shot |
| ③ 파인튜닝 | Gemma4-31B BF16 LoRA + 보기 셔플 | 0.96693 | holdout 632 → 636 |
| ④ 해상도 | 저신뢰 문항만 1120 토큰 재추론 | - | holdout 636 → 646 |
| ⑤ 앙상블 | 0.6 Gemma + 0.4 Qwen27B | 0.97765 | H500 484/500 |
| ⑥ 5-Fold 재검증 | 같은 fold로 재학습, 보완성 검증 | - | OOF 6,547 / 6,714 |
| ⑦ 최종 혼합 | 기존 80% + 5-Fold 보완 20% (T48) | **0.97825** | H500 485/500 |
| + TTA | T48 + 저신뢰 358행 보기 순서 TTA (T56) | **0.97855** | Public 최고 |

### 모델별 5-Fold OOF
<img src="assets/charts/oof_comparison.png" width="80%">

### 학습·추론 비용
- **Gemma4-31B LoRA 학습**: 205.6분 (A100 80GB, 모델 로드 후 58.7GiB)
- **Gemma 1회 forward**: 280토큰 0.33초 → 1120토큰 1.05초
- **Qwen27B 5-Fold test 추론**: fold당 약 1.8시간 (0.96초/문항, 최대 VRAM 18GB)

---

## 📚 문서

- [대회 소개](docs/01_problem.md): 과제, 평가 방식, 규모, 규정
- [데이터 분석](docs/02_data.md): OCR 문제라는 진단, 누수 없는 검증셋 설계, 오류 분석
- [모델 선정과 학습](docs/03_models.md): 후보 비교, 제외 이유, 하이퍼파라미터와 그 이유
- [추론 전략](docs/04_inference.md): 확률 채점, 저신뢰 문항 재추론, 해상도 실험, TTA
- [앙상블](docs/05_ensemble.md): 가중 평균, 실패한 결합 방법, 최종 T48 조합
- [실험 기록](docs/06_experiments.md): 날짜별 점수 변화, Public과 Private 차이
- [회고](docs/07_retrospective.md): 잘된 점, 아쉬운 점, 다음에 할 것
- [발표 자료 (PDF)](assets/presentation.pdf)

---

## 🔧 핵심 최적화

### 1. 모델 업그레이드
- Qwen2.5-VL-3B (0.69) → Qwen3-VL-4B (0.915) → 8B (0.937) → **Gemma4-31B (0.954)**
- 같은 조건 비교(SCREEN1000 zero-shot): Gemma4-31B 966 vs Qwen3.8-27B 949
- 단독 점수보다 **"다르게 틀리는지"** 로 조합 선택: Qwen 두 모델이 함께 틀린 158문항 중 59개를 Gemma가 정답

### 2. 파인튜닝
- 언어모델에만 LoRA r16 (비전 인코더 동결), 1 epoch, 낮은 LR
- **보기 순서 셔플**로 위치 편향 차단 (정답 분포 a/b/c/d ≈ 25%씩)
- 정답 글자 1토큰에만 loss → 답 고르는 위치에 학습 집중
- 이미지 내용 SHA256 기준 그룹 분할로 누수 차단

### 3. 추론
- `generate` 없이 a/b/c/d logit 4개 softmax로 확률 산출 (generate와 128/128 일치)
- **margin < 0.99 문항만 1120 토큰으로 재추론**: 재학습 없이 OOF +69문항
- Qwen 입력 1.4MP 채택: 0.5MP 476 → 1.4MP 484 (H500)
- 앙상블은 단순 확률 가중 평균: stacking·router·verifier 모두 이보다 낮음

---

## 💡 배운 점

### 성공 요인
- ✅ **진단 먼저**: 베이스라인 입력이 원본 면적의 21%라는 점을 확인해 해상도라는 방향을 일찍 잡았다
- ✅ **해상도 > 재학습**: 추론 해상도만 올려도 재학습보다 큰 폭으로 올랐다
- ✅ **오류 상관이 낮은 모델 조합**: 정확도가 더 높은 모델보다 다르게 틀리는 모델이 앙상블에 도움이 됐다
- ✅ **누수 없는 검증**: 5-Fold OOF와 고정 H500으로 Public 점수에 기대지 않고 결정했다
- ✅ **재현성**: 입력 해시, fold별 메타데이터, byte 단위 재현 스크립트를 남겼다

### 아쉬운 점
- ⚠️ 최종 제출 2개 중 1개만 직접 골랐다. Private 0.979대 후보가 있었지만 반영되지 않았다
- ⚠️ 오답의 63%는 두 모델이 똑같이 틀렸다. 앙상블로는 풀 수 없었고, 전용 OCR 신호를 시도하지 못했다
- ⚠️ 마지막 이틀의 결합 방법 실험은 대부분 ±1~3문항 수준에 그쳤다
- ⚠️ 팀원마다 제출 파일 이름 규칙이 달라 실험 추적이 어려웠다

---

## 👥 팀 정보

- **대회**: SSAFY 16기 2회차 AI 챌린지 (텍스트 이미지 기반 질의응답)
- **팀**: B056_시원스쿨 (4인)
- **기간**: 2026.09.21 ~ 09.28
- **최종 순위**: Public 5위 · Private 7위 / 217팀 (991명 참가)
- **성능 개선**: 베이스라인 0.69 → 최고 0.97855

<img src="assets/leaderboard_public.png" width="49%"> <img src="assets/leaderboard_private.png" width="49%">

---

## 📝 라이선스

이 프로젝트는 SSAFY 16기 AI 챌린지 참가를 위해 진행했다. 대회 데이터와 학습된 모델 가중치는 대회 규정에 따라 포함하지 않았다.

---

**최종 업데이트**: 2026.12 · **최고 점수**: Public 0.97855 🏆
