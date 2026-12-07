# notebooks

모든 노트북은 Google Colab용입니다. 저장된 출력과 실행 메타데이터를 지운 상태입니다.

| 폴더 | 노트북 | 내용 | GPU |
|---|---|---|---|
| `01_gemma_lora` | `gemma4_31b_lora_finetune.ipynb` | Gemma4-31B BF16 LoRA 학습, holdout 평가, 오답 분석, test 추론 | A100 80GB |
| | `gemma4_31b_hires1120_reinfer.ipynb` | 저신뢰(margin < 0.99) 문항만 1120 토큰으로 재추론 | A100 80GB |
| `02_qwen_qlora` | `qwen3_8_27b_qlora.ipynb` | Qwen3.8-27B 4bit QLoRA 학습, 해상도(0.5~2.0MP) 비교, test 추론 | A100 40GB |
| `03_canonical_5fold` | `T22_qwen27b_group5fold_train.ipynb` | Qwen27B 이미지 그룹 5-Fold 학습 | A100 |
| | `T24_gemma31b_group5fold_train.ipynb` | Gemma31B 이미지 그룹 5-Fold 학습 | A100 80GB |
| | `T26_gemma31b_hr1120_oof.ipynb` | 같은 adapter로 280 → 1120 토큰 OOF 비교 | A100 80GB |
| | `test_qwen27b_5fold.ipynb` / `test_gemma1120_5fold.ipynb` | fold 0~4 adapter로 test 전체 추론 | A100 |
| `04_final_tta` | `T56_gemma1120_selective_tta.ipynb` | T48 중 저신뢰 358행에 보기 순서 4가지 TTA | A100 80GB |

## 실행 전 준비
- 데이터 경로(`DRIVE_ROOT`, `DATA_DIR` 등)는 각 노트북 앞쪽 설정 셀에서 본인 Drive에 맞게 바꿉니다.
- Hugging Face 토큰과 데이터 zip 비밀번호는 **Colab 보안 비밀**(`HF_TOKEN`, `ZIP_PASSWORD`)에 등록해 둡니다. 코드에 직접 적지 않습니다.
- 대회 데이터와 학습된 adapter는 레포에 없습니다.
