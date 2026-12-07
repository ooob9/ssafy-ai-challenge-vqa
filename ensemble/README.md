# ensemble

T31 앙상블을 저장된 test 확률로 다시 만드는 스크립트입니다. GPU 없이 CPU와 NumPy만 사용합니다.

```bash
pip install -r requirements.txt
python verify_fold_means.py    # fold 0~4 확률의 SHA256과 평균값 검산
python generate_submission.py  # manifest 해시 확인 → 가중 평균 → 제출 CSV 생성
```

```python
p = .8 * (.6 * old_gemma + .4 * old_qwen) + .2 * (.5 * new_gemma + .5 * new_qwen)
```

원본 환경에서는 6,714행이 모두 일치하고, 결과 파일이 byte 단위로 같았습니다 (SHA256 `d563dbff…`).

| 파일 | 내용 |
|---|---|
| `generate_submission.py` | 최종 앙상블 (T31) |
| `verify_fold_means.py` | 5-Fold 평균 확률 검산 |
| `manifest.json` | 입력 확률 파일의 출처와 SHA256, 가중치 |
| `provenance/` | canonical 5-Fold 학습 설정 (모델 revision, 패키지 버전, 하이퍼파라미터, 분할 방식) |

> **실행하려면 test 확률 파일이 필요합니다.** 이 파일들은 팀 내부 공유용이라 레포에 포함하지 않았습니다.
> 이 폴더는 앙상블 방법과 재현 검증 절차를 보여주는 용도입니다.
