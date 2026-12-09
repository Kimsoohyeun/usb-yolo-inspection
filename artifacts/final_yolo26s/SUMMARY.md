# 최종 판정 모델 (YOLO26s, 6클래스) — 제출용

## 결과 (val 154장, best.pt 기준)
| 지표 | 값 |
|---|---|
| **mAP50** | **0.990** |
| mAP50-95 | 0.815 |
| precision / recall (best epoch 43) | 0.987 / 0.982 |

| 클래스 | mAP50 |
|---|---|
| A_ok | 0.941 |
| A_ng | 1.000 |
| B_ok | 1.000 |
| B_ng | 1.000 |
| C_ok | 1.000 |
| C_ng | 1.000 |

### 혼동행렬 해석 (`val_confusion_matrix.png`)
- **종류·정상/불량을 서로 헷갈린 경우는 0건**: 대각선 밖의 클래스 칸이 모두 비어 있다.
- A_ok 1장은 단자를 찾지 못했다 (background 행).
- background 열(정답 상자가 없는 곳에서 찾은 상자)이 클래스마다 2~15개 있다.
  같은 사진에서 정답 단자 말고 다른 곳(케이블 반대쪽 끝, 겹친 상자 등)을 함께 찾은 것으로 보인다.
  → 판정 코드(inspect_usb.py)는 **신뢰도 0.5 이상 중 가장 높은 상자 하나만** 쓰므로 영향이 적다.
  시연할 때는 케이블 반대쪽 끝이 카메라에 보이지 않게 한다.

### 주의
- val은 학습 사진과 같은 날, 같은 장소에서 찍은 사진이라 점수가 실제보다 좋게 나올 수 있다.
  실제 시연에서 6가지를 여러 번 판정해 확인한다.

## 학습 조건
| 항목 | 값 |
|---|---|
| 모델 | `yolo26s.pt` (사전학습) |
| 데이터 | train 1,800장 (클래스당 300: 원본 80~129 + 오프라인 증강), val 154장 (원본만) |
| imgsz / batch | 1024 / 8 |
| epochs | 최대 60, patience 15 → 58 epoch에서 멈춤, best는 epoch 43 |
| 학습 중 변형 | fliplr 0.5, flipud 0, degrees 10, scale 0.1, hsv_h 0, hsv_s 0.3, hsv_v 0.4, mosaic(마지막 10 epoch 끔) |
| 장비 / 시간 | RTX 4070 Laptop (8GB), 약 1분/epoch, 약 1시간 |
| 날짜 | 2026-12-08 |

## 데이터 만든 과정
1. 노트북 웹캠으로 직접 촬영 (`capture.py`), 단자 정면이 안 보이는 사진은 제외
2. 자동 라벨링: YOLO-World(1차) → 1차 결과로 학습한 단자 위치 모델(2차, `artifacts/locator_r1`) → 사람이 검수해 틀린 라벨 37개 제외
3. `make_dataset.py`로 클래스별 8:2 나누기 → `augment.py`로 train만 클래스당 300장까지 증강

## 파일
| 파일 | 내용 |
|---|---|
| `best.pt` | **제출용 모델** |
| `dataset.yaml` | **제출용 데이터셋 설정** (names 순서 = LED 표 0~5) |
| `train.py` | 학습 코드 |
| `val_confusion_matrix.png` | **제출용 혼동행렬** (`_normalized`는 비율 버전) |
| `results.png`, `results.csv` | epoch별 loss와 지표 그래프·표 |
| `val_Box*_curve.png` | PR, F1, P, R 곡선 |
| `val_batch*_pred.jpg` / `_labels.jpg` | val 사진의 예측 / 정답 비교 |
| `train_batch*.jpg` | 학습에 들어간 사진 예시 (증강 확인용) |
| `args.yaml` | 학습 설정 전체 |
