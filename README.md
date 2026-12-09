# USB 단자 불량 판별 장치 (광센서 · YOLO · LED)

모듈 3 미니프로젝트. USB-A / USB-B / USB-C 플러그의 정상·불량(단자 구멍에 휴지가 막힘)을 판별한다.
아두이노가 E18 광센서로 물체 도착을 감지하면, 파이썬이 카메라로 YOLO 판정을 하고 결과를 LED로 표시한다.

```
E18 센서 ──감지──▶ 아두이노 ──DETECT──▶ 파이썬 (카메라 + YOLO)
                     ▲                      │ 같은 클래스 3장 연속 검출 → 확정, 사진 저장
                     └──── 0~5 또는 X ───────┘ CSV 기록
   LED 표시 → (최소 2초 표시 후 센서가 비면) CLEAR → 대기
```

## 시연 영상

왼쪽은 프로그램 화면(YOLO 판정), 오른쪽은 실제 장치(아두이노 LED)다. 판정 6건(A·B·C 불량 → A·B·C 정상)을 결과가 나오는 순간에 맞춰 이어 붙였다.

![시연 영상](docs/demo.gif)

고화질 영상: [docs/demo.mp4](docs/demo.mp4) (1280×400, 33초)

## 클래스와 LED

| 번호 | 클래스 | LED |
|---|---|---|
| 0 | A_ok | A LED 켜짐 |
| 1 | A_ng | A LED 깜빡임 |
| 2 | B_ok | B LED 켜짐 |
| 3 | B_ng | B LED 깜빡임 |
| 4 | C_ok | C LED 켜짐 |
| 5 | C_ng | C LED 깜빡임 |
| X | 판정 불가 | 도착 LED 빠르게 깜빡임 |

## 배선 (UNO + 브레드보드)

| 부품 | 핀 |
|---|---|
| E18 신호(검은 선) | D2 (INPUT_PULLUP, 감지 시 LOW) |
| E18 갈색 / 파란색 | 5V(+ 레일) / GND(− 레일) |
| 도착 LED | D3 |
| A / B / C LED | D4 / D5 / D6 |

LED마다 220Ω 저항을 긴 다리 쪽에 달고, 짧은 다리는 GND 레일에 꽂는다.

## 폴더

| 경로 | 내용 |
|---|---|
| `inspect_usb.py` | 시연 프로그램 (시리얼 + 카메라 + YOLO + CSV 기록) |
| `arduino/usb_inspector/` | 검사 장치 아두이노 코드 |
| `arduino/sensor_test/` | E18 센서 점검용 스케치 (상태 변화·접촉 불량 확인) |
| `arduino/platformio/platformio.ini` | PlatformIO 설정 (`uno` = 검사 코드, `sensor_test` = 점검 코드) |
| `capture.py` | 학습 사진 촬영 (키 0~5로 클래스별 저장) |
| `autolabel.py` | 자동 라벨링 (YOLO-World 또는 자체 위치 모델) |
| `make_dataset.py` | 클래스별 8:2 train/val 분할, `dataset.yaml` 생성 |
| `augment.py` | train만 오프라인 증강해 클래스당 300장으로 균형 |
| `train.py` | YOLO26s 학습 |
| `artifacts/final_yolo26s/` | 제출용 `best.pt`, `dataset.yaml`, 혼동행렬, 학습 곡선, `SUMMARY.md` |

데이터셋 사진과 시연 사진은 용량과 개인정보 때문에 저장소에 넣지 않았다.

## 결과 (`artifacts/final_yolo26s`)

- mAP50 **0.990**, mAP50-95 0.815 (val 154장)
- 클래스 간 혼동 0건. 자세한 내용은 [`SUMMARY.md`](artifacts/final_yolo26s/SUMMARY.md)

## 실행

```powershell
conda activate myenv
pip install ultralytics opencv-python pyserial
```

1. 아두이노에 `arduino/usb_inspector/usb_inspector.ino`를 올린다 (PlatformIO면 `env:uno`로 Upload).
2. 받침대와 카메라를 고정하고 판정 구역을 한 번 지정한다 (아두이노 없이 카메라만 쓴다).
   화면에서 받침대 둘레를 마우스로 끌고 Enter를 누르면 `roi.json`에 저장되고, 다음 실행부터 자동으로 쓰인다.

```powershell
python inspect_usb.py --set-roi
```

3. 시리얼 모니터를 닫고 실행한다.

```powershell
python inspect_usb.py --port COM4 --model artifacts/final_yolo26s/best.pt --show
```

| 옵션 | 기본값 | 뜻 |
|---|---|---|
| `--camera` | 1 | 카메라 번호 (외장 캠 1, 노트북 내장 0) |
| `--conf` | 0.5 | 이 신뢰도 미만 검출은 버림 |
| `--stable` | 3 | 같은 클래스가 이만큼 연속 검출돼야 확정 |
| `--timeout` | 5 | 이 시간(초) 안에 확정 못 하면 X |
| `--gray` | 끔 | 영상을 흑백으로 바꿔 판정 (흑백 학습 모델용) |
| `--show` | 끔 | 카메라 영상과 상태·판정·집계를 한 창에 표시 (창에서 `q`: 종료) |
| `--set-roi` | 끔 | 판정 구역을 마우스로 지정해 `roi.json`에 저장하고 끝냄 |
| `--roi X1 Y1 X2 Y2` | `roi.json` | 판정 구역을 직접 지정 (화면 비율 0~1). 둘 다 없으면 화면 전체 |
| `--min-area` / `--max-area` | 0.1 / 5 | 상자 넓이가 화면의 이 % 범위를 벗어나면 버림 |

- 상자 중심이 판정 구역 밖이거나 크기가 범위를 벗어난 검출은 판정에 쓰지 않는다. 받침대 밖의 다른 물체가 단자로 잘못 검출돼도 그것으로 확정하지 않게 하기 위한 것이다.
  `--show` 창에는 구역이 노란 사각형으로 보이고, 버린 상자는 터미널에 이유(구역 밖 / 크기)와 함께 출력된다.
- 판정마다 `judgments.csv`에 시간·클래스·정상/불량·신뢰도·사진 이름을 기록하고, `captures/`에 bbox 사진, `captures/raw/`에 원본을 저장한다.
- Ctrl+C로 끝내면 정상·불량·판정불가 개수를 출력한다.
- `inspect_usb.py`의 `IMGSZ`는 사용하는 모델의 학습 imgsz와 맞춘다.
- 대기 중에는 판정하지 않는다. `--show` 창도 `DETECT`를 받기 전에는 영상과 판정 구역만 보여 준다.
- 감지가 안 되거나 판정이 이상하면 [`docs/troubleshooting.md`](docs/troubleshooting.md)의 점검 순서를 본다.
