"""USB 단자 불량 판별 - 파이썬 쪽.

흐름:
    대기 (카메라만 열어 둠)
    → 아두이노가 DETECT를 보내면 탐색 시작: 카메라 영상에서 YOLO 검출을 계속 돌린다.
    → 같은 클래스가 --stable 장 연속으로 검출되면 그 순간을 사진으로 남기고 판정을 확정한다.
      --timeout 초 안에 확정되지 않으면 X (판정 불가).
    → 번호(0~5) 또는 X를 아두이노로 보내고 CSV에 한 줄 기록한다.
    → 아두이노가 CLEAR를 보내면 다시 대기. Ctrl+C로 끝내면 정상·불량 개수를 출력한다.

물체가 센서를 지나 카메라 앞으로 오는 데 시간이 걸려도, 들어오는 순간까지 기다렸다가 판정한다.

실행 예:
    conda activate myenv
    python inspect_usb.py --port COM4 --model artifacts/final_yolo26s/best.pt --show
    흑백 카메라로 학습한 모델을 컬러 웹캠으로 시험할 때: --gray

먼저 아두이노 IDE·PlatformIO의 시리얼 모니터를 닫는다 (포트를 두 프로그램이 함께 쓸 수 없다).
"""
import argparse
import csv
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

BAUD = 9600
PORT_WAIT_SEC = 2.0        # 포트를 연 뒤 아두이노가 재부팅을 마칠 때까지 기다리는 시간 (문제 조건)
CLASSES = ["A_ok", "A_ng", "B_ok", "B_ng", "C_ok", "C_ng"]   # 데이터셋 yaml의 names 순서와 같아야 한다
TYPE_NAMES = ["A", "B", "C"]
CSV_HEADER = ["시간", "클래스번호", "클래스", "종류", "판정", "신뢰도", "사진"]
IMGSZ = 1280    # 학습과 같은 입력 크기로 판정한다. 팀원이 다른 크기로 학습했다면 맞춰 바꾼다.
HERE = Path(__file__).resolve().parent

Detection = tuple[int, float]   # (클래스 번호, 신뢰도)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="USB 단자 불량 판별 (아두이노 + YOLO)")
    p.add_argument("--port", required=True, help="아두이노 포트, 예: COM4")
    p.add_argument("--model", default=str(HERE / "best.pt"), help="학습한 best.pt 경로")
    p.add_argument("--camera", type=int, default=1,
                   help="카메라 번호 (외장 흑백 캠 LRCP V720P = 1, 노트북 내장 = 0). USB 포트를 바꾸면 번호가 바뀔 수 있다")
    p.add_argument("--conf", type=float, default=0.5, help="이 신뢰도 미만 검출은 버린다")
    p.add_argument("--stable", type=int, default=3,
                   help="같은 클래스가 이만큼 연속으로 검출돼야 확정한다. 흔들리며 들어오는 중의 오판을 막는다")
    p.add_argument("--timeout", type=float, default=5.0,
                   help="DETECT 후 이 시간(초) 안에 확정하지 못하면 X. 아두이노의 응답 대기(8초)보다 짧아야 한다")
    p.add_argument("--gray", action="store_true", help="카메라 영상을 흑백으로 바꿔 판정한다 (흑백으로 학습한 모델용)")
    p.add_argument("--csv", default=str(HERE / "judgments.csv"), help="판정 기록 CSV 경로")
    p.add_argument("--photo-dir", default=str(HERE / "captures"), help="판정 순간 사진을 저장할 폴더")
    p.add_argument("--show", action="store_true", help="탐색 중 영상과 판정 결과를 창으로 보여 준다")
    return p.parse_args()


# ---------------------------------------------------------------- 판정 규칙 (하드웨어 없이 시험 가능)
def class_info(class_id: int) -> tuple[str, str, str]:
    """번호 → (클래스 이름, 종류, 정상/불량). 번호 // 2 = 종류, 번호 % 2 = 불량 여부."""
    return CLASSES[class_id], TYPE_NAMES[class_id // 2], ("불량" if class_id % 2 else "정상")


def to_message(best: Detection | None) -> str:
    """아두이노로 보낼 한 줄 (줄바꿈 제외)."""
    return "X" if best is None else str(best[0])


def check_model_names(names: dict[int, str]) -> None:
    """모델의 클래스 순서가 LED 표와 같은지 확인한다. 다르면 LED가 엉뚱하게 켜진다."""
    model_order = [names[i] for i in sorted(names)]
    if model_order != CLASSES:
        raise ValueError(f"모델의 클래스 순서가 다릅니다.\n  모델: {model_order}\n  필요: {CLASSES}\n"
                         "데이터셋 yaml의 names 순서를 맞춰 다시 학습하세요.")


class StableDetector:
    """프레임마다 가장 확실한 검출을 받아, 같은 클래스가 need번 연속되면 확정한다.

    검출이 없거나 클래스가 바뀌면 처음부터 다시 센다.
    확정 결과의 신뢰도는 연속 구간 중 가장 높은 값이다.
    """

    def __init__(self, need: int):
        self.need = max(1, need)
        self.class_id: int | None = None
        self.count = 0
        self.best_conf = 0.0

    def update(self, det: Detection | None) -> Detection | None:
        if det is None:
            self.class_id, self.count, self.best_conf = None, 0, 0.0
            return None
        class_id, conf = det
        if class_id != self.class_id:
            self.class_id, self.count, self.best_conf = class_id, 0, 0.0
        self.count += 1
        self.best_conf = max(self.best_conf, conf)
        return (class_id, self.best_conf) if self.count >= self.need else None


# ---------------------------------------------------------------- 기록
class JudgmentLog:
    """판정마다 CSV에 한 줄 쓰고, 정상·불량·판정불가 개수를 센다."""

    def __init__(self, path: Path):
        self.path = path
        self.counts = {"정상": 0, "불량": 0, "판정불가": 0}
        new_file = not path.exists() or path.stat().st_size == 0
        if not new_file:
            self._check_header(path)
        # 엑셀에서 한글이 깨지지 않게 utf-8-sig로 쓴다.
        self.file = open(path, "a", newline="", encoding="utf-8-sig")
        self.writer = csv.writer(self.file)
        if new_file:
            self.writer.writerow(CSV_HEADER)

    @staticmethod
    def _check_header(path: Path) -> None:
        """열 구성이 다른 옛 CSV에 이어 쓰면 열이 어긋나므로 시작 전에 막는다."""
        with open(path, newline="", encoding="utf-8-sig") as f:
            header = next(csv.reader(f), [])
        if header != CSV_HEADER:
            raise ValueError(f"{path.name}의 열 구성이 다릅니다: {header}\n"
                             "옛 파일 이름을 바꾸거나 --csv로 새 파일 이름을 주세요.")

    def add(self, best: Detection | None, photo: str) -> str:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if best is None:
            row = [now, "X", "-", "-", "판정불가", "", photo]
            verdict = "판정불가"
        else:
            class_id, conf = best
            name, kind, verdict = class_info(class_id)
            row = [now, class_id, name, kind, verdict, f"{conf:.3f}", photo]
        self.writer.writerow(row)
        self.file.flush()          # 프로그램이 갑자기 꺼져도 기록이 남게 바로 쓴다
        self.counts[verdict] += 1
        return verdict

    def close(self) -> None:
        self.file.close()

    def summary(self) -> str:
        c = self.counts
        return f"정상 {c['정상']}개, 불량 {c['불량']}개, 판정불가 {c['판정불가']}개 (총 {sum(c.values())}회)"


# ---------------------------------------------------------------- 카메라·모델
def open_camera(index: int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        raise RuntimeError(f"{index}번 카메라를 열 수 없습니다.")
    return cap


def grab_fresh_frame(cap: cv2.VideoCapture) -> np.ndarray | None:
    """카메라 버퍼에 남은 옛 사진을 버리고 지금 사진을 읽는다. 반환: (H, W, 3) 또는 (H, W) uint8, 실패 시 None."""
    for _ in range(2):
        cap.grab()
    ok, frame = cap.read()
    return frame if ok else None


def to_model_input(frame: np.ndarray, gray: bool) -> np.ndarray:
    """모델에 넣을 (H, W, 3) uint8 BGR 사진.

    흑백 카메라는 1채널로 올 수 있고 YOLO는 3채널을 받으므로 3채널로 맞춘다.
    gray=True면 컬러 영상도 흑백으로 바꿔, 흑백으로 학습한 모델과 같은 조건으로 판정한다.
    """
    if frame.ndim == 2:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    if gray:
        return cv2.cvtColor(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    return frame


def top_detection(model, image_bgr: np.ndarray, conf: float) -> tuple[Detection | None, np.ndarray]:
    """사진 한 장에서 신뢰도가 가장 높은 검출 하나(없으면 None)와, 모든 bbox를 그린 (H, W, 3) BGR 사진."""
    result = model.predict(image_bgr, conf=conf, imgsz=IMGSZ, verbose=False)[0]
    dets = [(int(c), float(s)) for c, s in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist())]
    boxed_bgr = result.plot()      # ultralytics가 bbox·클래스·신뢰도를 그려 BGR 배열로 돌려준다
    return (max(dets, key=lambda d: d[1]) if dets else None), boxed_bgr


def warm_up(model) -> None:
    """첫 판정은 GPU 준비 때문에 몇 초 걸리므로, 대기 상태에 들어가기 전에 빈 사진으로 한 번 돌려 둔다."""
    blank_bgr = np.zeros((720, 1280, 3), np.uint8)
    model.predict(blank_bgr, imgsz=IMGSZ, verbose=False)


def show_frame(image_bgr: np.ndarray, text: str, color: tuple[int, int, int]) -> None:
    view = image_bgr.copy()
    cv2.putText(view, text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.3, color, 3)
    cv2.imshow("inspect", view)
    cv2.waitKey(1)


def search_until_stable(model, cap, args) -> tuple[Detection | None, np.ndarray | None, np.ndarray | None]:
    """DETECT 이후 물체가 카메라에 잡혀 판정이 안정될 때까지 검출을 반복한다.

    반환: (확정된 검출 또는 None, 마지막 원본 사진, 같은 사진에 bbox를 그린 것). 사진은 (H, W, 3) BGR 또는 None.
    """
    stable = StableDetector(args.stable)
    deadline = time.monotonic() + args.timeout
    last_raw, last_boxed = None, None
    while time.monotonic() < deadline:
        frame = grab_fresh_frame(cap)
        if frame is None:
            continue
        last_raw = to_model_input(frame, args.gray)
        det, last_boxed = top_detection(model, last_raw, args.conf)
        confirmed = stable.update(det)
        if args.show:
            text = "searching..." if det is None else f"{CLASSES[det[0]]} {det[1]:.2f} ({stable.count}/{stable.need})"
            show_frame(last_boxed, text, (0, 200, 255))
        if confirmed is not None:
            return confirmed, last_raw, last_boxed
    return None, last_raw, last_boxed


def save_photos(photo_dir: Path, raw_bgr: np.ndarray | None, boxed_bgr: np.ndarray | None,
                best: Detection | None) -> str:
    """판정 순간 사진을 저장하고 bbox 사진의 파일 이름을 돌려준다. 사진이 없으면 빈 문자열.

    bbox 사진은 photo_dir에, 원본은 photo_dir/raw에 같은 이름으로 둔다 (원본은 재학습 데이터로 쓸 수 있다).
    """
    if raw_bgr is None or boxed_bgr is None:
        return ""
    raw_dir = photo_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    label = "X" if best is None else CLASSES[best[0]]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]   # 밀리초까지 넣어 같은 초의 사진이 덮이지 않게 한다
    name = f"{stamp}_{label}.jpg"
    cv2.imwrite(str(photo_dir / name), boxed_bgr)
    cv2.imwrite(str(raw_dir / name), raw_bgr)
    return name


# ---------------------------------------------------------------- 메인 루프
def handle_detect(model, cap, ser, log: JudgmentLog, args) -> None:
    """DETECT 한 번을 처리한다: 탐색 → 사진 저장 → 전송 → 기록."""
    started = time.monotonic()
    best, raw, boxed = search_until_stable(model, cap, args)
    msg = to_message(best)
    ser.write((msg + "\n").encode("ascii"))
    photo = save_photos(Path(args.photo_dir), raw, boxed, best)
    verdict = log.add(best, photo)
    shown = "X (검출 없음)" if best is None else f"{CLASSES[best[0]]} ({best[1]:.2f})"
    print(f"[{datetime.now():%H:%M:%S}] DETECT → {shown} → {verdict}, 전송: {msg}, "
          f"{time.monotonic() - started:.1f}초, 사진: {photo or '-'}")
    if args.show and boxed is not None:
        show_frame(boxed, f"RESULT: {shown}", (0, 0, 255))


def main() -> None:
    args = parse_args()
    import serial                      # pyserial
    from ultralytics import YOLO

    model = YOLO(args.model)
    check_model_names(model.names)
    warm_up(model)
    log = JudgmentLog(Path(args.csv))
    cap = open_camera(args.camera)     # 대기 중에는 카메라를 열어 두기만 하고 판정하지 않는다

    ser = serial.Serial(args.port, BAUD, timeout=0.1)
    time.sleep(PORT_WAIT_SEC)
    ser.reset_input_buffer()
    print(f"대기 중... (포트 {args.port}, 기록 {args.csv}, 끝내려면 Ctrl+C)")

    try:
        while True:
            line = ser.readline().decode("utf-8", errors="ignore").strip()
            if args.show:
                cv2.waitKey(1)         # 대기 중에도 창이 멈추지 않게 한다
            if line == "DETECT":
                handle_detect(model, cap, ser, log, args)
            elif line == "CLEAR":
                print(f"[{datetime.now():%H:%M:%S}] CLEAR → 대기")
    except KeyboardInterrupt:
        pass
    finally:
        ser.close()
        cap.release()
        cv2.destroyAllWindows()
        log.close()
        print("\n===== 판정 결과 =====")
        print(log.summary())


if __name__ == "__main__":
    main()
