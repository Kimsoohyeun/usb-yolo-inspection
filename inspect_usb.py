"""USB 단자 불량 판별 - 파이썬 쪽.

흐름:
    대기 (카메라만 열어 둠)
    → 아두이노가 DETECT를 보내면 탐색 시작: 카메라 영상에서 YOLO 검출을 계속 돌린다.
    → 같은 클래스가 --stable 장 연속으로 검출되면 그 순간을 사진으로 남기고 판정을 확정한다.
      --timeout 초 안에 확정되지 않으면 X (판정 불가).
    → 번호(0~5) 또는 X를 아두이노로 보내고 CSV에 한 줄 기록한다.
    → 아두이노가 CLEAR를 보내면 다시 대기. Ctrl+C로 끝내면 정상·불량 개수를 출력한다.

물체가 센서를 지나 카메라 앞으로 오는 데 시간이 걸려도, 들어오는 순간까지 기다렸다가 판정한다.

판정 구역:
    화면에 다른 물체가 보여도 그것으로 판정하지 않게, 받침대 둘레(판정 구역) 안에 있고 단자 크기에 맞는 상자만 쓴다.
    받침대와 카메라를 고정한 뒤 처음 한 번 지정한다 (아두이노 없이 카메라만 있으면 된다):
        python inspect_usb.py --set-roi
    지정한 구역은 roi.json에 저장되고 다음 실행부터 자동으로 쓰인다. 지정하지 않으면 화면 전체를 본다.

실행 예:
    conda activate myenv
    python inspect_usb.py --port COM4 --model artifacts/final_yolo26s/best.pt --show
    흑백 카메라로 학습한 모델을 컬러 웹캠으로 시험할 때: --gray

먼저 아두이노 IDE·PlatformIO의 시리얼 모니터를 닫는다 (포트를 두 프로그램이 함께 쓸 수 없다).
"""
import argparse
import csv
import json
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
ROI_FILE = HERE / "roi.json"    # --set-roi로 지정한 판정 구역을 저장하는 파일. 카메라나 받침대를 옮기면 다시 지정한다

Detection = tuple[int, float]   # (클래스 번호, 신뢰도)
Box = tuple[float, float, float, float]   # 상자 (x1, y1, x2, y2), 픽셀
Roi = tuple[float, float, float, float]   # 판정 구역 (x1, y1, x2, y2), 화면 가로·세로에 대한 비율 0~1
FULL_FRAME: Roi = (0.0, 0.0, 1.0, 1.0)    # 판정 구역을 지정하지 않았을 때: 화면 전체


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="USB 단자 불량 판별 (아두이노 + YOLO)")
    p.add_argument("--port", help="아두이노 포트, 예: COM4 (--set-roi일 때는 필요 없다)")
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
    p.add_argument("--show", action="store_true", help="카메라 영상과 상태·판정·집계를 한 창으로 보여 준다 (창에서 q: 종료)")
    p.add_argument("--set-roi", action="store_true",
                   help="카메라 화면에서 판정 구역(받침대 둘레)을 마우스로 지정해 roi.json에 저장하고 끝낸다")
    p.add_argument("--roi", type=float, nargs=4, metavar=("X1", "Y1", "X2", "Y2"),
                   help="판정 구역을 직접 준다 (화면 비율 0~1). 주지 않으면 roi.json, 그것도 없으면 화면 전체")
    p.add_argument("--min-area", type=float, default=0.1,
                   help="상자 넓이가 화면의 이 %%보다 작으면 버린다 (학습 사진의 단자 상자는 0.23~3.09%%)")
    p.add_argument("--max-area", type=float, default=5.0, help="상자 넓이가 화면의 이 %%보다 크면 버린다")
    args = p.parse_args()
    if not args.set_roi and not args.port:
        p.error("--port가 필요합니다. 예: --port COM4")
    return args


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


def reject_reason(box: Box, img_w: int, img_h: int, roi: Roi,
                  min_area_pct: float, max_area_pct: float) -> str | None:
    """상자를 판정에 쓰지 않는 이유. 쓸 수 있으면 None.

    상자 중심이 판정 구역 밖이거나, 넓이(화면 대비 %)가 단자 크기 범위를 벗어나면 버린다.
    받침대 밖의 다른 물체가 단자로 잘못 검출돼도 판정에 끼어들지 못하게 한다.
    """
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2 / img_w, (y1 + y2) / 2 / img_h
    if not (roi[0] <= cx <= roi[2] and roi[1] <= cy <= roi[3]):
        return "구역 밖"
    area_pct = (x2 - x1) * (y2 - y1) / (img_w * img_h) * 100
    if not (min_area_pct <= area_pct <= max_area_pct):
        return f"크기 {area_pct:.2f}%"
    return None


def check_roi(values) -> Roi:
    """판정 구역 값 4개가 화면 비율 0~1이고 x1 < x2, y1 < y2인지 확인해 튜플로 돌려준다."""
    if len(values) != 4:
        raise ValueError(f"판정 구역은 값 4개(x1 y1 x2 y2)여야 합니다: {list(values)}")
    x1, y1, x2, y2 = (float(v) for v in values)
    if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
        raise ValueError(f"판정 구역이 잘못됐습니다: {list(values)}\n"
                         "화면 비율 0~1로 x1 < x2, y1 < y2 여야 합니다.")
    return (x1, y1, x2, y2)


def load_roi(cli_roi: list[float] | None, path: Path) -> tuple[Roi, str]:
    """판정 구역과 그 출처. --roi가 먼저이고, 없으면 roi.json, 그것도 없으면 화면 전체."""
    if cli_roi is not None:
        return check_roi(cli_roi), "--roi"
    if path.exists():
        return check_roi(json.loads(path.read_text(encoding="utf-8"))["roi"]), path.name
    return FULL_FRAME, "미설정"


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
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 800)   # 학습 사진(1280x800)과 같은 크기
    if not cap.isOpened():
        raise RuntimeError(f"{index}번 카메라를 열 수 없습니다.")
    ok, frame = cap.read()             # 요청한 크기를 카메라가 받아들였는지 실제 사진으로 확인한다
    size = f"{frame.shape[1]}x{frame.shape[0]}" if ok else "읽기 실패"
    print(f"카메라 {index}번 실제 해상도: {size}" + ("" if size == "1280x800" else "  ← 학습 사진(1280x800)과 다릅니다"))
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


def draw_roi(image_bgr: np.ndarray, roi: Roi) -> None:
    """판정 구역을 노란 사각형으로 그린다 (화면 전체일 때는 그리지 않는다). image_bgr: (H, W, 3) uint8, 그 위에 바로 그린다."""
    if roi == FULL_FRAME:
        return
    h, w = image_bgr.shape[:2]
    cv2.rectangle(image_bgr, (int(roi[0] * w), int(roi[1] * h)),
                  (int(roi[2] * w) - 1, int(roi[3] * h) - 1), (0, 255, 255), 2)


def top_detection(model, image_bgr: np.ndarray, conf: float, roi: Roi, min_area_pct: float,
                  max_area_pct: float) -> tuple[Detection | None, np.ndarray, list[str]]:
    """사진 한 장에서 판정에 쓸 검출 하나를 고른다.

    반환: (판정 구역 안에 있고 크기가 맞는 검출 중 신뢰도가 가장 높은 것 또는 None,
           모든 bbox와 판정 구역을 그린 (H, W, 3) BGR 사진,
           조건에 맞지 않아 버린 검출마다 그 이유)
    """
    result = model.predict(image_bgr, conf=conf, imgsz=IMGSZ, verbose=False)[0]
    img_h, img_w = image_bgr.shape[:2]
    dets, ignored = [], []
    for c, s, box in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist(), result.boxes.xyxy.tolist()):
        reason = reject_reason(box, img_w, img_h, roi, min_area_pct, max_area_pct)
        if reason is None:
            dets.append((int(c), float(s)))
        else:
            ignored.append(f"{CLASSES[int(c)]} {s:.2f} ({reason})")
    boxed_bgr = result.plot()      # ultralytics가 bbox·클래스·신뢰도를 그려 BGR 배열로 돌려준다 (버린 상자도 보인다)
    draw_roi(boxed_bgr, roi)
    return (max(dets, key=lambda d: d[1]) if dets else None), boxed_bgr, ignored


def warm_up(model) -> None:
    """첫 판정은 GPU 준비 때문에 몇 초 걸리므로, 대기 상태에 들어가기 전에 빈 사진으로 한 번 돌려 둔다."""
    blank_bgr = np.zeros((800, 1280, 3), np.uint8)
    model.predict(blank_bgr, imgsz=IMGSZ, verbose=False)


class Screen:
    """--show 창. 왼쪽에 카메라 영상(bbox와 판정 구역), 오른쪽에 상태·마지막 판정·집계·최근 기록을 보여 준다.

    cv2.putText는 한글을 그리지 못하므로 오른쪽 칸은 PIL로 그린다. 창에서 q나 Esc를 누르거나 창을 닫으면 끝낸다.
    """
    WINDOW = "USB inspect"
    VIDEO_W, PANEL_W = 960, 380
    # 색은 PIL 기준 (R, G, B)
    VERDICT_RGB = {"정상": (90, 210, 110), "불량": (240, 80, 80), "판정불가": (170, 170, 170)}
    STATE_RGB = {"대기 중": (170, 170, 170), "탐색 중": (255, 180, 40)}
    TEXT_RGB, DIM_RGB, BG_RGB = (235, 235, 235), (140, 140, 140), (28, 28, 30)

    def __init__(self, info: str):
        from PIL import ImageFont      # ultralytics를 설치하면 함께 들어온다

        def font(size: int, bold: bool = False):
            try:
                return ImageFont.truetype("malgunbd.ttf" if bold else "malgun.ttf", size)   # Windows의 맑은 고딕
            except OSError:
                return ImageFont.load_default()
        self.f_small, self.f_mid, self.f_big = font(18), font(22, True), font(46, True)
        self.info = info                       # 맨 아래에 적을 한 줄 (포트, 종료 방법)
        self.last: tuple[str, str, str] | None = None   # 마지막 판정: (큰 글씨, 작은 글씨, 정상/불량/판정불가)
        self.history: list[tuple[str, str]] = []        # 최근 판정: (한 줄, 정상/불량/판정불가), 새것이 앞

    def add_result(self, best: Detection | None, verdict: str) -> None:
        """확정된 판정을 오른쪽 칸에 올린다."""
        now = datetime.now().strftime("%H:%M:%S")
        if best is None:
            self.last = ("판정 불가", f"X · {now}", verdict)
            line = f"{now}   X       판정불가"
        else:
            name, kind, _ = class_info(best[0])
            self.last = (f"{kind}타입 {verdict}", f"{name} · 신뢰도 {best[1]:.2f} · {now}", verdict)
            line = f"{now}   {name}   {verdict}   {best[1]:.2f}"
        self.history = [(line, verdict)] + self.history[:6]

    def draw(self, image_bgr: np.ndarray, state: str, seeing: str, ignored: list[str], counts: dict[str, int]) -> None:
        """image_bgr: bbox를 그린 (H, W, 3) uint8 사진. state: 대기 중 / 탐색 중 / 결과 표시. seeing: 지금 판정에 쓰는 검출."""
        from PIL import Image, ImageDraw

        h, w = image_bgr.shape[:2]
        video = cv2.resize(image_bgr, (self.VIDEO_W, round(self.VIDEO_W * h / w)))
        panel = Image.new("RGB", (self.PANEL_W, video.shape[0]), self.BG_RGB)
        d = ImageDraw.Draw(panel)
        x, y = 22, 18

        def title(text: str) -> None:
            nonlocal y
            d.text((x, y), text, font=self.f_small, fill=self.DIM_RGB)
            y += 26

        title("상태")
        state_rgb = self.VERDICT_RGB[self.last[2]] if state == "결과 표시" and self.last else self.STATE_RGB.get(state, self.TEXT_RGB)
        d.text((x, y), state, font=self.f_mid, fill=state_rgb)
        y += 44
        title("지금 보이는 단자 (판정 구역 안)")
        d.text((x, y), seeing, font=self.f_mid, fill=self.TEXT_RGB)
        y += 34
        for text in ignored[:2]:               # 판정 구역 밖이거나 크기가 맞지 않아 쓰지 않는 상자
            d.text((x, y), f"제외: {text}", font=self.f_small, fill=self.DIM_RGB)
            y += 24
        y = max(y + 12, 208)
        d.line((x, y, self.PANEL_W - x, y), fill=(70, 70, 70))
        y += 14
        title("마지막 판정")
        if self.last is None:
            d.text((x, y), "아직 없음", font=self.f_mid, fill=self.DIM_RGB)
        else:
            d.text((x, y), self.last[0], font=self.f_big, fill=self.VERDICT_RGB[self.last[2]])
            d.text((x, y + 62), self.last[1], font=self.f_small, fill=self.TEXT_RGB)
        y += 104
        d.line((x, y, self.PANEL_W - x, y), fill=(70, 70, 70))
        y += 14
        title("집계")
        cx = x
        for verdict in ("정상", "불량", "판정불가"):
            text = f"{verdict} {counts.get(verdict, 0)}"
            d.text((cx, y), text, font=self.f_mid, fill=self.VERDICT_RGB[verdict])
            cx += int(d.textlength(text, font=self.f_mid)) + 22
        y += 48
        title("최근 기록")
        for line, verdict in self.history:
            if y > video.shape[0] - 58:
                break
            d.text((x, y), line, font=self.f_small, fill=self.VERDICT_RGB[verdict])
            y += 24
        d.text((x, video.shape[0] - 32), self.info, font=self.f_small, fill=self.DIM_RGB)

        panel_bgr = np.ascontiguousarray(np.asarray(panel)[:, :, ::-1])
        cv2.imshow(self.WINDOW, np.hstack([video, panel_bgr]))
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27) or cv2.getWindowProperty(self.WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            raise KeyboardInterrupt        # Ctrl+C와 같게 처리해 집계를 출력하고 끝낸다


class LineReader:
    """시리얼에서 완성된 줄만 꺼낸다. 읽는 시간이 짧아 줄 중간에서 끊겨도 다음에 이어 붙인다."""

    def __init__(self, ser):
        self.ser = ser
        self.buf = b""

    def read(self) -> list[str]:
        self.buf += self.ser.read(max(self.ser.in_waiting, 1))    # 온 것이 없으면 ser.timeout만큼만 기다린다
        *lines, self.buf = self.buf.split(b"\n")
        return [line.decode("utf-8", errors="ignore").strip() for line in lines]


def search_until_stable(model, cap, args, screen: Screen | None = None,
                        counts: dict[str, int] | None = None,
                        ) -> tuple[Detection | None, np.ndarray | None, np.ndarray | None, list[str]]:
    """DETECT 이후 물체가 카메라에 잡혀 판정이 안정될 때까지 검출을 반복한다.

    판정 구역(args.roi) 밖이거나 크기가 맞지 않는 상자는 세지 않는다.
    반환: (확정된 검출 또는 None, 마지막 원본 사진, 같은 사진에 bbox를 그린 것, 마지막 사진에서 버린 검출과 이유).
          사진은 (H, W, 3) BGR 또는 None.
    """
    stable = StableDetector(args.stable)
    deadline = time.monotonic() + args.timeout
    last_raw, last_boxed, ignored = None, None, []
    while time.monotonic() < deadline:
        frame = grab_fresh_frame(cap)
        if frame is None:
            continue
        last_raw = to_model_input(frame, args.gray)
        det, last_boxed, ignored = top_detection(model, last_raw, args.conf, args.roi, args.min_area, args.max_area)
        confirmed = stable.update(det)
        if screen is not None:
            seeing = "없음" if det is None else f"{CLASSES[det[0]]} {det[1]:.2f}  ({stable.count}/{stable.need})"
            screen.draw(last_boxed, "탐색 중", seeing, ignored, counts or {})
        if confirmed is not None:
            return confirmed, last_raw, last_boxed, ignored
    return None, last_raw, last_boxed, ignored


def set_roi(cap: cv2.VideoCapture, gray: bool, path: Path) -> None:
    """카메라 화면에서 판정 구역을 마우스로 끌어 지정하고 path에 저장한다 (화면 비율이라 해상도가 달라도 쓸 수 있다)."""
    frame = None
    for _ in range(10):            # 카메라가 밝기를 맞출 때까지 처음 몇 장은 버린다
        frame = grab_fresh_frame(cap)
    if frame is None:
        raise RuntimeError("카메라에서 사진을 읽지 못했습니다.")
    image_bgr = to_model_input(frame, gray)
    print("받침대 둘레를 마우스로 끌어 사각형을 그리고 Enter(또는 Space)를 누르세요. 취소는 c.")
    x, y, w, h = cv2.selectROI("set ROI: drag around the stand, ENTER = save, c = cancel", image_bgr,
                               showCrosshair=False)
    if w == 0 or h == 0:
        print("판정 구역을 지정하지 않았습니다. 저장하지 않고 끝냅니다.")
        return
    img_h, img_w = image_bgr.shape[:2]
    roi = check_roi([round(v, 4) for v in (x / img_w, y / img_h, (x + w) / img_w, (y + h) / img_h)])
    path.write_text(json.dumps({"roi": list(roi)}) + "\n", encoding="utf-8")
    print(f"판정 구역 저장: x {roi[0]:.2f}~{roi[2]:.2f}, y {roi[1]:.2f}~{roi[3]:.2f} → {path}")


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
def handle_detect(model, cap, ser, log: JudgmentLog, args, screen: Screen | None = None) -> None:
    """DETECT 한 번을 처리한다: 탐색 → 사진 저장 → 전송 → 기록."""
    started = time.monotonic()
    best, raw, boxed, ignored = search_until_stable(model, cap, args, screen, log.counts)
    msg = to_message(best)
    ser.write((msg + "\n").encode("ascii"))
    photo = save_photos(Path(args.photo_dir), raw, boxed, best)
    verdict = log.add(best, photo)
    shown = "X (검출 없음)" if best is None else f"{CLASSES[best[0]]} ({best[1]:.2f})"
    print(f"[{datetime.now():%H:%M:%S}] DETECT → {shown} → {verdict}, 전송: {msg}, "
          f"{time.monotonic() - started:.1f}초, 사진: {photo or '-'}")
    if ignored:
        # 진짜 단자가 여기 나오면 판정 구역(--set-roi)이나 크기 범위(--min-area, --max-area)를 고친다.
        print(f"    판정에 쓰지 않은 상자: {', '.join(ignored)}")
    if screen is not None:
        screen.add_result(best, verdict)


def main() -> None:
    args = parse_args()
    if args.set_roi:                   # 판정 구역만 지정하고 끝낸다 (모델·아두이노 없이 카메라만 쓴다)
        cap = open_camera(args.camera)
        try:
            set_roi(cap, args.gray, ROI_FILE)
        finally:
            cap.release()
            cv2.destroyAllWindows()
        return
    args.roi, roi_source = load_roi(args.roi, ROI_FILE)
    if args.roi == FULL_FRAME:
        print("판정 구역: 화면 전체 (미설정). 받침대만 보게 하려면 먼저 python inspect_usb.py --set-roi")
    else:
        print(f"판정 구역: x {args.roi[0]:.2f}~{args.roi[2]:.2f}, y {args.roi[1]:.2f}~{args.roi[3]:.2f} ({roi_source})")
    print(f"상자 넓이: 화면의 {args.min_area}~{args.max_area}% 만 판정에 쓴다")

    import serial                      # pyserial
    from ultralytics import YOLO

    model = YOLO(args.model)
    check_model_names(model.names)
    warm_up(model)
    log = JudgmentLog(Path(args.csv))
    cap = open_camera(args.camera)     # 대기 중에는 판정하지 않는다 (--show면 영상만 보여 준다)
    screen = Screen(f"포트 {args.port} · 카메라 {args.camera}번 · q: 종료") if args.show else None

    # --show일 때는 영상이 끊기지 않게 시리얼을 짧게만 기다린다.
    ser = serial.Serial(args.port, BAUD, timeout=0.01 if args.show else 0.1)
    time.sleep(PORT_WAIT_SEC)
    ser.reset_input_buffer()
    reader = LineReader(ser)
    print(f"대기 중... (포트 {args.port}, 기록 {args.csv}, 끝내려면 Ctrl+C" + (" 또는 창에서 q)" if args.show else ")"))

    state = "대기 중"
    try:
        while True:
            for line in reader.read():
                if line == "DETECT":
                    handle_detect(model, cap, ser, log, args, screen)
                    state = "결과 표시"        # 아두이노가 LED로 결과를 보여 주는 동안
                elif line == "CLEAR":
                    print(f"[{datetime.now():%H:%M:%S}] CLEAR → 대기")
                    state = "대기 중"
            if screen is not None:
                ok, frame = cap.read()
                if not ok:
                    continue
                # 과제 조건: DETECT를 받았을 때만 판정한다. 여기서는 YOLO를 돌리지 않고 영상과 판정 구역만 보여 준다.
                view = to_model_input(frame, args.gray)
                draw_roi(view, args.roi)
                screen.draw(view, state, "DETECT를 기다리는 중", [], log.counts)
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
