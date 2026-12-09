"""자동 라벨링: YOLO-World로 사진 속 USB 단자 위치를 찾아 YOLO 형식 라벨(.txt)을 만든다.

- 원본 사진(dataset_raw/)은 읽기만 하고 바꾸지 않는다.
- 클래스는 폴더 이름(A_ok, A_ng, ...)으로 정하고, 위치(상자)만 YOLO-World가 찾는다. 사진 한 장 = 단자 하나.
- 결과: autolabel/labels/<클래스>/<사진이름>.txt, autolabel/report.csv, autolabel/review/ (상자를 그린 확인용 이미지)
- 상자를 못 찾았거나 크기가 이상한 사진은 라벨을 만들지 않고 report.csv에 표시한다 → 직접 라벨링한다.

실행: conda activate myenv  →  python autolabel.py
2차 (부트스트랩): 1차 라벨로 학습한 '단자 위치 전용' 모델로, 아직 라벨이 없는 사진만 다시 찾는다.
    python autolabel.py --model <단자위치모델.pt> --only-missing
"""
import argparse
import csv
from pathlib import Path

import cv2
from ultralytics import YOLO, YOLOWorld

HERE = Path(__file__).resolve().parent
RAW_DIR = HERE / "dataset_raw"
OUT_DIR = HERE / "autolabel"
CLASSES = ["A_ok", "A_ng", "B_ok", "B_ng", "C_ok", "C_ng"]     # 번호 = 이 순서 (dataset.yaml names와 같게)
PROMPTS = ["usb plug", "usb connector", "usb cable connector"]
WORLD_MODEL = "yolov8x-worldv2.pt"     # 처음 실행할 때 ultralytics가 자동으로 받는다
CONF_MIN = 0.05                        # 작은 단자도 놓치지 않게 낮게 잡고, 아래 크기 조건으로 거른다
IMGSZ = 1280                           # 단자가 작아서 큰 입력 크기로 찾는다
MAX_AREA_RATIO = 0.06                  # 사진 넓이의 6%보다 큰 상자는 손·얼굴 등으로 보고 버린다
MIN_SIDE_PX = 8                        # 한 변이 이보다 작은 상자는 잡음으로 보고 버린다
PAD_RATIO = 0.10                       # 단자가 상자에서 잘리지 않게 상자를 10% 넓힌다


def pick_box(boxes_xyxy: list[list[float]], confs: list[float], img_w: int, img_h: int):
    """후보 상자 중 크기 조건을 통과한 것 가운데 신뢰도가 가장 높은 것. 없으면 None."""
    best = None
    for (x1, y1, x2, y2), conf in zip(boxes_xyxy, confs):
        w, h = x2 - x1, y2 - y1
        if min(w, h) < MIN_SIDE_PX or (w * h) / (img_w * img_h) > MAX_AREA_RATIO:
            continue
        if best is None or conf > best[1]:
            best = ((x1, y1, x2, y2), conf)
    return best


def to_yolo_line(class_id: int, xyxy, img_w: int, img_h: int) -> str:
    """픽셀 좌표 상자 → YOLO 형식 한 줄 'class cx cy w h' (0~1로 정규화, 여유 PAD_RATIO 포함)."""
    x1, y1, x2, y2 = xyxy
    w, h = (x2 - x1) * (1 + PAD_RATIO), (y2 - y1) * (1 + PAD_RATIO)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    x1, x2 = max(cx - w / 2, 0), min(cx + w / 2, img_w)
    y1, y2 = max(cy - h / 2, 0), min(cy + h / 2, img_h)
    return (f"{class_id} {(x1 + x2) / 2 / img_w:.6f} {(y1 + y2) / 2 / img_h:.6f} "
            f"{(x2 - x1) / img_w:.6f} {(y2 - y1) / img_h:.6f}")


def load_model(model_path: str | None):
    """기본은 YOLO-World(글로 찾기). 경로를 주면 직접 학습한 단자 위치 모델을 쓴다."""
    if model_path is None:
        model = YOLOWorld(WORLD_MODEL)
        model.set_classes(PROMPTS)
        return model
    return YOLO(model_path)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=None, help="단자 위치 모델 .pt (없으면 YOLO-World)")
    p.add_argument("--only-missing", action="store_true", help="라벨이 아직 없는 사진만 처리한다")
    p.add_argument("--conf", type=float, default=CONF_MIN)
    args = p.parse_args()

    model = load_model(args.model)
    (OUT_DIR / "review").mkdir(parents=True, exist_ok=True)
    rows = []
    for class_id, cls in enumerate(CLASSES):
        label_dir = OUT_DIR / "labels" / cls
        label_dir.mkdir(parents=True, exist_ok=True)
        images = sorted((RAW_DIR / cls).glob("*.jpg"))
        for img_path in images:
            label_path = label_dir / (img_path.stem + ".txt")
            if args.only_missing and label_path.exists():
                rows.append([cls, img_path.name, "찾음(이전)", "", ""])
                continue
            img_bgr = cv2.imread(str(img_path))          # (H, W, 3) uint8 BGR
            img_h, img_w = img_bgr.shape[:2]
            res = model.predict(img_bgr, conf=args.conf, imgsz=IMGSZ, verbose=False)[0]
            best = pick_box(res.boxes.xyxy.tolist(), res.boxes.conf.tolist(), img_w, img_h)
            if best is None:
                label_path.unlink(missing_ok=True)
                rows.append([cls, img_path.name, "없음", "", ""])
                continue
            xyxy, conf = best
            label_path.write_text(to_yolo_line(class_id, xyxy, img_w, img_h) + "\n", encoding="utf-8")
            rows.append([cls, img_path.name, "찾음", f"{conf:.3f}", " ".join(f"{v:.0f}" for v in xyxy)])
            # 확인용: 상자와 신뢰도를 그린 작은 이미지 (원본은 건드리지 않는다)
            vis = img_bgr.copy()
            p1, p2 = (int(xyxy[0]), int(xyxy[1])), (int(xyxy[2]), int(xyxy[3]))
            cv2.rectangle(vis, p1, p2, (0, 255, 0), 3)
            cv2.putText(vis, f"{cls} {conf:.2f}", (p1[0], max(p1[1] - 10, 30)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
            cv2.imwrite(str(OUT_DIR / "review" / img_path.name), cv2.resize(vis, (640, 360)))
        found = sum(1 for r in rows if r[0] == cls and r[2].startswith("찾음"))
        print(f"{cls}: {found}/{len(images)} 찾음")

    with open(OUT_DIR / "report.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["클래스", "사진", "결과", "신뢰도", "상자(x1 y1 x2 y2)"])
        w.writerows(rows)
    missing = sum(1 for r in rows if r[2] == "없음")
    print(f"전체 {len(rows)}장 중 못 찾음 {missing}장 → autolabel/report.csv 확인")


if __name__ == "__main__":
    main()
