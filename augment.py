"""오프라인 데이터 증강: train 사진만 늘려 클래스마다 목표 장수(기본 300장)로 맞춘다 (클래스 불균형 해결).

- val은 건드리지 않는다. 같은 사진의 변형본이 val에 들어가면 mAP50이 실제보다 높게 나오기 때문이다.
- make_dataset.py로 dataset/을 만든 뒤 실행한다. 다시 실행하면 이전 증강본(_aug)을 지우고 새로 만든다.
- 상자(라벨)도 같은 변환을 적용해 함께 옮긴다.

고른 변형과 이유 (이 과제의 데이터에 맞춘 것)
  - 밝기·대비·감마: 시연 때 조명이 조금 달라져도 버티게 한다.
  - 약한 흐림·흔들림 블러: 손으로 들고 찍어 생기는 흔들림을 흉내 낸다.
  - 노이즈, JPEG 압축: 웹캠 화질 차이.
  - 좌우 뒤집기: 왼쪽 막힘 ↔ 오른쪽 막힘이 서로 바뀌는 것이라 불량 판정에 문제없다.
  - 작은 회전(±12°)·크기(±10%)·이동: 손 각도와 거리 차이.
  쓰지 않는 변형
  - 색조(hue) 바꾸기: 휴지의 흰색과 단자 색이 바뀌면 불량 단서가 흐려진다.
  - 상하 뒤집기: B타입은 위아래 모양이 달라 다른 물건처럼 보이게 된다.
  - 큰 크기 변화: C타입은 크기도 구분 단서다.

실행: python augment.py            (목표 장수 바꾸기: --target 200)
"""
import argparse
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
CLASSES = ["A_ok", "A_ng", "B_ok", "B_ng", "C_ok", "C_ng"]
AUG_TAG = "_aug"


# ---------------------------------------------------------------- 상자 변환 도우미
def yolo_to_xyxy(line: str, w: int, h: int) -> tuple[int, np.ndarray]:
    cls, cx, cy, bw, bh = line.split()
    cx, cy, bw, bh = float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
    return int(cls), np.array([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2])


def xyxy_to_yolo(cls: int, box: np.ndarray, w: int, h: int) -> str:
    x1, y1, x2, y2 = box
    return f"{cls} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"


def affine_box(box: np.ndarray, M: np.ndarray) -> np.ndarray:
    """상자 네 꼭짓점을 변환한 뒤 감싸는 사각형."""
    x1, y1, x2, y2 = box
    pts = np.array([[x1, y1, 1], [x2, y1, 1], [x1, y2, 1], [x2, y2, 1]]).T   # (3, 4)
    out = M @ pts                                                              # (2, 4)
    return np.array([out[0].min(), out[1].min(), out[0].max(), out[1].max()])


# ---------------------------------------------------------------- 변형 하나 만들기
def augment(img_bgr: np.ndarray, box: np.ndarray, rng: random.Random):
    """img_bgr: (H, W, 3) uint8. 변형한 사진과 상자를 돌려준다. 상자가 사진 밖으로 많이 나가면 None."""
    h, w = img_bgr.shape[:2]
    img = img_bgr

    # 1) 기하 변형: 좌우 뒤집기 + 작은 회전·크기·이동 (상자도 같이 옮긴다)
    if rng.random() < 0.5:
        img = cv2.flip(img, 1)
        box = np.array([w - box[2], box[1], w - box[0], box[3]])
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2     # 단자를 중심으로 돌려 화면 밖으로 덜 나가게 한다
    M = cv2.getRotationMatrix2D((cx, cy), rng.uniform(-12, 12), rng.uniform(0.9, 1.1))
    M[0, 2] += rng.uniform(-0.05, 0.05) * w
    M[1, 2] += rng.uniform(-0.05, 0.05) * h
    img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)
    new_box = affine_box(box, M)
    clipped = np.clip(new_box, [0, 0, 0, 0], [w, h, w, h])
    area = lambda b: max(b[2] - b[0], 0) * max(b[3] - b[1], 0)
    if area(clipped) < 0.8 * area(new_box):                    # 단자가 20% 넘게 잘리면 버린다
        return None
    box = clipped

    # 2) 밝기·대비·감마
    alpha, beta = rng.uniform(0.75, 1.25), rng.uniform(-25, 25)
    img = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)
    if rng.random() < 0.4:
        gamma = rng.uniform(0.8, 1.25)
        table = ((np.arange(256) / 255.0) ** gamma * 255).astype(np.uint8)
        img = cv2.LUT(img, table)

    # 3) 흐림 (손 흔들림 흉내) — 셋 중 하나만
    r = rng.random()
    if r < 0.2:
        img = cv2.GaussianBlur(img, (5, 5), 0)
    elif r < 0.35:
        k = rng.choice([5, 7, 9])
        kernel = np.zeros((k, k), np.float32)
        if rng.random() < 0.5:
            kernel[k // 2, :] = 1.0 / k          # 가로 흔들림
        else:
            kernel[:, k // 2] = 1.0 / k          # 세로 흔들림
        img = cv2.filter2D(img, -1, kernel)

    # 4) 노이즈
    if rng.random() < 0.3:
        noise = np.random.default_rng(rng.randrange(1 << 30)).normal(0, rng.uniform(3, 8), img.shape)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    # 5) JPEG 재압축 (웹캠 화질 차이)
    if rng.random() < 0.3:
        ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(55, 85)])
        img = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return img, box


# ---------------------------------------------------------------- 실행
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default=str(HERE / "dataset"))
    p.add_argument("--target", type=int, default=300, help="train에서 클래스마다 맞출 장수 (원본 포함)")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    img_dir, lab_dir = Path(args.dataset) / "images" / "train", Path(args.dataset) / "labels" / "train"

    # 이전 증강본 지우기 (다시 실행해도 같은 결과)
    for f in list(img_dir.glob(f"*{AUG_TAG}*")) + list(lab_dir.glob(f"*{AUG_TAG}*")):
        f.unlink()

    by_class = defaultdict(list)
    for lab in sorted(lab_dir.glob("*.txt")):
        line = lab.read_text(encoding="utf-8").strip().splitlines()[0]
        by_class[int(line.split()[0])].append(lab)

    rng = random.Random(args.seed)
    print(f"{'클래스':6} {'원본':>4} {'증강':>4} {'합계':>4}")
    for cls_id, name in enumerate(CLASSES):
        labels = by_class.get(cls_id, [])
        need = args.target - len(labels)
        made, tries = 0, 0
        while made < need and labels and tries < need * 5:
            tries += 1
            lab = labels[made % len(labels)]          # 원본을 고르게 돌아가며 쓴다
            img = cv2.imread(str(img_dir / (lab.stem + ".jpg")))
            h, w = img.shape[:2]
            _, box = yolo_to_xyxy(lab.read_text(encoding="utf-8").strip().splitlines()[0], w, h)
            out = augment(img, box, rng)
            if out is None:
                continue
            aug_img, aug_box = out
            stem = f"{lab.stem}{AUG_TAG}{made:03d}"
            cv2.imwrite(str(img_dir / f"{stem}.jpg"), aug_img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            (lab_dir / f"{stem}.txt").write_text(xyxy_to_yolo(cls_id, aug_box, w, h) + "\n", encoding="utf-8")
            made += 1
        print(f"{name:6} {len(labels):>4} {made:>4} {len(labels) + made:>4}")


if __name__ == "__main__":
    main()
