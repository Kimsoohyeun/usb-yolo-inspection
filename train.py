"""최종 6클래스 판정 모델 학습 (YOLO26s).

실행: conda activate myenv  →  python train.py
결과: runs/final_yolo26s/ (best.pt, results.csv, confusion_matrix.png 등)
      끝나면 artifacts/final_yolo26s/ 로 주요 파일을 모은다.

Windows에서는 데이터 로더가 새 프로세스로 이 파일을 다시 읽으므로, 실행 코드는 반드시 main() 안에 둔다.
"""
import shutil
from pathlib import Path

from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
DATA = HERE / "dataset" / "dataset.yaml"
RUN_DIR = HERE / "runs"
RUN_NAME = "final_yolo26s"
ARTIFACT_DIR = HERE / "artifacts" / RUN_NAME

IMGSZ = 1024    # 작은 C타입 단자 때문에 기본(640)보다 크게. 1280은 8GB GPU에서 메모리가 넘쳐 느려졌다
                # inspect_usb.py의 판정도 같은 크기로 한다


def main() -> None:
    model = YOLO("yolo26s.pt")     # 사전학습 가중치 (처음 실행 때 자동으로 받는다)
    model.train(
        data=str(DATA),
        epochs=60, patience=15,     # 15 epoch 동안 나아지지 않으면 일찍 멈춘다
        imgsz=IMGSZ, batch=8, workers=4, cache="ram",
        project=str(RUN_DIR), name=RUN_NAME, exist_ok=True,
        # 학습 중 변형 (augment.py의 오프라인 증강과 같은 원칙)
        fliplr=0.5, flipud=0.0,     # 좌우만 뒤집는다. B타입은 위아래 모양이 달라 상하 뒤집기는 끈다
        degrees=10, scale=0.1,      # 손 각도 정도만. C는 크기도 구분 단서라 크기 변화는 작게
        hsv_h=0.0, hsv_s=0.3, hsv_v=0.4,   # 색조는 그대로(휴지의 흰색 유지), 밝기 변화는 허용
        close_mosaic=10,            # 마지막 10 epoch은 mosaic 없이: 시연처럼 사진 한 장에 단자 하나
        seed=42,
    )

    # 학습이 끝나면 val 데이터로 다시 평가하고 주요 결과를 artifacts에 모은다.
    best = RUN_DIR / RUN_NAME / "weights" / "best.pt"
    metrics = YOLO(str(best)).val(data=str(DATA), imgsz=IMGSZ, project=str(RUN_DIR), name=f"{RUN_NAME}_val",
                                  exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, ARTIFACT_DIR / "best.pt")
    shutil.copy2(DATA, ARTIFACT_DIR / "dataset.yaml")
    shutil.copy2(__file__, ARTIFACT_DIR / "train.py")
    for folder in (RUN_DIR / RUN_NAME, RUN_DIR / f"{RUN_NAME}_val"):
        for f in folder.glob("*"):
            if f.suffix in (".png", ".jpg", ".csv", ".yaml") and f.is_file():
                shutil.copy2(f, ARTIFACT_DIR / (f"val_{f.name}" if folder.name.endswith("_val") else f.name))
    print(f"mAP50 = {metrics.box.map50:.4f}, mAP50-95 = {metrics.box.map:.4f}")
    for i, name in metrics.names.items():
        print(f"  {name}: mAP50 {metrics.box.ap50[i]:.4f}")
    print("모은 위치:", ARTIFACT_DIR)


if __name__ == "__main__":
    main()
