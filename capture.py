"""데이터셋 촬영 도우미 (노트북 내장 카메라).

키 0~5: 해당 클래스 폴더에 사진 저장 (0=A_ok, 1=A_ng, 2=B_ok, 3=B_ng, 4=C_ok, 5=C_ng)
키 e: 빈 받침대 사진 저장 (판정 불가 X 확인용)
키 q: 종료

실행: conda activate myenv  →  python capture.py
사진은 이 파일과 같은 폴더의 dataset_raw/<클래스>/ 에 저장된다.
"""
from datetime import datetime
from pathlib import Path

import cv2

CAMERA_INDEX = 0                  # 노트북 내장 카메라. 안 열리면 1로 바꿔 본다
FRAME_W, FRAME_H = 1280, 720      # 시연 때도 같은 해상도로 찍는다
SAVE_DIR = Path(__file__).resolve().parent / "dataset_raw"
CLASSES = ["A_ok", "A_ng", "B_ok", "B_ng", "C_ok", "C_ng"]   # 데이터셋 yaml의 names 순서와 같게
WINDOW = "capture (0~5: save, e: empty, q: quit)"


def open_camera() -> cv2.VideoCapture:
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)   # Windows에서 카메라를 빨리 여는 방식
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
    if not cap.isOpened():
        raise RuntimeError(f"{CAMERA_INDEX}번 카메라를 열 수 없습니다. CAMERA_INDEX를 바꿔 보세요.")
    print("실제 해상도:", int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "x", int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    return cap


def save_frame(frame_bgr, folder_name: str) -> Path:
    """frame_bgr: (H, W, 3) uint8, BGR 순서. 파일 이름에 시각을 넣어 겹치지 않게 한다."""
    folder = SAVE_DIR / folder_name
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{folder_name}_{datetime.now():%Y%m%d_%H%M%S_%f}.jpg"
    cv2.imwrite(str(path), frame_bgr)
    return path


def main() -> None:
    key_to_folder = {ord(str(i)): name for i, name in enumerate(CLASSES)}
    key_to_folder[ord("e")] = "empty"
    counts = {name: 0 for name in key_to_folder.values()}

    cap = open_camera()
    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                print("카메라에서 사진을 읽지 못했습니다.")
                break
            cv2.imshow(WINDOW, frame_bgr)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key in key_to_folder:
                name = key_to_folder[key]
                save_frame(frame_bgr, name)
                counts[name] += 1
                print(f"저장: {name} ({counts[name]}장)")
    finally:
        cap.release()
        cv2.destroyAllWindows()

    print("이번에 찍은 장수:", counts)
    print("저장 위치:", SAVE_DIR)


if __name__ == "__main__":
    main()
