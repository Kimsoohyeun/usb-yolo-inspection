"""라벨이 있는 사진만 모아 YOLO 학습용 dataset/을 만든다 (train/val 나누기 + dataset.yaml).

- 원본(dataset_raw/)은 복사만 하고 바꾸지 않는다.
- 라벨은 labels_dir/<클래스>/<사진이름>.txt 에서 찾는다 (기본: autolabel/labels).
  직접 고친 라벨을 쓸 때는 그 폴더를 --labels로 준다.
- 클래스마다 같은 비율(기본 8:2)로 나눠 val에도 모든 클래스가 들어가게 한다.
- 라벨이 없는 사진은 넣지 않는다. 단자가 있는데 라벨이 없으면 모델이 "아무것도 없는 사진"으로 배우기 때문이다.

실행: python make_dataset.py            (다시 실행하면 dataset/을 새로 만든다)
"""
import argparse
import random
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
CLASSES = ["A_ok", "A_ng", "B_ok", "B_ng", "C_ok", "C_ng"]
SEED = 42


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default=str(HERE / "dataset_raw"))
    p.add_argument("--labels", default=str(HERE / "autolabel" / "labels"))
    p.add_argument("--out", default=str(HERE / "dataset"))
    p.add_argument("--val", type=float, default=0.2, help="val 비율")
    args = p.parse_args()
    raw, labels, out = Path(args.raw), Path(args.labels), Path(args.out)

    if out.exists():
        shutil.rmtree(out)          # 자동으로 만든 폴더만 지운다 (원본 dataset_raw는 건드리지 않는다)
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True)
        (out / "labels" / split).mkdir(parents=True)

    rng = random.Random(SEED)       # 다시 실행해도 같은 나눔이 나오게 고정
    print(f"{'클래스':6} {'train':>5} {'val':>4} {'라벨없음(제외)':>12}")
    for cls in CLASSES:
        pairs, skipped = [], 0
        for img in sorted((raw / cls).glob("*.jpg")):
            lab = labels / cls / (img.stem + ".txt")
            if lab.exists() and lab.read_text(encoding="utf-8").strip():
                pairs.append((img, lab))
            else:
                skipped += 1
        rng.shuffle(pairs)
        # 사진이 2장 이상이면 val에 최소 1장은 둔다. 0~1장이면 val 없이 모두 train으로.
        n_val = max(1, round(len(pairs) * args.val)) if len(pairs) >= 2 else 0
        for i, (img, lab) in enumerate(pairs):
            split = "val" if i < n_val else "train"
            shutil.copy2(img, out / "images" / split / img.name)
            shutil.copy2(lab, out / "labels" / split / lab.name)
        print(f"{cls:6} {len(pairs) - n_val:>5} {n_val:>4} {skipped:>12}")

    names = "\n".join(f"  {i}: {c}" for i, c in enumerate(CLASSES))
    yaml = (f"path: {out.as_posix()}\ntrain: images/train\nval: images/val\n\n"
            f"# 번호 순서는 아두이노 LED 표(0~5)와 같아야 한다\nnames:\n{names}\n")
    (out / "dataset.yaml").write_text(yaml, encoding="utf-8")
    print(f"\n만듦: {out / 'dataset.yaml'}")


if __name__ == "__main__":
    main()
