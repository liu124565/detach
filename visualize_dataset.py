from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2


DEFAULT_NAMES = [
    "missing_hole",
    "mouse_bite",
    "open_circuit",
    "short",
    "spur",
    "spurious_copper",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize YOLO dataset with cv2 bounding boxes")
    parser.add_argument("--dataset", default="dataset/deeppcb_yolo", help="Dataset root path")
    parser.add_argument("--split", default="train", choices=["train", "val"], help="Dataset split")
    parser.add_argument("--count", type=int, default=30, help="Number of images to show")
    parser.add_argument("--shuffle", action="store_true", help="Shuffle image order")
    parser.add_argument("--save-dir", default="", help="Optional directory to save visualized images")
    parser.add_argument("--names", default=",".join(DEFAULT_NAMES), help="Comma-separated class names")
    parser.add_argument("--window", default="1280x720", help="Window size like 1280x720")
    return parser.parse_args()


def load_names(raw: str) -> list[str]:
    items = [x.strip() for x in raw.split(",") if x.strip()]
    return items or DEFAULT_NAMES


def list_images(dataset: Path, split: str) -> list[Path]:
    img_dir = dataset / "images" / split
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    if not img_dir.exists():
        raise FileNotFoundError(f"Image directory not found: {img_dir}")
    items = [p for p in sorted(img_dir.iterdir()) if p.suffix.lower() in exts]
    if not items:
        raise FileNotFoundError(f"No images found in {img_dir}")
    return items


def load_labels(label_path: Path) -> list[tuple[int, float, float, float, float]]:
    if not label_path.exists():
        return []
    labels = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        cls_id = int(float(parts[0]))
        xc, yc, bw, bh = map(float, parts[1:5])
        labels.append((cls_id, xc, yc, bw, bh))
    return labels


def color_for_class(cls_id: int) -> tuple[int, int, int]:
    palette = [
        (255, 99, 71),
        (50, 205, 50),
        (0, 191, 255),
        (238, 130, 238),
        (255, 215, 0),
        (255, 140, 0),
        (173, 216, 230),
        (154, 205, 50),
    ]
    return palette[cls_id % len(palette)]


def draw_boxes(image, labels, names):
    h, w = image.shape[:2]
    vis = image.copy()
    for cls_id, xc, yc, bw, bh in labels:
        x1 = int((xc - bw / 2) * w)
        y1 = int((yc - bh / 2) * h)
        x2 = int((xc + bw / 2) * w)
        y2 = int((yc + bh / 2) * h)
        x1 = max(0, min(w - 1, x1))
        y1 = max(0, min(h - 1, y1))
        x2 = max(0, min(w - 1, x2))
        y2 = max(0, min(h - 1, y2))
        color = color_for_class(cls_id)
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        label = names[cls_id] if 0 <= cls_id < len(names) else str(cls_id)
        text = f"{label}"
        (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        ty = max(0, y1 - th - baseline - 4)
        cv2.rectangle(vis, (x1, ty), (x1 + tw + 6, ty + th + baseline + 6), color, -1)
        cv2.putText(
            vis,
            text,
            (x1 + 3, ty + th + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )
    return vis


def draw_header(image, text: str):
    vis = image.copy()
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
    pad = 8
    cv2.rectangle(vis, (8, 8), (8 + tw + pad * 2, 8 + th + baseline + pad * 2), (0, 0, 0), -1)
    cv2.putText(
        vis,
        text,
        (8 + pad, 8 + th + pad),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return vis


def main() -> None:
    args = parse_args()
    dataset = Path(args.dataset)
    names = load_names(args.names)
    images = list_images(dataset, args.split)
    if args.shuffle:
        random.shuffle(images)
    images = images[: max(1, args.count)]

    save_dir = Path(args.save_dir) if args.save_dir else None
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)

    win_name = "YOLO Dataset Viewer"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    if "x" in args.window:
        try:
            width, height = map(int, args.window.lower().split("x"))
            cv2.resizeWindow(win_name, width, height)
        except Exception:
            pass

    idx = 0
    while 0 <= idx < len(images):
        img_path = images[idx]
        label_path = dataset / "labels" / args.split / f"{img_path.stem}.txt"
        image = cv2.imread(str(img_path))
        if image is None:
            print(f"[warn] cannot read image: {img_path}")
            idx += 1
            continue
        labels = load_labels(label_path)
        vis = draw_boxes(image, labels, names)
        vis = draw_header(vis, f"{idx + 1}/{len(images)}  {img_path.name}  boxes={len(labels)}")
        title = f"{idx + 1}/{len(images)}  {img_path.name}  boxes={len(labels)}"
        cv2.imshow(win_name, vis)

        key = cv2.waitKey(0) & 0xFF
        if key in (27, ord("q")):
            break
        if key in (ord("s"),):
            if save_dir:
                out_path = save_dir / img_path.name
                cv2.imwrite(str(out_path), vis)
                print(f"[saved] {out_path}")
            idx += 1
            continue
        if key in (ord("a"), 81):
            idx = max(0, idx - 1)
            continue
        if key in (ord("d"), 83, ord(" "), ord("\r")):
            idx += 1
            continue
        idx += 1

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
