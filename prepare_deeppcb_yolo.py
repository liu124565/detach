from __future__ import annotations

import argparse
import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path

import requests
from PIL import Image


ZIP_URL = "https://codeload.github.com/tangsanli5201/DeepPCB/zip/refs/heads/master"
CLASS_NAMES = [
    "missing_hole",
    "mouse_bite",
    "open_circuit",
    "short",
    "spur",
    "spurious_copper",
]


@dataclass
class Sample:
    image_path: Path
    label_path: Path | None
    subset: str


def log_stage(message: str) -> None:
    print(f"\n[{message}]", flush=True)


def log_progress(step: int, total: int, label: str) -> None:
    pct = (step / total * 100) if total else 100
    line = f"[{pct:6.2f}%] {step}/{total} {label}"
    if step >= total:
        print(line, flush=True)
    else:
        sys.stdout.write("\r" + line.ljust(140))
        sys.stdout.flush()


def download_zip(out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(ZIP_URL, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(out_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)


def extract_zip(zip_path: Path, extract_dir: Path) -> Path:
    if extract_dir.exists():
        shutil.rmtree(extract_dir)
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)
    roots = [p for p in extract_dir.iterdir() if p.is_dir()]
    if not roots:
        raise RuntimeError("Zip extraction failed")
    return roots[0]


def parse_deeppcb_label(text: str) -> list[tuple[int, float, float, float, float]]:
    labels = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        x1, y1, x2, y2 = map(float, parts[:4])
        cls_id = int(parts[4]) - 1
        if 0 <= cls_id < len(CLASS_NAMES):
            labels.append((cls_id, x1, y1, x2, y2))
    return labels


def convert_bbox(width: int, height: int, box: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = box
    xc = (x1 + x2) / 2 / width
    yc = (y1 + y2) / 2 / height
    bw = (x2 - x1) / width
    bh = (y2 - y1) / height
    return xc, yc, bw, bh


def build_samples(root: Path) -> list[Sample]:
    samples: list[Sample] = []
    pcb_root = root / "PCBData"
    for group_dir in sorted(p for p in pcb_root.iterdir() if p.is_dir() and p.name.startswith("group")):
        train_dir = next((p for p in group_dir.iterdir() if p.is_dir() and p.name.isdigit()), None)
        label_dir = next((p for p in group_dir.iterdir() if p.is_dir() and p.name.endswith("_not")), None)
        if train_dir is None:
            continue
        for img_path in sorted(train_dir.glob("*.jpg")):
            if img_path.name.endswith("_temp.jpg"):
                samples.append(Sample(image_path=img_path, label_path=None, subset="train"))
                continue
            if img_path.name.endswith("_test.jpg"):
                stem = img_path.stem.replace("_test", "")
                label_path = label_dir / f"{stem}.txt" if label_dir else None
                samples.append(Sample(image_path=img_path, label_path=label_path, subset="train"))
    return samples


def main() -> None:
    parser = argparse.ArgumentParser(description="Download DeepPCB and convert to YOLO format")
    parser.add_argument("--out", default="dataset/deeppcb_yolo", help="Output dataset directory")
    parser.add_argument("--keep-raw", action="store_true", help="Keep extracted raw files")
    args = parser.parse_args()

    out_dir = Path(args.out)
    work_dir = out_dir / "_work"
    zip_path = work_dir / "deeppcb.zip"
    extract_dir = work_dir / "src"
    images_train = out_dir / "images" / "train"
    images_val = out_dir / "images" / "val"
    labels_train = out_dir / "labels" / "train"
    labels_val = out_dir / "labels" / "val"

    for p in [images_train, images_val, labels_train, labels_val]:
        p.mkdir(parents=True, exist_ok=True)

    log_stage("Stage 1/5: downloading DeepPCB archive")
    if not zip_path.exists():
        download_zip(zip_path)

    log_stage("Stage 2/5: extracting archive")
    root = extract_zip(zip_path, extract_dir)

    log_stage("Stage 3/5: scanning samples")
    samples = build_samples(root)
    if not samples:
        raise RuntimeError("No samples found.")

    total = len(samples)
    split_index = int(total * 0.9)

    log_stage(f"Stage 4/5: converting {total} samples")
    skipped = 0
    for i, sample in enumerate(samples):
        subset = "train" if i < split_index else "val"
        img_out = (images_train if subset == "train" else images_val) / sample.image_path.name
        lbl_out = (labels_train if subset == "train" else labels_val) / f"{sample.image_path.stem}.txt"

        shutil.copy2(sample.image_path, img_out)

        if sample.label_path is None or not sample.label_path.exists():
            lbl_out.write_text("", encoding="utf-8")
            skipped += 1
            log_progress(i + 1, total, f"{subset} {sample.image_path.name} [empty label]")
            continue

        label_text = sample.label_path.read_text(encoding="utf-8").strip()
        if not label_text:
            lbl_out.write_text("", encoding="utf-8")
            skipped += 1
            log_progress(i + 1, total, f"{subset} {sample.image_path.name} [empty label]")
            continue

        parsed = parse_deeppcb_label(label_text)
        if not parsed:
            lbl_out.write_text("", encoding="utf-8")
            skipped += 1
            log_progress(i + 1, total, f"{subset} {sample.image_path.name} [no boxes]")
            continue

        with Image.open(img_out) as im:
            width, height = im.size

        lines = []
        for cls_id, x1, y1, x2, y2 in parsed:
            xc, yc, bw, bh = convert_bbox(width, height, (x1, y1, x2, y2))
            lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
        lbl_out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        log_progress(i + 1, total, f"{subset} {sample.image_path.name}")

    log_stage("Stage 5/5: writing data.yaml")
    yaml_text = (
        f"path: {out_dir.as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"names:\n"
        + "\n".join([f"  {i}: {name}" for i, name in enumerate(CLASS_NAMES)])
        + "\n"
    )
    (out_dir / "data.yaml").write_text(yaml_text, encoding="utf-8")

    if not args.keep_raw:
        shutil.rmtree(work_dir, ignore_errors=True)

    print(f"\nDone: {out_dir}", flush=True)
    print(f"Empty-label samples: {skipped}")
    print(f"Images train: {images_train}")
    print(f"Images val:   {images_val}")
    print(f"Labels train: {labels_train}")
    print(f"Labels val:   {labels_val}")
    print(f"YAML:         {out_dir / 'data.yaml'}")


if __name__ == "__main__":
    main()
