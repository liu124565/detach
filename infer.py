import argparse

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run YOLOv8 inference with Ultralytics")
    parser.add_argument("--source", required=True, help="Image / video / folder path")
    parser.add_argument("--weights", default="yolov8n.pt", help="Model weights path or name")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--save", action="store_true", help="Save annotated results")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = YOLO(args.weights)
    results = model.predict(source=args.source, conf=args.conf, save=args.save)
    print(f"Processed {len(results)} result(s).")


if __name__ == "__main__":
    main()

