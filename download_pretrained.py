from ultralytics import YOLO


def main() -> None:
    model = YOLO("yolov8n.pt")
    print("YOLOv8 pretrained weights are ready.")
    print(f"Model type: {model.task}")


if __name__ == "__main__":
    main()

