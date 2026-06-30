from __future__ import annotations

import base64
import io
import json
import os
import shutil
import contextlib
import time
import threading
import re
import platform
import subprocess
import json
import requests
import numpy as np
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from PIL import Image
from ultralytics import YOLO
from ultralytics.utils.downloads import attempt_download_asset

BASE_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"
UPLOAD_DIR = BASE_DIR / "uploads"
STATIC_DIR.mkdir(exist_ok=True)
UPLOAD_DIR.mkdir(exist_ok=True)

app = FastAPI(title="YOLOv8 Local WebUI")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

MODEL_OPTIONS = [
    "yolov8n.pt",
    "yolov8s.pt",
    "yolov8m.pt",
    "yolov8l.pt",
    "yolov8x.pt",
]

MODEL_NAME = os.getenv("YOLO_WEIGHTS", "yolov8n.pt")
ASSET_BASE_URL = os.getenv(
    "YOLO_ASSETS_BASE_URL",
    "https://github.com/ultralytics/assets/releases/download/v8.3.0",
)
_model_cache: dict[str, YOLO] = {}
download_state: dict[str, dict[str, Any]] = {}
train_state: dict[str, Any] = {"status": "idle"}
train_logs: list[str] = []
train_logs_lock = threading.Lock()
train_cancel = threading.Event()
train_thread: threading.Thread | None = None
TRAIN_LOG_LIMIT = 3000
batch_state: dict[str, Any] = {"status": "idle"}
batch_job_lock = threading.Lock()
batch_thread: threading.Thread | None = None
batch_logs: list[str] = []
batch_logs_lock = threading.Lock()
batch_cancel = threading.Event()
batch_job_id = 0
batch_result_root: Path | None = None
batch_results: dict[int, dict[str, Any]] = {}


def _get_model(model_name: str) -> YOLO:
    if model_name not in _model_cache:
        _model_cache[model_name] = YOLO(model_name)
    return _model_cache[model_name]


def _ensure_weight_file(model_name: str) -> str:
    local_path = Path(model_name)
    if local_path.exists():
        return str(local_path)
    return attempt_download_asset(model_name)


def _download_url(model_name: str) -> str:
    return f"{ASSET_BASE_URL.rstrip('/')}/{model_name}"


def _download_weight_with_progress(model_name: str) -> str:
    target = BASE_DIR / model_name
    url = _download_url(model_name)
    with requests.get(url, stream=True, timeout=30) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length") or 0)
        downloaded = 0
        chunk_size = 1024 * 256
        with open(target, "wb") as f:
            for chunk in response.iter_content(chunk_size=chunk_size):
                if not chunk:
                    continue
                f.write(chunk)
                downloaded += len(chunk)
                if total > 0:
                    progress = int(downloaded * 100 / total)
                else:
                    progress = min(99, int(downloaded / (1024 * 1024)))
                download_state[model_name] = {
                    "status": "downloading",
                    "progress": max(1, min(99, progress)),
                    "downloaded": downloaded,
                    "total": total,
                }
    download_state[model_name] = {
        "status": "ready",
        "progress": 100,
        "downloaded": target.stat().st_size,
        "total": target.stat().st_size,
    }
    return str(target)


def _download_in_background(model_name: str) -> None:
    try:
        download_state[model_name] = {"status": "downloading", "progress": 0, "downloaded": 0, "total": 0}
        _download_weight_with_progress(model_name)
    except Exception as exc:  # noqa: BLE001
        download_state[model_name] = {"status": "error", "progress": 0, "message": str(exc)}

model = _get_model(_ensure_weight_file(MODEL_NAME))


def _read_image(upload: UploadFile) -> Image.Image:
    try:
        raw = upload.file.read()
        image = Image.open(io.BytesIO(raw)).convert("RGB")
        return image
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Invalid image: {upload.filename}") from exc


def _image_to_base64(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=92)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def _draw_detections(image: Image.Image, detections: list[dict[str, Any]]) -> Image.Image:
    canvas = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    for det in detections:
        x1, y1, x2, y2 = map(int, det["box"])
        label = det["class"]
        conf = det.get("confidence")
        text = f"{label} {conf:.2f}" if conf is not None else label
        color = (80, 180, 255)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        y_text = max(y1 - 6, th + 4)
        cv2.rectangle(canvas, (x1, y_text - th - 6), (x1 + tw + 6, y_text + 2), color, -1)
        cv2.putText(canvas, text, (x1 + 3, y_text - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))


def _annotate_image(image: Image.Image) -> tuple[str, list[dict[str, Any]], int, list[dict[str, Any]], float, str]:
    return _annotate_image_on_device(image, device="auto")


def _normalize_device(device: str) -> str:
    device = (device or "auto").strip().lower()
    if device in {"gpu", "cuda"}:
        return "cuda:0"
    if device in {"cpu", "auto"}:
        return device
    return device


def _annotate_image_on_device(
    image: Image.Image,
    device: str,
    conf: float = 0.65,
) -> tuple[str, list[dict[str, Any]], int, list[dict[str, Any]], float, str]:
    device = _normalize_device(device)
    try:
        import torch  # type: ignore

        if device == "auto":
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        elif device.startswith("cuda") and not torch.cuda.is_available():
            device = "cpu"
    except Exception:
        if device == "auto" or device.startswith("cuda"):
            device = "cpu"

    start = time.perf_counter()
    conf = max(0.001, min(0.999, float(conf)))
    results = model.predict(image, conf=conf, verbose=False, device=device)
    inference_ms = round((time.perf_counter() - start) * 1000, 2)
    result = results[0]
    detections: list[dict[str, Any]] = []
    counts = defaultdict(int)

    names = result.names or {}
    boxes = getattr(result, "boxes", None)
    if boxes is not None and boxes.xyxy is not None:
        cls_values = boxes.cls.tolist() if boxes.cls is not None else []
        conf_values = boxes.conf.tolist() if boxes.conf is not None else []
        for idx, cls_id in enumerate(cls_values):
            box_conf = float(conf_values[idx]) if idx < len(conf_values) else None
            if box_conf is not None and box_conf < conf:
                continue
            cls_name = names.get(int(cls_id), str(int(cls_id)))
            counts[cls_name] += 1
            xyxy = boxes.xyxy[idx].tolist()
            detections.append(
                {
                    "class": cls_name,
                    "confidence": round(box_conf, 4) if box_conf is not None else None,
                    "box": [round(v, 2) for v in xyxy],
                }
            )

    total = sum(counts.values())
    annotated = _draw_detections(image, detections)
    return (
        _image_to_base64(annotated),
        detections,
        total,
        [{"name": k, "count": v} for k, v in sorted(counts.items())],
        inference_ms,
        device,
    )


def _merge_class_counts(items: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    merged: dict[str, int] = defaultdict(int)
    for class_counts in items:
        for item in class_counts:
            merged[item["name"]] += int(item["count"])
    return [{"name": name, "count": count} for name, count in sorted(merged.items())]


def _discover_local_weights() -> list[str]:
    candidates: list[str] = []
    for root_name in ["trained_models", "runs"]:
        root = BASE_DIR / root_name
        if not root.exists():
            continue
        for path in root.rglob("best.pt"):
            candidates.append(str(path))
        for path in root.rglob("last.pt"):
            candidates.append(str(path))
        for path in root.glob("*.pt"):
            candidates.append(str(path))
    seen: set[str] = set()
    unique: list[str] = []
    for item in candidates:
        if item not in seen:
            seen.add(item)
            unique.append(item)
    return unique


def _model_display_name(model_name: str) -> str:
    if model_name in MODEL_OPTIONS:
        return model_name
    return f"local: {Path(model_name).as_posix()}"


def _load_model_from_path(model_name: str) -> YOLO:
    return _get_model(_ensure_weight_file(model_name))


def _model_labels(model_obj: YOLO) -> list[str]:
    names = getattr(model_obj, "names", None) or {}
    if isinstance(names, dict):
        return [str(names[k]) for k in sorted(names.keys())]
    if isinstance(names, list):
        return [str(x) for x in names]
    return []


def _load_yaml_mapping(yaml_path: Path) -> dict[str, Any] | None:
    if not yaml_path.exists():
        return None
    try:
        import yaml  # type: ignore

        data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _labels_from_names_node(names_node: Any) -> list[str]:
    if isinstance(names_node, dict):
        try:
            return [str(names_node[k]) for k in sorted(names_node.keys(), key=lambda x: int(x))]
        except Exception:
            return [str(names_node[k]) for k in sorted(names_node.keys())]
    if isinstance(names_node, list):
        return [str(x) for x in names_node]
    return []


def _resolve_local_model_meta(model_name: str) -> dict[str, Any]:
    model_path = Path(model_name)
    meta: dict[str, Any] = {
        "task": "detect",
        "labels": [],
        "label_source": "model",
        "data_yaml": None,
        "run_dir": None,
    }

    candidates: list[Path] = []
    sidecar_meta = model_path.with_suffix(".meta.json")
    if sidecar_meta.exists():
        candidates.append(sidecar_meta)

    if model_path.suffix == ".pt":
        if model_path.parent.name == "weights" and model_path.parent.parent.exists():
            run_dir = model_path.parent.parent
            meta["run_dir"] = str(run_dir)
            candidates.extend([run_dir / "args.yaml", run_dir / "meta.json"])
        candidates.extend([model_path.with_name("args.yaml"), model_path.with_name("meta.json")])

    for candidate in candidates:
        if not candidate.exists():
            continue
        if candidate.suffix == ".json":
            try:
                data = json.loads(candidate.read_text(encoding="utf-8"))
            except Exception:
                continue
        else:
            data = _load_yaml_mapping(candidate)
            if data is None:
                continue

        if isinstance(data, dict):
            meta["task"] = str(data.get("task") or meta["task"])
            data_yaml = data.get("data") or data.get("data_yaml") or data.get("dataset")
            if data_yaml:
                meta["data_yaml"] = str(data_yaml)
                data_yaml_path = Path(str(data_yaml))
                if not data_yaml_path.is_absolute():
                    if model_path.parent.name == "weights" and model_path.parent.parent.exists():
                        data_yaml_path = (model_path.parent.parent / data_yaml_path).resolve()
                    else:
                        data_yaml_path = (BASE_DIR / data_yaml_path).resolve()
                yaml_data = _load_yaml_mapping(data_yaml_path)
                if yaml_data:
                    labels = _labels_from_names_node(yaml_data.get("names"))
                    if labels:
                        meta["labels"] = labels
                        meta["label_source"] = f"data.yaml:{data_yaml_path.name}"
                        return meta

            labels = data.get("labels") or data.get("names")
            if labels:
                resolved = _labels_from_names_node(labels)
                if resolved:
                    meta["labels"] = resolved
                    meta["label_source"] = candidate.name
                    return meta

    try:
        loaded = _load_model_from_path(model_name)
        meta["labels"] = _model_labels(loaded)
        meta["label_source"] = "model"
    except Exception:
        meta["labels"] = []
    return meta


def _resolve_model_info(model_name: str) -> dict[str, Any]:
    if model_name in MODEL_OPTIONS:
        loaded = _load_model_from_path(model_name)
        labels = _model_labels(loaded)
        return {
            "task": "detect",
            "labels": labels,
            "label_source": "official model",
        }
    if Path(model_name).exists():
        return _resolve_local_model_meta(model_name)
    return {"task": "detect", "labels": [], "label_source": "unknown"}


def _safe_name(text: str) -> str:
    value = re.sub(r"[^a-zA-Z0-9_.-]+", "_", text.strip())
    return value.strip("._") or "task"


def _append_train_log(line: str) -> None:
    line = line.rstrip("\n")
    if not line:
        return
    with train_logs_lock:
        train_logs.append(line)
        if len(train_logs) > TRAIN_LOG_LIMIT:
            del train_logs[: len(train_logs) - TRAIN_LOG_LIMIT]


def _append_batch_log(line: str) -> None:
    line = line.rstrip("\n")
    if not line:
        return
    with batch_logs_lock:
        batch_logs.append(line)
        if len(batch_logs) > 2000:
            del batch_logs[: len(batch_logs) - 2000]


class _LogStream:
    def __init__(self) -> None:
        self._buffer = ""

    def write(self, text: str) -> int:
        self._buffer += text
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            _append_train_log(line)
        return len(text)

    def flush(self) -> None:
        if self._buffer.strip():
            _append_train_log(self._buffer)
        self._buffer = ""


def _log_train(message: str) -> None:
    _append_train_log(message)
    train_state["message"] = message


def _safe_stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _batch_worker(payload: dict[str, Any]) -> None:
    global batch_state, batch_result_root, batch_job_id, batch_results, batch_thread
    try:
        with batch_logs_lock:
            batch_logs.clear()
        batch_cancel.clear()
        batch_job_id += 1
        job_id = batch_job_id
        batch_state = {
            "status": "running",
            "job_id": job_id,
            "progress": 0,
            "processed": 0,
            "total": 0,
            "message": "starting",
        }
        files: list[dict[str, Any]] = payload["files"]
        device = payload["device"]
        conf = float(payload.get("conf", 0.25))
        output_root = Path(payload["output_root"])
        task_name = _safe_name(payload["task_name"])
        model_name = _safe_name(Path(payload["model_name"]).stem)
        result_dir = output_root / "predictions" / f"{task_name}_{model_name}_{_safe_stamp()}"
        image_dir = result_dir / "images"
        result_dir.mkdir(parents=True, exist_ok=True)
        image_dir.mkdir(parents=True, exist_ok=True)
        batch_result_root = result_dir
        batch_results[job_id] = dict(batch_state)
        total = len(files)
        batch_state["total"] = total
        _append_batch_log(f"[batch] output={result_dir}")
        _append_batch_log(f"[batch] total={total} device={device}")
        results: list[dict[str, Any]] = []
        class_count_sets: list[list[dict[str, Any]]] = []
        timeline: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "detected": 0})
        inference_times: list[float] = []
        for idx, item in enumerate(files, start=1):
            if batch_cancel.is_set():
                raise RuntimeError("Batch prediction cancelled")
            image = Image.open(io.BytesIO(item["bytes"])).convert("RGB")
            annotated, detections, det_total, class_counts, inference_ms, device_used = _annotate_image_on_device(image, device, conf)
            result_name = Path(item["filename"]).name
            annotated_image = Image.open(io.BytesIO(base64.b64decode(annotated))).convert("RGB")
            annotated_path = image_dir / result_name
            annotated_path.parent.mkdir(parents=True, exist_ok=True)
            annotated_image.save(annotated_path)
            has_detection = det_total > 0
            timestamp = datetime.now().strftime("%H:%M:%S")
            timeline[timestamp]["total"] += 1
            if has_detection:
                timeline[timestamp]["detected"] += 1
            results.append(
                {
                    "filename": item["filename"],
                    "detected": has_detection,
                    "total": det_total,
                    "class_counts": class_counts,
                    "detections": detections,
                    "annotated_path": str(annotated_path),
                }
            )
            class_count_sets.append(class_counts)
            inference_times.append(inference_ms)
            batch_state.update(
                {
                    "progress": round(idx * 100 / total, 2) if total else 100,
                    "processed": idx,
                    "total": total,
                    "message": f"processing {item['filename']}",
                    "device_used": device_used,
                }
            )
            batch_results[job_id] = dict(batch_state)
            _append_batch_log(f"[batch] {idx}/{total} {item['filename']} {inference_ms}ms")
        labels = sorted(timeline.keys())
        chart = {
            "labels": labels,
            "total": [timeline[label]["total"] for label in labels],
            "detected": [timeline[label]["detected"] for label in labels],
        }
        summary = {
            "files": len(results),
            "detected_files": sum(1 for item in results if item["detected"]),
            "inference_time_ms_total": round(sum(inference_times), 2),
            "inference_time_ms_avg": round(sum(inference_times) / len(inference_times), 2) if inference_times else 0,
            "device_used": batch_state.get("device_used", device),
            "result_dir": str(result_dir),
        }
        batch_state = {
            "status": "finished",
            "job_id": job_id,
            "progress": 100,
            "processed": total,
            "total": total,
            "message": "finished",
            "summary": summary,
            "chart": chart,
            "class_counts": _merge_class_counts(class_count_sets),
            "results": results,
            "result_dir": str(result_dir),
            "device_used": batch_state.get("device_used", device),
        }
        batch_results[job_id] = dict(batch_state)
        _append_batch_log(f"[batch] finished result_dir={result_dir}")
    except Exception as exc:  # noqa: BLE001
        cancelled = batch_cancel.is_set() or "cancel" in str(exc).lower()
        batch_state = {
            "status": "cancelled" if cancelled else "error",
            "progress": 0,
            "processed": 0,
            "total": batch_state.get("total", 0),
            "message": "batch prediction cancelled" if cancelled else str(exc),
            "trace": type(exc).__name__,
            "result_dir": str(batch_result_root) if batch_result_root else None,
            "error_detail": repr(exc),
        }
        failed_id = int(batch_state.get("job_id") or 0)
        if failed_id:
            batch_results[failed_id] = dict(batch_state)
        _append_batch_log("[batch] cancelled" if cancelled else f"[batch][error] {exc}")
    finally:
        batch_thread = None


def _cancel_batch_job(message: str = "refresh requested") -> dict[str, Any]:
    if batch_thread is None or not batch_thread.is_alive():
        return {
            "ok": True,
            "status": batch_state.get("status", "idle"),
            "message": "no active batch job",
        }
    batch_cancel.set()
    batch_state["status"] = "cancelling"
    batch_state["message"] = message
    _append_batch_log(f"[batch] cancel requested: {message}")
    return {
        "ok": True,
        "status": "stopping",
        "message": message,
    }


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse((TEMPLATES_DIR / "index.html").read_text(encoding="utf-8"))


@app.get("/api/meta")
def meta() -> JSONResponse:
    current_model = _load_model_from_path(MODEL_NAME)
    model_info = _resolve_model_info(MODEL_NAME)
    return JSONResponse(
        {
            "model_name": MODEL_NAME,
            "model_display": _model_display_name(MODEL_NAME),
            "task": model_info.get("task", "detect"),
            "model_options": MODEL_OPTIONS,
            "local_weights": _discover_local_weights(),
            "labels": model_info.get("labels") or _model_labels(current_model),
            "label_source": model_info.get("label_source", "model"),
        }
    )


@app.get("/api/local-config")
def local_config() -> JSONResponse:
    python_exe = os.environ.get("CONDA_PREFIX")
    info = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
    }
    try:
        import torch  # type: ignore

        info["torch"] = {
            "installed": True,
            "version": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "cuda_version": getattr(torch.version, "cuda", None),
            "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
            "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        }
    except Exception as exc:  # noqa: BLE001
        info["torch"] = {
            "installed": False,
            "error": str(exc),
        }
    info["conda_prefix"] = python_exe
    return JSONResponse(info)


@app.get("/api/install-pytorch-cmd")
def install_pytorch_cmd(cuda: str = "auto") -> JSONResponse:
    cuda_map = {
        "auto": "auto",
        "cpu": "cpu",
        "cu121": "cu121",
        "cu124": "cu124",
    }
    tag = cuda_map.get(cuda, "auto")
    if tag == "auto":
        cmd = "conda install pytorch torchvision torchaudio pytorch-cuda -c pytorch -c nvidia"
    elif tag == "cpu":
        cmd = "conda install pytorch torchvision torchaudio cpuonly -c pytorch"
    else:
        cmd = f"conda install pytorch torchvision torchaudio pytorch-cuda={tag[2:]} -c pytorch -c nvidia"
    return JSONResponse({"cuda": cuda, "command": cmd})


@app.post("/api/set-model")
async def set_model(model_name: str = Form(...)) -> JSONResponse:
    global MODEL_NAME, model
    is_official = model_name in MODEL_OPTIONS
    is_local = model_name.endswith(".pt") and Path(model_name).exists()
    if not is_official and not is_local:
        raise HTTPException(status_code=400, detail="Unsupported model name")

    state = download_state.get(model_name)
    local_weight = BASE_DIR / model_name
    if is_official and not local_weight.exists() and (not state or state.get("status") not in {"downloading", "ready"}):
        download_state[model_name] = {"status": "downloading", "progress": 0}
        threading.Thread(target=_download_in_background, args=(model_name,), daemon=True).start()
        return JSONResponse({"ok": True, "model_name": model_name, "task": "detect", "status": "downloading"})

    if is_official and download_state.get(model_name, {}).get("status") == "downloading":
        return JSONResponse({"ok": True, "model_name": model_name, "task": "detect", "status": "downloading"})

    MODEL_NAME = model_name
    model = _load_model_from_path(MODEL_NAME)
    download_state[model_name] = {"status": "ready", "progress": 100}
    model_info = _resolve_model_info(MODEL_NAME)
    return JSONResponse(
        {
            "ok": True,
            "model_name": MODEL_NAME,
            "model_display": _model_display_name(MODEL_NAME),
            "task": model_info.get("task", "detect"),
            "status": "ready",
            "labels": model_info.get("labels") or _model_labels(model),
            "label_source": model_info.get("label_source", "model"),
        }
    )


@app.get("/api/download-status")
def download_status(model_name: str) -> JSONResponse:
    return JSONResponse(download_state.get(model_name, {"status": "idle", "progress": 0}))


@app.post("/api/predict-image")
async def predict_image(file: UploadFile = File(...), device: str = Form("auto"), conf: float = Form(0.65)) -> JSONResponse:
    image = _read_image(file)
    annotated, detections, total, class_counts, inference_ms, device_used = _annotate_image_on_device(image, device, conf)
    return JSONResponse(
        {
            "filename": file.filename,
            "detected": total > 0,
            "total": total,
            "class_counts": class_counts,
            "detections": detections,
            "annotated_image": annotated,
            "inference_time_ms": inference_ms,
            "device_used": device_used,
        }
    )


@app.post("/api/predict-folder")
async def predict_folder(
    files: list[UploadFile] = File(...),
    relative_paths: str = Form("[]"),
    device: str = Form("auto"),
    conf: float = Form(0.65),
    task_name: str = Form("batch"),
    output_root: str = Form(str(BASE_DIR)),
) -> JSONResponse:
    try:
        rel_paths = json.loads(relative_paths)
        if not isinstance(rel_paths, list):
            rel_paths = []
    except json.JSONDecodeError:
        rel_paths = []

    global batch_thread
    if batch_thread and batch_thread.is_alive():
        raise HTTPException(status_code=409, detail="Batch prediction is already running")
    files_payload = []
    for idx, upload in enumerate(files):
        files_payload.append(
            {
                "filename": rel_paths[idx] if idx < len(rel_paths) else upload.filename,
                "bytes": upload.file.read(),
            }
        )
    with batch_job_lock:
        batch_state.update({"status": "running", "progress": 0, "message": "queued", "processed": 0, "total": len(files_payload)})
        batch_thread = threading.Thread(
            target=_batch_worker,
            args=(
                {
                    "files": files_payload,
                    "device": device,
                    "conf": conf,
                    "task_name": task_name,
                    "output_root": output_root,
                    "model_name": MODEL_NAME,
                },
            ),
            daemon=True,
        )
        job_id = batch_job_id + 1
        batch_state["job_id"] = job_id
        batch_thread.start()
    return JSONResponse(
        {
            "ok": True,
            "status": "running",
            "job_id": job_id,
            "message": "batch prediction started",
            "total": len(files_payload),
        }
    )


@app.get("/api/predict-folder-status")
def predict_folder_status(job_id: int | None = None) -> JSONResponse:
    if job_id is not None and job_id in batch_results:
        state = dict(batch_results[job_id])
    else:
        state = dict(batch_state)
    state["batch_active"] = bool(batch_thread and batch_thread.is_alive())
    return JSONResponse(state)


@app.post("/api/predict-stop")
def predict_stop() -> JSONResponse:
    return JSONResponse(_cancel_batch_job("stop requested"))


def _train_worker(payload: dict[str, Any]) -> None:
    global train_state
    try:
        with train_logs_lock:
            train_logs.clear()
        train_cancel.clear()
        train_state = {"status": "running", "progress": 0, "message": "starting"}
        task_name = _safe_name(payload["task_name"])
        base_model = payload["base_model"]
        data_yaml = payload["data_yaml"]
        epochs = int(payload["epochs"])
        imgsz = int(payload["imgsz"])
        batch = int(payload["batch"])
        project_root = Path(payload["project_root"])
        save_root = project_root / "runs"
        run_name = f"{task_name}_{Path(base_model).stem}"
        _log_train("[train] loading model")
        train_state["progress"] = 5
        train_model = YOLO(_ensure_weight_file(base_model))
        _log_train("[train] model loaded")
        train_state["progress"] = 15
        stream = _LogStream()
        with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
            _log_train(f"[train] data={data_yaml}")
            _log_train(f"[train] epochs={epochs} imgsz={imgsz} batch={batch}")
            _log_train(f"[train] project={save_root}")
            _log_train(f"[train] name={run_name}")
            _log_train("[train] calling ultralytics train()")
            if train_cancel.is_set():
                raise RuntimeError("Training cancelled before start")
            train_model.train(
                data=data_yaml,
                epochs=epochs,
                imgsz=imgsz,
                batch=batch,
                project=str(save_root),
                name=run_name,
                exist_ok=False,
            )
        best_path = save_root / run_name / "weights" / "best.pt"
        final_dir = project_root / "trained_models"
        final_dir.mkdir(parents=True, exist_ok=True)
        final_name = f"{task_name}_{Path(base_model).stem}_best.pt"
        final_path = final_dir / final_name
        if best_path.exists():
            shutil.copy2(best_path, final_path)
            meta_path = final_path.with_suffix(".meta.json")
            try:
                data_yaml_path = Path(data_yaml)
                yaml_data = _load_yaml_mapping(data_yaml_path)
                labels = _labels_from_names_node((yaml_data or {}).get("names"))
            except Exception:
                labels = []
            meta_path.write_text(
                json.dumps(
                    {
                        "task": "detect",
                        "task_name": task_name,
                        "base_model": base_model,
                        "data_yaml": data_yaml,
                        "run_dir": str(save_root / run_name),
                        "labels": labels,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
        train_state = {
            "status": "finished",
            "progress": 100,
            "message": "training finished",
            "best_model": str(final_path),
            "run_dir": str(save_root / run_name),
        }
        _log_train("[train] finished")
        _log_train(f"[train] best_model={final_path}")
    except Exception as exc:  # noqa: BLE001
        _append_train_log(f"[error] {exc}")
        if train_cancel.is_set():
            train_state = {"status": "cancelled", "progress": 0, "message": "training cancelled"}
            _append_train_log("[train] cancelled")
        else:
            train_state = {"status": "error", "progress": 0, "message": str(exc)}
        train_state["trace"] = type(exc).__name__


@app.post("/api/train")
async def train(
    data_yaml: str = Form(...),
    task_name: str = Form(...),
    base_model: str = Form(...),
    epochs: int = Form(10),
    imgsz: int = Form(640),
    batch: int = Form(8),
    project_root: str = Form(str(BASE_DIR)),
) -> JSONResponse:
    global train_thread
    if base_model not in MODEL_OPTIONS:
        raise HTTPException(status_code=400, detail="Unsupported base model")
    if not Path(data_yaml).exists():
        raise HTTPException(status_code=400, detail="data_yaml does not exist")
    if train_thread and train_thread.is_alive():
        raise HTTPException(status_code=409, detail="Training is already running")
    _append_train_log(f"[train] request accepted: task_name={task_name} base_model={base_model}")
    _append_train_log(f"[train] data_yaml={data_yaml}")
    payload = {
        "data_yaml": data_yaml,
        "task_name": task_name,
        "base_model": base_model,
        "epochs": epochs,
        "imgsz": imgsz,
        "batch": batch,
        "project_root": project_root,
    }
    train_thread = threading.Thread(target=_train_worker, args=(payload,), daemon=True)
    train_thread.start()
    return JSONResponse({"ok": True, "status": "running", "message": "train request accepted"})


@app.get("/api/train-status")
def train_status() -> JSONResponse:
    state = dict(train_state)
    if train_thread and train_thread.is_alive() and state.get("status") in {"idle", "finished", "cancelled", "error"}:
        state["status"] = "running"
        state["message"] = state.get("message") or "training running"
    state["log_count"] = len(train_logs)
    state["train_active"] = bool(train_thread and train_thread.is_alive())
    return JSONResponse(state)


@app.post("/api/train-stop")
def train_stop() -> JSONResponse:
    if train_thread is None or not train_thread.is_alive():
        return JSONResponse({"ok": True, "status": train_state.get("status", "idle"), "message": "no active training"})
    train_cancel.set()
    _append_train_log("[train] stop requested")
    train_state["message"] = "stop requested"
    return JSONResponse({"ok": True, "status": "stopping", "message": "stop requested"})


@app.get("/api/train-logs")
def train_logs_api(since: int = 0, limit: int = 400) -> JSONResponse:
    with train_logs_lock:
        total = len(train_logs)
        if since < 0:
            since = 0
        if limit < 1:
            limit = 1
        window_start = max(0, total - limit)
        if since < window_start:
            since = window_start
            truncated = True
        else:
            truncated = False
        if since > total:
            since = total
        lines = train_logs[since:]
        next_since = total
    return JSONResponse(
        {
            "lines": lines,
            "next_since": next_since,
            "status": train_state.get("status", "idle"),
            "truncated": truncated,
            "log_count": total,
            "window_start": window_start,
        }
    )
