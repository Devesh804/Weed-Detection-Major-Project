from __future__ import annotations

import io
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image

from app.schemas import (
    AgronomySummary,
    BatchDetectionResponse,
    BatchImageResult,
    DetectionResponse,
    MetricsOverviewResponse,
    ModelStatusResponse,
    SampleImageInfo,
)
from app.services.cnn_service import CnnService
from app.services.metrics_service import MetricsService
from app.services.yolo_service import (
    WEED_CLASSES,
    YoloService,
    compute_agronomy_summary,
    crop_for_cnn,
    render_annotated_base64,
)

ROOT_DIR = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT_DIR / "models"
YOLO_WEIGHTS = MODELS_DIR / "yolo" / "best.pt"
YOLO_DATA_YAML = MODELS_DIR / "yolo" / "data.yaml"
CNN_DIR = MODELS_DIR / "cnn"
METRICS_DIR = ROOT_DIR / "metrics"
SAMPLES_DIR = ROOT_DIR / "samples"
FRONTEND_DIST = ROOT_DIR / "frontend" / "dist"

app = FastAPI(
    title="AgriVision Weed Detection API",
    description="YOLOv11s + CNN hybrid weed detection and agronomy analytics backend",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

if METRICS_DIR.exists():
    app.mount("/static/metrics", StaticFiles(directory=str(METRICS_DIR)), name="metrics")
if CNN_DIR.exists():
    app.mount("/static/cnn", StaticFiles(directory=str(CNN_DIR)), name="cnn")
if SAMPLES_DIR.exists():
    app.mount("/static/samples", StaticFiles(directory=str(SAMPLES_DIR)), name="samples")

yolo_service = YoloService(YOLO_WEIGHTS, YOLO_DATA_YAML)
cnn_service = CnnService(CNN_DIR)
metrics_service = MetricsService(METRICS_DIR, CNN_DIR)


def _read_pil_image(raw_bytes: bytes, filename: str) -> Image.Image:
    try:
        return Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image '{filename}': {exc}") from exc


@app.get("/api/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/status", response_model=ModelStatusResponse)
def get_status() -> ModelStatusResponse:
    cnn_models = cnn_service.list_available_models()
    samples = list(SAMPLES_DIR.glob("*.jpg")) + list(SAMPLES_DIR.glob("*.png")) if SAMPLES_DIR.exists() else []
    notes: list[str] = []
    if not YOLO_WEIGHTS.exists():
        notes.append(f"Missing YOLO weights at {YOLO_WEIGHTS}")
    if not cnn_models:
        notes.append("No .keras CNN weights found in models/cnn/. Run cnn_training/train_cnn.py on GPU and drop *_best.keras into models/cnn/.")
    elif not cnn_service.tf_available:
        notes.append("CNN weights detected, but TensorFlow is not installed in the backend Python environment.")

    return ModelStatusResponse(
        yolo_loaded=YOLO_WEIGHTS.exists(),
        yolo_model_path=str(YOLO_WEIGHTS.relative_to(ROOT_DIR)),
        yolo_classes=yolo_service.classes,
        cnn_loaded=bool(cnn_models) and cnn_service.tf_available,
        cnn_available_models=cnn_models,
        active_cnn_model=cnn_service.resolve_model_name(),
        cnn_classes=cnn_service.class_names,
        cnn_calibrated=cnn_service.calibration is not None,
        tensorflow_available=cnn_service.tf_available,
        samples_count=len(samples),
        notes=notes,
    )


@app.get("/api/samples", response_model=list[SampleImageInfo])
def list_samples() -> list[SampleImageInfo]:
    if not SAMPLES_DIR.exists():
        return []
    out: list[SampleImageInfo] = []
    for img_path in sorted(SAMPLES_DIR.iterdir()):
        if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue
        with Image.open(img_path) as im:
            w, h = im.size
        out.append(SampleImageInfo(filename=img_path.name, url=f"/static/samples/{img_path.name}", width=w, height=h))
    return out


@app.get("/api/metrics", response_model=MetricsOverviewResponse)
def get_metrics() -> MetricsOverviewResponse:
    yolo_plots, cnn_plots = metrics_service.list_plots()
    return MetricsOverviewResponse(
        yolo_training_epochs=metrics_service.get_yolo_training_epochs(),
        yolo_config=metrics_service.get_yolo_config(),
        yolo_test_summary=metrics_service.get_yolo_test_summary(),
        yolo_per_class_ap50=metrics_service.get_yolo_per_class_ap50(),
        yolo_plots=yolo_plots,
        cnn_metrics=metrics_service.get_cnn_metrics(),
        cnn_plots=cnn_plots,
        dataset_stats=metrics_service.get_dataset_stats(),
    )


@app.post("/api/detect", response_model=DetectionResponse)
async def detect_single(
    file: UploadFile = File(...),
    mode: Literal["yolo", "cnn", "hybrid"] = Form("yolo"),
    conf: float = Form(0.25),
    iou: float = Form(0.45),
    cnn_model: str | None = Form(None),
    include_annotated: bool = Form(True),
) -> DetectionResponse:
    raw = await file.read()
    image = _read_pil_image(raw, file.filename or "upload.jpg")
    w, h = image.size

    if mode == "cnn":
        try:
            preds, chosen_cnn, cnn_ms = await run_in_threadpool(
                cnn_service.predict_batch, [image], cnn_model
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ImportError as exc:
            raise HTTPException(status_code=503, detail="TensorFlow is required for CNN inference.") from exc

        top = preds[0]
        is_weed = top.label in WEED_CLASSES
        summary = AgronomySummary(
            total_detections=1,
            crop_count=0 if is_weed else 1,
            weed_count=1 if is_weed else 0,
            weed_ratio_percent=100.0 if is_weed else 0.0,
            weed_area_percent=100.0 if is_weed else 0.0,
            severity="Moderate" if is_weed else "Clean",
            dominant_weed=top.label if is_weed else None,
            species_counts={top.label: 1},
            recommendation=(
                f"CNN patch classified as {top.label.replace('_', ' ')} ({top.confidence:.1%} confidence)."
                if is_weed
                else f"CNN patch classified as healthy crop ({top.confidence:.1%} confidence)."
            ),
        )
        return DetectionResponse(
            filename=file.filename or "upload.jpg",
            image_width=w,
            image_height=h,
            mode="cnn",
            model_name=chosen_cnn,
            cnn_model_name=chosen_cnn,
            inference_ms=cnn_ms,
            detections=[],
            cnn_classification=top,
            summary=summary,
            annotated_image_base64=None,
        )

    detections, yolo_ms = await run_in_threadpool(
        yolo_service.predict, image, conf, iou
    )
    total_ms = yolo_ms
    chosen_cnn: str | None = None

    if mode == "hybrid" and detections:
        crops = [crop_for_cnn(image, d.box) for d in detections]
        try:
            cnn_preds, chosen_cnn, cnn_ms = await run_in_threadpool(
                cnn_service.predict_batch, crops, cnn_model
            )
            total_ms = round(yolo_ms + cnn_ms, 2)
            for det, pred in zip(detections, cnn_preds):
                pred.agrees_with_yolo = pred.label == det.label
                det.cnn_verification = pred
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    summary = compute_agronomy_summary(detections, w, h)
    annotated = (
        await run_in_threadpool(render_annotated_base64, image, detections)
        if include_annotated
        else None
    )

    return DetectionResponse(
        filename=file.filename or "upload.jpg",
        image_width=w,
        image_height=h,
        mode=mode,
        model_name="YOLO11s (best.pt)",
        cnn_model_name=chosen_cnn,
        inference_ms=total_ms,
        detections=detections,
        cnn_classification=None,
        summary=summary,
        annotated_image_base64=annotated,
    )


@app.post("/api/detect-batch", response_model=BatchDetectionResponse)
async def detect_batch(
    files: list[UploadFile] = File(...),
    conf: float = Form(0.25),
    iou: float = Form(0.45),
    include_annotated: bool = Form(True),
) -> BatchDetectionResponse:
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded.")

    results: list[BatchImageResult] = []
    total_weeds = 0
    total_crops = 0
    total_ms = 0.0

    for f in files:
        raw = await f.read()
        image = _read_pil_image(raw, f.filename or "image.jpg")
        w, h = image.size
        detections, ms = await run_in_threadpool(
            yolo_service.predict, image, conf, iou
        )
        summary = compute_agronomy_summary(detections, w, h)
        annotated = (
            await run_in_threadpool(render_annotated_base64, image, detections)
            if include_annotated
            else None
        )

        total_weeds += summary.weed_count
        total_crops += summary.crop_count
        total_ms += ms

        results.append(
            BatchImageResult(
                filename=f.filename or "image.jpg",
                image_width=w,
                image_height=h,
                inference_ms=ms,
                crop_count=summary.crop_count,
                weed_count=summary.weed_count,
                severity=summary.severity,
                dominant_weed=summary.dominant_weed,
                species_counts=summary.species_counts,
                detections=detections,
                annotated_image_base64=annotated,
            )
        )

    return BatchDetectionResponse(
        total_images=len(results),
        total_weeds=total_weeds,
        total_crops=total_crops,
        avg_inference_ms=round(total_ms / len(results), 2),
        results=results,
    )


if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")
