from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float
    nx1: float = Field(description="Normalized x1 in [0, 1]")
    ny1: float = Field(description="Normalized y1 in [0, 1]")
    nx2: float = Field(description="Normalized x2 in [0, 1]")
    ny2: float = Field(description="Normalized y2 in [0, 1]")


class CnnPredictionSummary(BaseModel):
    label: str
    is_weed: bool
    confidence: float
    weed_probability: float
    crop_probability: float
    probabilities: dict[str, float]
    calibrated: bool = True
    agrees_with_yolo: bool | None = None


class DetectionItem(BaseModel):
    id: int
    class_id: int
    label: str
    is_weed: bool
    confidence: float
    box: BoundingBox
    area_percent: float
    cnn_verification: CnnPredictionSummary | None = None


class AgronomySummary(BaseModel):
    total_detections: int
    crop_count: int
    weed_count: int
    weed_ratio_percent: float
    weed_area_percent: float
    severity: Literal["Clean", "Low", "Moderate", "High", "Critical"]
    dominant_weed: str | None = None
    species_counts: dict[str, int]
    recommendation: str


class DetectionResponse(BaseModel):
    filename: str
    image_width: int
    image_height: int
    mode: Literal["yolo", "cnn", "hybrid"]
    model_name: str
    cnn_model_name: str | None = None
    inference_ms: float
    detections: list[DetectionItem]
    cnn_classification: CnnPredictionSummary | None = None
    summary: AgronomySummary
    annotated_image_base64: str | None = None


class BatchImageResult(BaseModel):
    filename: str
    image_width: int
    image_height: int
    inference_ms: float
    crop_count: int
    weed_count: int
    severity: Literal["Clean", "Low", "Moderate", "High", "Critical"]
    dominant_weed: str | None = None
    species_counts: dict[str, int]
    detections: list[DetectionItem]
    annotated_image_base64: str | None = None


class BatchDetectionResponse(BaseModel):
    total_images: int
    total_weeds: int
    total_crops: int
    avg_inference_ms: float
    results: list[BatchImageResult]


class ModelStatusResponse(BaseModel):
    yolo_loaded: bool
    yolo_model_path: str
    yolo_classes: list[str]
    cnn_loaded: bool
    cnn_available_models: list[str]
    active_cnn_model: str | None
    cnn_classes: list[str]
    cnn_calibrated: bool
    tensorflow_available: bool
    samples_count: int
    notes: list[str]


class SampleImageInfo(BaseModel):
    filename: str
    url: str
    width: int
    height: int


class MetricsOverviewResponse(BaseModel):
    yolo_training_epochs: list[dict[str, Any]]
    yolo_config: dict[str, Any]
    yolo_test_summary: dict[str, Any]
    yolo_per_class_ap50: dict[str, float]
    yolo_plots: list[dict[str, str]]
    cnn_metrics: dict[str, Any] | None = None
    cnn_plots: list[dict[str, str]]
    dataset_stats: dict[str, Any]
