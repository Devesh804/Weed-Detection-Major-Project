from __future__ import annotations

import base64
import io
import os
import time
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont
import yaml

from app.schemas import AgronomySummary, BoundingBox, DetectionItem

DEFAULT_YOLO_IMGSZ = int(os.getenv("YOLO_IMGSZ", "640"))

WEED_CLASSES = {"kochia", "horseweed", "waterhemp", "ragweed", "redroot_pigweed"}

CLASS_COLORS: dict[str, tuple[int, int, int]] = {
    "crop": (16, 185, 129),            # emerald
    "kochia": (245, 158, 11),          # amber
    "horseweed": (239, 68, 68),        # red
    "waterhemp": (168, 85, 247),       # purple
    "ragweed": (249, 115, 22),         # orange
    "redroot_pigweed": (236, 72, 153), # pink
}


def compute_agronomy_summary(
    detections: list[DetectionItem],
    img_w: int,
    img_h: int,
) -> AgronomySummary:
    species_counts: dict[str, int] = {}
    weed_count = 0
    crop_count = 0
    weed_area = 0.0

    for d in detections:
        species_counts[d.label] = species_counts.get(d.label, 0) + 1
        if d.is_weed:
            weed_count += 1
            weed_area += d.area_percent
        else:
            crop_count += 1

    total = len(detections)
    weed_ratio = round((weed_count / total) * 100, 1) if total > 0 else 0.0
    weed_area_pct = round(min(100.0, weed_area), 2)

    weed_species = {k: v for k, v in species_counts.items() if k in WEED_CLASSES}
    dominant_weed = max(weed_species, key=weed_species.get) if weed_species else None

    if weed_count == 0:
        severity = "Clean"
        recommendation = "No weed pressure detected. Maintain standard crop monitoring schedule."
    elif weed_count <= 2 and weed_area_pct < 5.0:
        severity = "Low"
        recommendation = (
            f"Localized {dominant_weed.replace('_', ' ')} presence. "
            "Targeted spot-weeding or precision micro-spray recommended."
        )
    elif weed_count <= 5 and weed_area_pct < 15.0:
        severity = "Moderate"
        recommendation = (
            f"Moderate infestation led by {dominant_weed.replace('_', ' ')}. "
            "Schedule variable-rate spot herbicide application in flagged zones."
        )
    elif weed_count <= 10 and weed_area_pct < 30.0:
        severity = "High"
        recommendation = (
            f"High weed competition ({weed_count} weeds). "
            "Prioritize targeted post-emergence herbicide pass to prevent yield loss."
        )
    else:
        severity = "Critical"
        recommendation = (
            f"Critical weed density ({weed_count} detections, ~{weed_area_pct}% canopy coverage). "
            "Immediate field intervention required."
        )

    return AgronomySummary(
        total_detections=total,
        crop_count=crop_count,
        weed_count=weed_count,
        weed_ratio_percent=weed_ratio,
        weed_area_percent=weed_area_pct,
        severity=severity,
        dominant_weed=dominant_weed,
        species_counts=species_counts,
        recommendation=recommendation,
    )


def crop_for_cnn(image: Image.Image, box: BoundingBox, scale: float = 1.2) -> Image.Image:
    """Match MP_Yolo_Part.ipynb 1.2x square crop preprocessing for the CNN classifier."""
    w, h = image.size
    cx = (box.x1 + box.x2) / 2.0
    cy = (box.y1 + box.y2) / 2.0
    side = max(box.x2 - box.x1, box.y2 - box.y1) * scale
    left = int(max(0, cx - side / 2.0))
    top = int(max(0, cy - side / 2.0))
    right = int(min(w, cx + side / 2.0))
    bottom = int(min(h, cy + side / 2.0))
    if right <= left or bottom <= top:
        return image.resize((224, 224))
    return image.crop((left, top, right, bottom)).resize((224, 224), Image.Resampling.BILINEAR)


def render_annotated_base64(image: Image.Image, detections: list[DetectionItem]) -> str:
    canvas = image.copy().convert("RGB")
    draw = ImageDraw.Draw(canvas)
    line_w = max(2, round(min(canvas.size) / 320))
    font = ImageFont.load_default()

    for det in detections:
        color = CLASS_COLORS.get(det.label, (59, 130, 246))
        x1, y1, x2, y2 = det.box.x1, det.box.y1, det.box.x2, det.box.y2
        draw.rectangle([x1, y1, x2, y2], outline=color, width=line_w)

        caption = f"{det.label} {det.confidence:.0%}"
        if det.cnn_verification is not None:
            caption += f" | CNN:{det.cnn_verification.label}"

        bbox = draw.textbbox((x1, y1), caption, font=font)
        tw = bbox[2] - bbox[0] + 8
        th = bbox[3] - bbox[1] + 6
        ty = max(0, y1 - th)
        draw.rectangle([x1, ty, x1 + tw, ty + th], fill=color)
        draw.text((x1 + 4, ty + 3), caption, fill=(255, 255, 255), font=font)

    buf = io.BytesIO()
    canvas.save(buf, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class YoloService:
    def __init__(self, model_path: Path, data_yaml_path: Path) -> None:
        self.model_path = model_path
        self.data_yaml_path = data_yaml_path
        self.model: Any = None
        self.load_error: str | None = None
        self.classes = self._load_classes()

    def _load_classes(self) -> list[str]:
        if self.data_yaml_path.exists():
            data = yaml.safe_load(self.data_yaml_path.read_text(encoding="utf-8"))
            names = data.get("names", {})
            if isinstance(names, dict):
                return [names[k] for k in sorted(names.keys())]
            if isinstance(names, list):
                return list(names)
        return ["crop", "kochia", "horseweed", "waterhemp", "ragweed", "redroot_pigweed"]

    def ensure_loaded(self) -> Any:
        if self.model is not None:
            return self.model
        if not self.model_path.exists():
            raise FileNotFoundError(f"YOLO weights not found at {self.model_path}")
        try:
            import torch
            from ultralytics import YOLO

            if not torch.cuda.is_available():
                torch.set_num_threads(min(2, os.cpu_count() or 1))

            self.model = YOLO(str(self.model_path))
            return self.model
        except Exception as exc:
            self.load_error = str(exc)
            raise

    def predict(
        self,
        image: Image.Image,
        conf: float = 0.25,
        iou: float = 0.45,
        imgsz: int | None = None,
    ) -> tuple[list[DetectionItem], float]:
        model = self.ensure_loaded()
        target_imgsz = imgsz if imgsz is not None else DEFAULT_YOLO_IMGSZ
        t0 = time.perf_counter()
        results = model.predict(image, imgsz=target_imgsz, conf=conf, iou=iou, verbose=False)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        w, h = image.size
        img_area = max(1.0, float(w * h))
        detections: list[DetectionItem] = []

        if results and results[0].boxes is not None:
            boxes = results[0].boxes
            names_map = results[0].names or {i: n for i, n in enumerate(self.classes)}
            xyxy_list = boxes.xyxy.cpu().tolist()
            confs = boxes.conf.cpu().tolist()
            clss = boxes.cls.cpu().tolist()

            for idx, (coords, score, cls_raw) in enumerate(zip(xyxy_list, confs, clss)):
                cls_id = int(cls_raw)
                label = str(names_map.get(cls_id, f"class_{cls_id}"))
                x1, y1, x2, y2 = [float(v) for v in coords]
                box_area = max(0.0, (x2 - x1) * (y2 - y1))
                detections.append(
                    DetectionItem(
                        id=idx + 1,
                        class_id=cls_id,
                        label=label,
                        is_weed=label in WEED_CLASSES,
                        confidence=round(float(score), 4),
                        box=BoundingBox(
                            x1=round(x1, 2),
                            y1=round(y1, 2),
                            x2=round(x2, 2),
                            y2=round(y2, 2),
                            nx1=round(x1 / w, 5),
                            ny1=round(y1 / h, 5),
                            nx2=round(x2 / w, 5),
                            ny2=round(y2 / h, 5),
                        ),
                        area_percent=round((box_area / img_area) * 100.0, 3),
                    )
                )

        detections.sort(key=lambda d: d.confidence, reverse=True)
        for i, d in enumerate(detections, start=1):
            d.id = i

        return detections, elapsed_ms
