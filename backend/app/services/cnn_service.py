from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from app.schemas import CnnPredictionSummary

WEED_CLASSES = {"kochia", "horseweed", "waterhemp", "ragweed", "redroot_pigweed"}


class CnnService:
    """Loads Keras .keras classifier in models/cnn/ with optional calibration.json (CNNPart2.ipynb)."""

    def __init__(self, cnn_dir: Path) -> None:
        self.cnn_dir = cnn_dir
        self.class_names = self._load_class_names()
        self.calibration = self._load_calibration()
        self.models: dict[str, Any] = {}
        self.active_model_name: str | None = None
        self.tf_available = self._check_tf()

    def _check_tf(self) -> bool:
        try:
            import tensorflow as _tf  # noqa: F401
            return True
        except Exception:
            return False

    def _load_class_names(self) -> list[str]:
        path = self.cnn_dir / "class_names.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        return ["crop", "horseweed", "kochia", "ragweed", "redroot_pigweed", "waterhemp"]

    def _load_calibration(self) -> tuple[np.ndarray, float] | None:
        path = self.cnn_dir / "calibration.json"
        if not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        w_used = np.asarray(data.get("W_USED", []), dtype=np.float32)
        alpha = float(data.get("A", 0.0))
        if w_used.shape == (len(self.class_names),):
            return w_used, alpha
        return None

    def list_available_models(self) -> list[str]:
        if not self.cnn_dir.exists():
            return []
        files = sorted(self.cnn_dir.glob("*.keras"))
        return [f.name for f in files]

    def resolve_model_name(self, requested: str | None = None) -> str | None:
        available = self.list_available_models()
        if not available:
            return None
        if requested and requested in available:
            return requested
        if self.active_model_name and self.active_model_name in available:
            return self.active_model_name
        # Prefer calibrated exported weed_cnn.keras, then stage2 checkpoints
        if "weed_cnn.keras" in available:
            return "weed_cnn.keras"
        stage2 = [m for m in available if "stage2" in m]
        return stage2[0] if stage2 else available[0]

    def ensure_loaded(self, model_name: str | None = None) -> tuple[Any, str]:
        chosen = self.resolve_model_name(model_name)
        if chosen is None:
            raise FileNotFoundError(
                f"No .keras CNN weights found in {self.cnn_dir}. "
                "Place weed_cnn.keras or *_stage2_best.keras into models/cnn/."
            )
        if chosen not in self.models:
            import tensorflow as tf

            model_path = self.cnn_dir / chosen
            self.models[chosen] = tf.keras.models.load_model(str(model_path), compile=False)
        self.active_model_name = chosen
        return self.models[chosen], chosen

    def _apply_calibration(self, row: np.ndarray) -> tuple[np.ndarray, bool]:
        if self.calibration is None:
            total = float(np.sum(row)) or 1.0
            return row / total, False
        w_used, alpha = self.calibration
        adjusted = row / (w_used ** alpha)
        total = float(np.sum(adjusted)) or 1.0
        return adjusted / total, True

    def predict_batch(
        self,
        images: list[Image.Image],
        model_name: str | None = None,
    ) -> tuple[list[CnnPredictionSummary], str, float]:
        if not images:
            return [], "", 0.0
        model, chosen = self.ensure_loaded(model_name)
        t0 = time.perf_counter()

        batch = np.stack(
            [
                np.asarray(img.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR), dtype=np.float32)
                for img in images
            ],
            axis=0,
        )
        raw_preds = model.predict(batch, verbose=False)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        summaries: list[CnnPredictionSummary] = []
        for raw_row in raw_preds:
            cal_row, is_calibrated = self._apply_calibration(np.asarray(raw_row, dtype=np.float32))
            probs = {
                cls: round(float(prob), 4)
                for cls, prob in zip(self.class_names, cal_row)
            }
            top_idx = int(np.argmax(cal_row))
            top_label = self.class_names[top_idx]
            crop_prob = round(float(probs.get("crop", 0.0)), 4)
            weed_prob = round(sum(v for k, v in probs.items() if k in WEED_CLASSES), 4)

            summaries.append(
                CnnPredictionSummary(
                    label=top_label,
                    is_weed=top_label in WEED_CLASSES,
                    confidence=round(float(cal_row[top_idx]), 4),
                    weed_probability=weed_prob,
                    crop_probability=crop_prob,
                    probabilities=dict(sorted(probs.items(), key=lambda kv: kv[1], reverse=True)),
                    calibrated=is_calibrated,
                )
            )
        return summaries, chosen, elapsed_ms
