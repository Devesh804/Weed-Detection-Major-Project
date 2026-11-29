from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import yaml


class MetricsService:
    def __init__(self, metrics_dir: Path, cnn_dir: Path) -> None:
        self.metrics_dir = metrics_dir
        self.cnn_dir = cnn_dir

    def get_yolo_training_epochs(self) -> list[dict[str, Any]]:
        csv_path = self.metrics_dir / "yolo_baseline" / "results.csv"
        if not csv_path.exists():
            return []
        rows: list[dict[str, Any]] = []
        with csv_path.open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for raw in reader:
                cleaned = {k.strip(): _to_number(v) for k, v in raw.items() if k}
                rows.append(cleaned)
        return rows

    def get_yolo_config(self) -> dict[str, Any]:
        args_path = self.metrics_dir / "yolo_baseline" / "args.yaml"
        if not args_path.exists():
            return {}
        data = yaml.safe_load(args_path.read_text(encoding="utf-8")) or {}
        keys = ["model", "epochs", "patience", "batch", "imgsz", "optimizer", "lr0", "flipud", "fliplr", "mosaic"]
        return {k: data.get(k) for k in keys if k in data}

    def get_yolo_test_summary(self) -> dict[str, Any]:
        return {
            "model": "YOLO11s",
            "params": "9,415,122",
            "gflops": 21.4,
            "imgsz": 1024,
            "test_images": 112,
            "test_instances": 1788,
            "map50": 0.8094,
            "map50_95": 0.4344,
            "precision": 0.7264,
            "recall": 0.7514,
            "inference_ms_t4": 19.0,
        }

    def get_yolo_per_class_ap50(self) -> dict[str, float]:
        return {
            "horseweed": 0.917,
            "ragweed": 0.824,
            "kochia": 0.820,
            "redroot_pigweed": 0.805,
            "crop": 0.797,
            "waterhemp": 0.693,
        }

    def list_plots(self, base_url_prefix: str = "/static/metrics") -> tuple[list[dict[str, str]], list[dict[str, str]]]:
        yolo_plots: list[dict[str, str]] = []
        yolo_candidates = [
            ("yolo_baseline/results.png", "YOLO Training Loss & Val Curves (58 Epochs)"),
            ("yolo_test/confusion_matrix_normalized.png", "YOLO Test Normalized Confusion Matrix"),
            ("yolo_test/confusion_matrix.png", "YOLO Test Raw Confusion Matrix"),
            ("yolo_test/BoxPR_curve.png", "YOLO Precision-Recall Curve (mAP@50 = 0.809)"),
            ("yolo_test/BoxF1_curve.png", "YOLO F1-Confidence Curve"),
            ("yolo_test/BoxP_curve.png", "YOLO Precision-Confidence Curve"),
            ("yolo_test/BoxR_curve.png", "YOLO Recall-Confidence Curve"),
        ]
        for rel, title in yolo_candidates:
            if (self.metrics_dir / rel).exists():
                yolo_plots.append({"title": title, "url": f"{base_url_prefix}/{rel}"})

        cnn_plots: list[dict[str, str]] = []
        cnn_candidates = [
            ("cnn/cnn_confusion_matrix.png", "CNN 6-Class Confusion Matrix (91.0% Acc)"),
            ("cnn/cnn_plant_vs_weed_matrix.png", "CNN Plant vs Weed Matrix (93.8% Acc)"),
            ("cnn/cnn_per_class_metrics.png", "CNN Per-Class Precision / Recall / F1"),
        ]
        for rel, title in cnn_candidates:
            if (self.metrics_dir / rel).exists():
                cnn_plots.append({"title": title, "url": f"{base_url_prefix}/{rel}"})

        return yolo_plots, cnn_plots

    def get_cnn_metrics(self) -> dict[str, Any] | None:
        for candidate in [self.metrics_dir / "cnn" / "cnn_metrics.json", self.cnn_dir / "cnn_metrics.json"]:
            if candidate.exists():
                return json.loads(candidate.read_text(encoding="utf-8"))
        return None

    def get_dataset_stats(self) -> dict[str, Any]:
        return {
            "source": "Project-AgML/weed_crop_detection (Hugging Face)",
            "total_images": 1120,
            "split_ratio": "70% Train / 20% Val / 10% Test (stratified by crop)",
            "yolo_max_side": 1280,
            "cnn_crop_size": "224x224 (1.2x padded bounding boxes)",
            "splits": {
                "train": {"crop": 9871, "ragweed": 742, "kochia": 608, "waterhemp": 473, "redroot_pigweed": 454, "horseweed": 280, "total": 12428},
                "val": {"crop": 2725, "ragweed": 261, "kochia": 145, "waterhemp": 140, "redroot_pigweed": 130, "horseweed": 76, "total": 3477},
                "test": {"crop": 1423, "ragweed": 83, "kochia": 98, "waterhemp": 82, "redroot_pigweed": 51, "horseweed": 51, "total": 1788},
            },
        }


def _to_number(val: str | None) -> float | int | str | None:
    if val is None:
        return None
    s = val.strip()
    if not s:
        return None
    try:
        if "." not in s and "e" not in s.lower():
            return int(s)
        return float(s)
    except ValueError:
        return s
