export type InferenceMode = "yolo" | "cnn" | "hybrid";

export interface BoundingBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  nx1: number;
  ny1: number;
  nx2: number;
  ny2: number;
}

export interface CnnPredictionSummary {
  label: string;
  is_weed: boolean;
  confidence: number;
  weed_probability: number;
  crop_probability: number;
  probabilities: Record<string, number>;
  calibrated: boolean;
  agrees_with_yolo?: boolean | null;
}

export interface DetectionItem {
  id: number;
  class_id: number;
  label: string;
  is_weed: boolean;
  confidence: number;
  box: BoundingBox;
  area_percent: number;
  cnn_verification?: CnnPredictionSummary | null;
}

export type SeverityLevel = "Clean" | "Low" | "Moderate" | "High" | "Critical";

export interface AgronomySummary {
  total_detections: number;
  crop_count: number;
  weed_count: number;
  weed_ratio_percent: number;
  weed_area_percent: number;
  severity: SeverityLevel;
  dominant_weed: string | null;
  species_counts: Record<string, number>;
  recommendation: string;
}

export interface DetectionResponse {
  filename: string;
  image_width: number;
  image_height: number;
  mode: InferenceMode;
  model_name: string;
  cnn_model_name: string | null;
  inference_ms: number;
  detections: DetectionItem[];
  cnn_classification: CnnPredictionSummary | null;
  summary: AgronomySummary;
  annotated_image_base64: string | null;
}

export interface BatchImageResult {
  filename: string;
  image_width: number;
  image_height: number;
  inference_ms: number;
  crop_count: number;
  weed_count: number;
  severity: SeverityLevel;
  dominant_weed: string | null;
  species_counts: Record<string, number>;
  detections: DetectionItem[];
  annotated_image_base64: string | null;
}

export interface BatchDetectionResponse {
  total_images: number;
  total_weeds: number;
  total_crops: number;
  avg_inference_ms: number;
  results: BatchImageResult[];
}

export interface ModelStatusResponse {
  yolo_loaded: boolean;
  yolo_model_path: string;
  yolo_classes: string[];
  cnn_loaded: boolean;
  cnn_available_models: string[];
  active_cnn_model: string | null;
  cnn_classes: string[];
  cnn_calibrated: boolean;
  tensorflow_available: boolean;
  samples_count: number;
  notes: string[];
}

export interface SampleImageInfo {
  filename: string;
  url: string;
  width: number;
  height: number;
}

export interface CnnPerClassScore {
  precision: number;
  recall: number;
  "f1-score": number;
  support: number;
}

export interface CnnMetricsPayload {
  model: string;
  test_images: number;
  class_names: string[];
  calibration: {
    A: number;
    W_USED: number[];
  };
  six_class: {
    accuracy: number;
    macro_f1: number;
    per_class: Record<string, CnnPerClassScore>;
  };
  plant_vs_weed: {
    accuracy: number;
    weed: CnnPerClassScore;
    crop: CnnPerClassScore;
  };
  confusion_matrix_counts: number[][];
}

export interface MetricsOverviewResponse {
  yolo_training_epochs: Array<Record<string, number | string | null>>;
  yolo_config: Record<string, unknown>;
  yolo_test_summary: {
    model: string;
    params: string;
    gflops: number;
    imgsz: number;
    test_images: number;
    test_instances: number;
    map50: number;
    map50_95: number;
    precision: number;
    recall: number;
    inference_ms_t4: number;
  };
  yolo_per_class_ap50: Record<string, number>;
  yolo_plots: Array<{ title: string; url: string }>;
  cnn_metrics: CnnMetricsPayload | null;
  cnn_plots: Array<{ title: string; url: string }>;
  dataset_stats: {
    source: string;
    total_images: number;
    split_ratio: string;
    yolo_max_side: number;
    cnn_crop_size: string;
    splits: Record<string, Record<string, number>>;
  };
}
