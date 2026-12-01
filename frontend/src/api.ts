import {
  BatchDetectionResponse,
  DetectionResponse,
  InferenceMode,
  MetricsOverviewResponse,
  ModelStatusResponse,
  SampleImageInfo,
} from "./types";

export const API_BASE_URL = (
  import.meta.env.VITE_API_URL ||
  (import.meta.env.DEV ? "" : "https://weed-detection-major-project.onrender.com")
).replace(/\/+$/, "");

export function resolveAssetUrl(path: string): string {
  if (!path) return path;
  if (/^https?:\/\//i.test(path) || path.startsWith("data:") || path.startsWith("blob:")) {
    return path;
  }
  return `${API_BASE_URL}${path.startsWith("/") ? path : `/${path}`}`;
}

async function handleJson<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const data = await res.json();
      detail = data.detail || detail;
    } catch {
      // ignore non-json error body
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export async function fetchStatus(): Promise<ModelStatusResponse> {
  const res = await fetch(`${API_BASE_URL}/api/status`);
  return handleJson<ModelStatusResponse>(res);
}

export async function fetchSamples(): Promise<SampleImageInfo[]> {
  const res = await fetch(`${API_BASE_URL}/api/samples`);
  return handleJson<SampleImageInfo[]>(res);
}

export async function fetchMetrics(): Promise<MetricsOverviewResponse> {
  const res = await fetch(`${API_BASE_URL}/api/metrics`);
  return handleJson<MetricsOverviewResponse>(res);
}

async function fetchWithTimeout(
  url: string,
  init: RequestInit,
  timeoutMs = 90000
): Promise<Response> {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, { ...init, signal: controller.signal });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") {
      throw new Error(
        "Detection timed out after 90s. Check your Render backend logs (free 512MB RAM instances can stall or OOM when loading YOLO/TensorFlow)."
      );
    }
    throw err;
  } finally {
    window.clearTimeout(timer);
  }
}

export async function runDetection(params: {
  file: Blob;
  filename: string;
  mode: InferenceMode;
  conf: number;
  iou: number;
  cnnModel?: string | null;
}): Promise<DetectionResponse> {
  const form = new FormData();
  form.append("file", params.file, params.filename);
  form.append("mode", params.mode);
  form.append("conf", String(params.conf));
  form.append("iou", String(params.iou));
  form.append("include_annotated", "false");
  if (params.cnnModel) {
    form.append("cnn_model", params.cnnModel);
  }
  const res = await fetchWithTimeout(`${API_BASE_URL}/api/detect`, {
    method: "POST",
    body: form,
  });
  return handleJson<DetectionResponse>(res);
}

export async function runBatchDetection(params: {
  files: File[];
  conf: number;
  iou: number;
}): Promise<BatchDetectionResponse> {
  const form = new FormData();
  params.files.forEach((f) => form.append("files", f, f.name));
  form.append("conf", String(params.conf));
  form.append("iou", String(params.iou));
  form.append("include_annotated", "true");
  const res = await fetchWithTimeout(
    `${API_BASE_URL}/api/detect-batch`,
    {
      method: "POST",
      body: form,
    },
    120000
  );
  return handleJson<BatchDetectionResponse>(res);
}
