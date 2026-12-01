import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  Camera,
  CheckCircle2,
  Download,
  Eye,
  EyeOff,
  FileSpreadsheet,
  Filter,
  Layers,
  Loader2,
  Scan,
  ShieldAlert,
  Sparkles,
  Sprout,
  StopCircle,
  Upload,
} from "lucide-react";
import { resolveAssetUrl, runDetection } from "../api";
import { CLASS_META, SEVERITY_STYLES, formatClassLabel } from "../constants";
import {
  DetectionItem,
  DetectionResponse,
  InferenceMode,
  ModelStatusResponse,
  SampleImageInfo,
} from "../types";
import { DetectionOverlay } from "./DetectionOverlay";

interface WorkbenchViewProps {
  status: ModelStatusResponse | null;
  samples: SampleImageInfo[];
  backendOnline: boolean;
}

interface WeedSpeciesSummary {
  species: string;
  count: number;
  maxConfidence: number;
  avgConfidence: number;
  cnnVerifiedLabel?: string;
  cnnConfidence?: number;
}

export const WorkbenchView: React.FC<WorkbenchViewProps> = ({
  status,
  samples,
  backendOnline,
}) => {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const cropCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const [mode, setMode] = useState<InferenceMode>("yolo");
  const [selectedCnn, setSelectedCnn] = useState<string>("");
  const [conf, setConf] = useState<number>(0.25);
  const [iou, setIou] = useState<number>(0.45);

  const [sourceBlob, setSourceBlob] = useState<Blob | null>(null);
  const [sourceName, setSourceName] = useState<string>("");
  const [previewUrl, setPreviewUrl] = useState<string>("");
  const [imageDims, setImageDims] = useState<{ w: number; h: number }>({ w: 0, h: 0 });

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<DetectionResponse | null>(null);

  const [selectedDet, setSelectedDet] = useState<DetectionItem | null>(null);
  const [hoveredId, setHoveredId] = useState<number | null>(null);
  const [classFilter, setClassFilter] = useState<string>("all");
  const [showBoxes, setShowBoxes] = useState(true);
  const [showLabels, setShowLabels] = useState(true);

  const [cameraActive, setCameraActive] = useState(false);
  const [liveScan, setLiveScan] = useState(false);

  useEffect(() => {
    if (status?.active_cnn_model && !selectedCnn) {
      setSelectedCnn(status.active_cnn_model);
    }
  }, [status, selectedCnn]);

  useEffect(() => {
    return () => {
      stopCamera();
    };
  }, []);

  useEffect(() => {
    if (!selectedDet || !previewUrl || !cropCanvasRef.current) return;
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      const canvas = cropCanvasRef.current;
      if (!canvas) return;
      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      const { x1, y1, x2, y2 } = selectedDet.box;
      const cx = (x1 + x2) / 2;
      const cy = (y1 + y2) / 2;
      const side = Math.max(40, Math.max(x2 - x1, y2 - y1) * 1.25);
      const sx = Math.max(0, cx - side / 2);
      const sy = Math.max(0, cy - side / 2);
      const sw = Math.min(img.width - sx, side);
      const sh = Math.min(img.height - sy, side);
      canvas.width = 224;
      canvas.height = 224;
      ctx.clearRect(0, 0, 224, 224);
      ctx.drawImage(img, sx, sy, sw, sh, 0, 0, 224, 224);
    };
    img.src = previewUrl;
  }, [selectedDet, previewUrl]);

  const executeInference = async (blob: Blob, filename: string, overrideMode?: InferenceMode) => {
    if (!backendOnline) {
      setError("FastAPI backend is offline. Start uvicorn on port 8000 to run live inference.");
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const activeMode = overrideMode ?? mode;
      const res = await runDetection({
        file: blob,
        filename,
        mode: activeMode,
        conf,
        iou,
        cnnModel: selectedCnn || undefined,
      });
      setResult(res);
      setImageDims({ w: res.image_width, h: res.image_height });
      const firstWeed = res.detections.find((d) => d.is_weed);
      setSelectedDet(firstWeed ?? res.detections[0] ?? null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Inference failed");
    } finally {
      setLoading(false);
    }
  };

  const handleFileSelected = (file: File) => {
    stopCamera();
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    setSourceBlob(file);
    setSourceName(file.name);
    setClassFilter("all");
    executeInference(file, file.name);
  };

  const handleSampleClick = async (sample: SampleImageInfo) => {
    stopCamera();
    setError(null);
    try {
      const resp = await fetch(resolveAssetUrl(sample.url));
      const blob = await resp.blob();
      setPreviewUrl(URL.createObjectURL(blob));
      setSourceBlob(blob);
      setSourceName(sample.filename);
      setImageDims({ w: sample.width, h: sample.height });
      setClassFilter("all");
      await executeInference(blob, sample.filename);
    } catch {
      setError(`Could not load sample image ${sample.filename}`);
    }
  };

  const startCamera = async () => {
    setError(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "environment", width: { ideal: 1280 }, height: { ideal: 720 } },
      });
      streamRef.current = stream;
      setCameraActive(true);
      requestAnimationFrame(() => {
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
        }
      });
    } catch {
      setError("Camera access denied or unavailable on this device.");
    }
  };

  const stopCamera = () => {
    setLiveScan(false);
    setCameraActive(false);
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
  };

  const captureFrameAndDetect = async () => {
    const video = videoRef.current;
    if (!video || video.videoWidth === 0) return;
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.drawImage(video, 0, 0);
    const blob = await new Promise<Blob | null>((resolve) =>
      canvas.toBlob((b) => resolve(b), "image/jpeg", 0.9)
    );
    if (!blob) return;
    const url = URL.createObjectURL(blob);
    setPreviewUrl(url);
    setSourceBlob(blob);
    setSourceName(`webcam_${Date.now()}.jpg`);
    await executeInference(blob, "webcam_frame.jpg");
  };

  useEffect(() => {
    if (!liveScan || !cameraActive) return;
    const id = window.setInterval(() => {
      if (!loading) {
        captureFrameAndDetect();
      }
    }, 1500);
    return () => window.clearInterval(id);
  });

  const filteredDetections = useMemo(() => {
    if (!result) return [];
    if (classFilter === "all") return result.detections;
    if (classFilter === "weeds") return result.detections.filter((d) => d.is_weed);
    return result.detections.filter((d) => d.label === classFilter);
  }, [result, classFilter]);

  const weedSpeciesBreakdown = useMemo<WeedSpeciesSummary[]>(() => {
    if (!result) return [];
    if (result.mode === "cnn" && result.cnn_classification) {
      const c = result.cnn_classification;
      return Object.entries(c.probabilities)
        .filter(([cls, prob]) => cls !== "crop" && prob >= 0.01)
        .map(([cls, prob]) => ({
          species: cls,
          count: cls === c.label ? 1 : 0,
          maxConfidence: prob,
          avgConfidence: prob,
        }))
        .sort((a, b) => b.maxConfidence - a.maxConfidence);
    }

    const grouped = new Map<string, DetectionItem[]>();
    result.detections
      .filter((d) => d.is_weed)
      .forEach((d) => {
        const list = grouped.get(d.label) ?? [];
        list.push(d);
        grouped.set(d.label, list);
      });

    return Array.from(grouped.entries())
      .map(([species, items]) => {
        const confs = items.map((i) => i.confidence);
        const topItem = items.reduce((best, cur) =>
          cur.confidence > best.confidence ? cur : best
        );
        return {
          species,
          count: items.length,
          maxConfidence: Math.max(...confs),
          avgConfidence: confs.reduce((a, b) => a + b, 0) / confs.length,
          cnnVerifiedLabel: topItem.cnn_verification?.label,
          cnnConfidence: topItem.cnn_verification?.confidence,
        };
      })
      .sort((a, b) => b.maxConfidence - a.maxConfidence);
  }, [result]);

  const verdict = useMemo(() => {
    if (!result) return null;
    if (result.mode === "cnn" && result.cnn_classification) {
      const c = result.cnn_classification;
      if (c.is_weed) {
        return {
          tone: "weed" as const,
          headline: `Weed Detected: ${formatClassLabel(c.label)}`,
          subtext: `CNN Confidence ${(c.confidence * 100).toFixed(1)}% · Weed likelihood ${(
            c.weed_probability * 100
          ).toFixed(1)}% vs Crop ${(c.crop_probability * 100).toFixed(1)}%`,
        };
      }
      return {
        tone: "crop" as const,
        headline: "Crop Plant Detected — No Weeds",
        subtext: `CNN Confidence ${(c.confidence * 100).toFixed(1)}% · Crop ${(
          c.crop_probability * 100
        ).toFixed(1)}% vs Weed ${(c.weed_probability * 100).toFixed(1)}%`,
      };
    }

    const { weed_count, crop_count } = result.summary;
    if (weed_count > 0 && crop_count > 0) {
      return {
        tone: "weed" as const,
        headline: `Weeds & Crop Plants Detected`,
        subtext: `${weed_count} weed${weed_count > 1 ? "s" : ""} and ${crop_count} crop plant${
          crop_count > 1 ? "s" : ""
        } identified across ${weedSpeciesBreakdown.length} weed species.`,
      };
    }
    if (weed_count > 0) {
      return {
        tone: "weed" as const,
        headline: `${weed_count} Weed${weed_count > 1 ? "s" : ""} Detected`,
        subtext: `No crop plants detected in this view (${weedSpeciesBreakdown.length} weed species).`,
      };
    }
    if (crop_count > 0) {
      return {
        tone: "crop" as const,
        headline: "Crop Plants Only — No Weeds Detected",
        subtext: `${crop_count} healthy crop plant${crop_count > 1 ? "s" : ""} found in the field image.`,
      };
    }
    return {
      tone: "none" as const,
      headline: "No Weeds or Plants Detected",
      subtext: "Try lowering the confidence slider or uploading a clearer plant/field image.",
    };
  }, [result, weedSpeciesBreakdown]);

  const exportAnnotatedPng = () => {
    if (!previewUrl || !result) return;
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      const canvas = document.createElement("canvas");
      canvas.width = img.width;
      canvas.height = img.height;
      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      ctx.drawImage(img, 0, 0);
      const lw = Math.max(2, Math.round(Math.min(img.width, img.height) / 340));
      const fs = Math.max(13, Math.round(Math.min(img.width, img.height) / 56));
      ctx.font = `700 ${fs}px sans-serif`;

      filteredDetections.forEach((det) => {
        const color = CLASS_META[det.label]?.color ?? "#3b82f6";
        ctx.strokeStyle = color;
        ctx.lineWidth = lw;
        ctx.strokeRect(
          det.box.x1,
          det.box.y1,
          det.box.x2 - det.box.x1,
          det.box.y2 - det.box.y1
        );
        const text = `${formatClassLabel(det.label)} ${(det.confidence * 100).toFixed(0)}%`;
        const tw = ctx.measureText(text).width + 12;
        const th = fs + 10;
        const ty = det.box.y1 > th ? det.box.y1 - th : det.box.y1;
        ctx.fillStyle = color;
        ctx.fillRect(det.box.x1, ty, tw, th);
        ctx.fillStyle = "#ffffff";
        ctx.fillText(text, det.box.x1 + 6, ty + fs);
      });

      const a = document.createElement("a");
      a.href = canvas.toDataURL("image/png");
      a.download = `annotated_${result.filename.replace(/\.[^.]+$/, "")}.png`;
      a.click();
    };
    img.src = previewUrl;
  };

  const exportCsv = () => {
    if (!result) return;
    const headers = [
      "id",
      "label",
      "type",
      "yolo_confidence",
      "area_percent",
      "x1",
      "y1",
      "x2",
      "y2",
      "cnn_label",
      "cnn_confidence",
      "agrees",
    ];
    const rows = filteredDetections.map((d) => [
      d.id,
      d.label,
      d.is_weed ? "weed" : "crop",
      d.confidence,
      d.area_percent,
      d.box.x1,
      d.box.y1,
      d.box.x2,
      d.box.y2,
      d.cnn_verification?.label ?? "",
      d.cnn_verification?.confidence ?? "",
      d.cnn_verification?.agrees_with_yolo ?? "",
    ]);
    const csv = [headers.join(","), ...rows.map((r) => r.join(","))].join("\n");
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `detections_${result.filename.replace(/\.[^.]+$/, "")}.csv`;
    a.click();
  };

  const cnnReady = Boolean(status?.cnn_loaded);

  return (
    <div className="space-y-6">
      {/* Control Strip */}
      <div className="grid gap-4 rounded-2xl border border-slate-200 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900 lg:grid-cols-12">
        <div className="lg:col-span-5">
          <div className="mb-2 flex items-center justify-between">
            <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">
              Detection Model Mode
            </p>
            {status?.cnn_available_models && status.cnn_available_models.length > 0 && (
              <select
                value={selectedCnn}
                onChange={(e) => setSelectedCnn(e.target.value)}
                className="rounded-lg border border-slate-200 bg-slate-50 px-2 py-0.5 font-mono text-[11px] text-slate-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
                title="Active CNN Keras checkpoint"
              >
                {status.cnn_available_models.map((m) => (
                  <option key={m} value={m}>
                    CNN: {m}
                  </option>
                ))}
              </select>
            )}
          </div>
          <div className="grid grid-cols-3 gap-2">
            {(
              [
                { id: "yolo", title: "YOLOv11s", sub: "Full Field Boxes" },
                { id: "cnn", title: "CNN", sub: "Single Plant/Weed" },
                { id: "hybrid", title: "Hybrid", sub: "YOLO + CNN Verify" },
              ] as const
            ).map((opt) => {
              const disabled = (opt.id === "cnn" || opt.id === "hybrid") && !cnnReady;
              const active = mode === opt.id;
              return (
                <button
                  key={opt.id}
                  type="button"
                  disabled={disabled}
                  onClick={() => {
                    setMode(opt.id);
                    if (sourceBlob) executeInference(sourceBlob, sourceName, opt.id);
                  }}
                  title={
                    disabled
                      ? "Requires TensorFlow installed locally with models/cnn/weed_cnn.keras"
                      : opt.sub
                  }
                  className={`rounded-xl border px-3 py-2 text-left transition ${
                    active
                      ? "border-emerald-600 bg-emerald-50 text-emerald-900 dark:border-emerald-500 dark:bg-emerald-950/50 dark:text-emerald-200"
                      : "border-slate-200 hover:border-slate-300 dark:border-slate-700 dark:hover:border-slate-600"
                  } ${disabled ? "cursor-not-allowed opacity-45" : ""}`}
                >
                  <div className="text-xs font-bold">{opt.title}</div>
                  <div className="text-[11px] text-slate-500 dark:text-slate-400">{opt.sub}</div>
                </button>
              );
            })}
          </div>
        </div>

        <div className="grid grid-cols-2 gap-4 lg:col-span-4">
          <div>
            <div className="mb-1 flex justify-between text-xs font-medium">
              <span className="text-slate-600 dark:text-slate-300">Confidence</span>
              <span className="font-mono font-bold text-emerald-600">{conf.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={0.1}
              max={0.85}
              step={0.05}
              value={conf}
              onChange={(e) => setConf(parseFloat(e.target.value))}
              onMouseUp={() => sourceBlob && executeInference(sourceBlob, sourceName)}
              onTouchEnd={() => sourceBlob && executeInference(sourceBlob, sourceName)}
              className="w-full accent-emerald-600"
            />
            <p className="mt-1 text-[11px] text-slate-400">Optimal F1 cutoff: 0.25</p>
          </div>

          <div>
            <div className="mb-1 flex justify-between text-xs font-medium">
              <span className="text-slate-600 dark:text-slate-300">NMS IoU</span>
              <span className="font-mono font-bold text-emerald-600">{iou.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={0.2}
              max={0.8}
              step={0.05}
              value={iou}
              onChange={(e) => setIou(parseFloat(e.target.value))}
              onMouseUp={() => sourceBlob && executeInference(sourceBlob, sourceName)}
              onTouchEnd={() => sourceBlob && executeInference(sourceBlob, sourceName)}
              className="w-full accent-emerald-600"
            />
            <p className="mt-1 text-[11px] text-slate-400">Controls overlapping boxes</p>
          </div>
        </div>

        <div className="flex flex-wrap items-center justify-end gap-2 lg:col-span-3">
          <input
            ref={fileInputRef}
            type="file"
            accept="image/*"
            className="hidden"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) handleFileSelected(f);
            }}
          />
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            className="inline-flex items-center gap-2 rounded-xl bg-emerald-600 px-4 py-2.5 text-xs font-semibold text-white shadow-sm transition hover:bg-emerald-700"
          >
            <Upload className="h-4 w-4" />
            Upload Image
          </button>
          <button
            type="button"
            onClick={() => (cameraActive ? stopCamera() : startCamera())}
            className={`inline-flex items-center gap-2 rounded-xl border px-3.5 py-2.5 text-xs font-semibold transition ${
              cameraActive
                ? "border-red-500 bg-red-50 text-red-700 dark:bg-red-950/40 dark:text-red-300"
                : "border-slate-200 bg-white text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
            }`}
          >
            {cameraActive ? <StopCircle className="h-4 w-4" /> : <Camera className="h-4 w-4" />}
            {cameraActive ? "Stop Cam" : "Live Cam"}
          </button>
        </div>
      </div>

      {status && !cnnReady && (
        <div className="flex items-start gap-3 rounded-xl border border-amber-300/70 bg-amber-50/80 px-4 py-3 text-xs text-amber-900 dark:border-amber-700/50 dark:bg-amber-950/30 dark:text-amber-200">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
          <div>
            <span className="font-semibold">CNN weights detected, TensorFlow missing in Python env:</span>{" "}
            <code className="font-mono">models/cnn/weed_cnn.keras</code> is ready. Install{" "}
            <code className="font-mono">tensorflow</code> from{" "}
            <code className="font-mono">backend/requirements.txt</code> to enable{" "}
            <strong>CNN</strong> and <strong>Hybrid (YOLO + CNN)</strong> modes.
          </div>
        </div>
      )}

      {error && (
        <div className="rounded-xl border border-red-300 bg-red-50 px-4 py-3 text-xs font-medium text-red-800 dark:border-red-800 dark:bg-red-950/40 dark:text-red-200">
          {error}
        </div>
      )}

      {/* Main Split Workspace */}
      <div className="grid gap-6 lg:grid-cols-12">
        {/* Left: Visual Viewport & Samples */}
        <div className="space-y-4 lg:col-span-7">
          {cameraActive && (
            <div className="overflow-hidden rounded-2xl border border-emerald-500/40 bg-slate-950 p-3">
              <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-xs text-white">
                <span className="flex items-center gap-2 font-semibold">
                  <span className="h-2 w-2 animate-pulse rounded-full bg-red-500" />
                  Live Field Camera Feed
                </span>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={captureFrameAndDetect}
                    className="rounded-lg bg-emerald-600 px-3 py-1.5 font-semibold hover:bg-emerald-700"
                  >
                    Capture & Detect
                  </button>
                  <button
                    type="button"
                    onClick={() => setLiveScan((v) => !v)}
                    className={`rounded-lg px-3 py-1.5 font-semibold ${
                      liveScan ? "bg-amber-600" : "bg-slate-800 hover:bg-slate-700"
                    }`}
                  >
                    {liveScan ? "Pause Auto-Scan" : "Auto-Scan (1.5s)"}
                  </button>
                </div>
              </div>
              <video ref={videoRef} autoPlay playsInline muted className="max-h-72 w-full rounded-xl object-contain" />
            </div>
          )}

          {/* Canvas Container */}
          <div
            onDragOver={(e) => e.preventDefault()}
            onDrop={(e) => {
              e.preventDefault();
              const f = e.dataTransfer.files?.[0];
              if (f) handleFileSelected(f);
            }}
            className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900"
          >
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Scan className="h-4 w-4 text-emerald-600" />
                <h2 className="text-sm font-bold">
                  {sourceName ? sourceName : "Upload Image to Detect Plants & Weeds"}
                </h2>
                {result && (
                  <span className="rounded-full bg-slate-100 px-2.5 py-0.5 font-mono text-[11px] text-slate-600 dark:bg-slate-800 dark:text-slate-300">
                    {result.image_width}×{result.image_height} · {result.inference_ms} ms
                  </span>
                )}
              </div>

              {result && result.mode !== "cnn" && (
                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    onClick={() => setShowBoxes((v) => !v)}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 px-2.5 py-1 text-xs font-medium hover:bg-slate-50 dark:border-slate-700 dark:hover:bg-slate-800"
                  >
                    {showBoxes ? <Eye className="h-3.5 w-3.5" /> : <EyeOff className="h-3.5 w-3.5" />}
                    Boxes
                  </button>
                  <button
                    type="button"
                    onClick={() => setShowLabels((v) => !v)}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 px-2.5 py-1 text-xs font-medium hover:bg-slate-50 dark:border-slate-700 dark:hover:bg-slate-800"
                  >
                    <Layers className="h-3.5 w-3.5" />
                    Labels {showLabels ? "On" : "Off"}
                  </button>
                  <button
                    type="button"
                    onClick={exportAnnotatedPng}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 px-2.5 py-1 text-xs font-medium hover:bg-slate-50 dark:border-slate-700 dark:hover:bg-slate-800"
                  >
                    <Download className="h-3.5 w-3.5" />
                    PNG
                  </button>
                  <button
                    type="button"
                    onClick={exportCsv}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 px-2.5 py-1 text-xs font-medium hover:bg-slate-50 dark:border-slate-700 dark:hover:bg-slate-800"
                  >
                    <FileSpreadsheet className="h-3.5 w-3.5" />
                    CSV
                  </button>
                </div>
              )}
            </div>

            {previewUrl ? (
              <div className="relative">
                {loading && (
                  <div className="absolute inset-0 z-20 flex items-center justify-center rounded-xl bg-slate-950/45 backdrop-blur-[2px]">
                    <div className="flex items-center gap-2 rounded-xl bg-white px-4 py-2.5 text-xs font-semibold text-slate-900 shadow-lg">
                      <Loader2 className="h-4 w-4 animate-spin text-emerald-600" />
                      Analyzing image with {mode.toUpperCase()}...
                    </div>
                  </div>
                )}
                <DetectionOverlay
                  imageUrl={previewUrl}
                  width={imageDims.w}
                  height={imageDims.h}
                  detections={filteredDetections}
                  selectedId={selectedDet?.id ?? null}
                  hoveredId={hoveredId}
                  showLabels={showLabels}
                  showBoxes={showBoxes && mode !== "cnn"}
                  onSelect={(det) => setSelectedDet(det)}
                  onHover={(id) => setHoveredId(id)}
                />
              </div>
            ) : (
              <div
                onClick={() => fileInputRef.current?.click()}
                className="flex h-80 cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed border-slate-300 bg-slate-50/70 p-6 text-center transition hover:border-emerald-500 hover:bg-emerald-50/30 dark:border-slate-700 dark:bg-slate-950/40"
              >
                <div className="mb-3 rounded-2xl bg-emerald-500/10 p-4 text-emerald-600">
                  <Upload className="h-7 w-7" />
                </div>
                <p className="text-sm font-bold text-slate-800 dark:text-slate-100">
                  Upload a crop or field photo to check for weeds
                </p>
                <p className="mt-1 max-w-md text-xs text-slate-500">
                  Predicts whether the image contains crops or weeds, and identifies each weed species with its confidence score.
                </p>
              </div>
            )}

            {/* Class Filter Bar */}
            {result && result.detections.length > 0 && (
              <div className="mt-3 flex flex-wrap items-center gap-1.5">
                <span className="mr-1 inline-flex items-center gap-1 text-xs font-semibold text-slate-500">
                  <Filter className="h-3.5 w-3.5" /> Filter:
                </span>
                {[
                  { key: "all", label: `All (${result.detections.length})` },
                  { key: "weeds", label: `Weeds Only (${result.summary.weed_count})` },
                  ...Object.entries(result.summary.species_counts).map(([k, count]) => ({
                    key: k,
                    label: `${formatClassLabel(k)} (${count})`,
                  })),
                ].map((f) => (
                  <button
                    key={f.key}
                    type="button"
                    onClick={() => setClassFilter(f.key)}
                    className={`rounded-full px-3 py-1 text-xs font-semibold transition ${
                      classFilter === f.key
                        ? "bg-slate-900 text-white dark:bg-emerald-600"
                        : "bg-slate-100 text-slate-600 hover:bg-slate-200 dark:bg-slate-800 dark:text-slate-300"
                    }`}
                  >
                    {f.label}
                  </button>
                ))}
              </div>
            )}
          </div>

          {/* Sample Gallery */}
          <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900">
            <div className="mb-2.5 flex items-center justify-between">
              <h3 className="text-xs font-bold uppercase tracking-wider text-slate-500">
                Sample Test Field Images
              </h3>
              <span className="text-[11px] text-slate-400">Click to test instantly</span>
            </div>
            {samples.length > 0 ? (
              <div className="grid grid-cols-3 gap-2.5 sm:grid-cols-6">
                {samples.map((s) => (
                  <button
                    key={s.filename}
                    type="button"
                    onClick={() => handleSampleClick(s)}
                    className={`group overflow-hidden rounded-xl border text-left transition ${
                      sourceName === s.filename
                        ? "border-emerald-600 ring-2 ring-emerald-500/30"
                        : "border-slate-200 hover:border-emerald-400 dark:border-slate-700"
                    }`}
                  >
                    <img
                      src={resolveAssetUrl(s.url)}
                      alt={s.filename}
                      className="h-16 w-full object-cover transition group-hover:scale-105"
                    />
                    <div className="truncate bg-slate-50 px-2 py-1 font-mono text-[10px] text-slate-600 dark:bg-slate-800 dark:text-slate-300">
                      {s.filename}
                    </div>
                  </button>
                ))}
              </div>
            ) : (
              <p className="text-xs text-slate-500">
                Start the FastAPI backend to load the 6 test samples from <code className="font-mono">samples/</code>.
              </p>
            )}
          </div>
        </div>

        {/* Right: Clear Verdict -> Weed Species & Confidence -> Inspector */}
        <div className="space-y-4 lg:col-span-5">
          {/* Primary Verdict Card */}
          <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
            <div className="mb-3 flex items-center justify-between">
              <span className="text-xs font-bold uppercase tracking-wider text-slate-500">
                Prediction Verdict
              </span>
              {result && (
                <span
                  className={`rounded-full border px-2.5 py-0.5 text-[11px] font-bold ${
                    SEVERITY_STYLES[result.summary.severity]
                  }`}
                >
                  {result.summary.severity} Pressure
                </span>
              )}
            </div>

            {result && verdict ? (
              <div className="space-y-4">
                <div
                  className={`flex items-start gap-3 rounded-xl border p-4 ${
                    verdict.tone === "weed"
                      ? "border-red-300 bg-red-50/80 text-red-950 dark:border-red-800/60 dark:bg-red-950/35 dark:text-red-100"
                      : verdict.tone === "crop"
                      ? "border-emerald-300 bg-emerald-50/80 text-emerald-950 dark:border-emerald-800/60 dark:bg-emerald-950/35 dark:text-emerald-100"
                      : "border-slate-200 bg-slate-50 text-slate-800 dark:border-slate-700 dark:bg-slate-800/50 dark:text-slate-200"
                  }`}
                >
                  {verdict.tone === "weed" ? (
                    <ShieldAlert className="mt-0.5 h-6 w-6 shrink-0 text-red-600 dark:text-red-400" />
                  ) : (
                    <Sprout className="mt-0.5 h-6 w-6 shrink-0 text-emerald-600 dark:text-emerald-400" />
                  )}
                  <div>
                    <h3 className="text-base font-extrabold leading-snug">{verdict.headline}</h3>
                    <p className="mt-1 text-xs opacity-85">{verdict.subtext}</p>
                  </div>
                </div>

                {/* Plant vs Weed Counts (or CNN Plant-vs-Weed Probabilities) */}
                {result.mode === "cnn" && result.cnn_classification ? (
                  <div className="grid grid-cols-2 gap-3">
                    <div className="rounded-xl border border-red-200/70 bg-red-50/40 p-3 dark:border-red-900/40 dark:bg-red-950/20">
                      <div className="text-[11px] font-semibold text-slate-500">Weed Likelihood</div>
                      <div className="mt-0.5 font-mono text-2xl font-extrabold text-red-600">
                        {(result.cnn_classification.weed_probability * 100).toFixed(1)}%
                      </div>
                    </div>
                    <div className="rounded-xl border border-emerald-200/70 bg-emerald-50/40 p-3 dark:border-emerald-900/40 dark:bg-emerald-950/20">
                      <div className="text-[11px] font-semibold text-slate-500">Crop Plant Likelihood</div>
                      <div className="mt-0.5 font-mono text-2xl font-extrabold text-emerald-600">
                        {(result.cnn_classification.crop_probability * 100).toFixed(1)}%
                      </div>
                    </div>
                  </div>
                ) : (
                  <div className="grid grid-cols-3 gap-2.5">
                    <div className="rounded-xl bg-slate-50 p-3 dark:bg-slate-800/70">
                      <div className="text-[11px] font-medium text-slate-500">Weeds Found</div>
                      <div className="mt-0.5 text-xl font-extrabold text-red-600">
                        {result.summary.weed_count}
                      </div>
                    </div>
                    <div className="rounded-xl bg-slate-50 p-3 dark:bg-slate-800/70">
                      <div className="text-[11px] font-medium text-slate-500">Crop Plants</div>
                      <div className="mt-0.5 text-xl font-extrabold text-emerald-600">
                        {result.summary.crop_count}
                      </div>
                    </div>
                    <div className="rounded-xl bg-slate-50 p-3 dark:bg-slate-800/70">
                      <div className="text-[11px] font-medium text-slate-500">Weed Area</div>
                      <div className="mt-0.5 text-xl font-extrabold text-amber-600">
                        {result.summary.weed_area_percent}%
                      </div>
                    </div>
                  </div>
                )}

                {/* Identified Weed Species & Confidence Scores */}
                {weedSpeciesBreakdown.length > 0 && (
                  <div className="space-y-2.5 rounded-xl border border-slate-200 p-3.5 dark:border-slate-800">
                    <div className="flex items-center justify-between">
                      <h4 className="text-xs font-bold uppercase tracking-wider text-slate-600 dark:text-slate-300">
                        Identified Weed Types & Confidence
                      </h4>
                      {result.cnn_classification?.calibrated && (
                        <span className="rounded bg-emerald-500/10 px-2 py-0.5 font-mono text-[10px] font-semibold text-emerald-700 dark:text-emerald-300">
                          Calibrated CNN
                        </span>
                      )}
                    </div>
                    {weedSpeciesBreakdown.map((item) => {
                      const meta = CLASS_META[item.species];
                      const pct = (item.maxConfidence * 100).toFixed(1);
                      return (
                        <div
                          key={item.species}
                          className="space-y-1.5 rounded-lg bg-slate-50/80 p-2.5 dark:bg-slate-800/60"
                        >
                          <div className="flex items-center justify-between text-xs">
                            <span className="flex items-center gap-2 font-bold text-slate-900 dark:text-white">
                              <span
                                className="h-2.5 w-2.5 rounded-full"
                                style={{ backgroundColor: meta?.color ?? "#ef4444" }}
                              />
                              {formatClassLabel(item.species)}
                              {item.count > 0 && (
                                <span className="rounded-full bg-slate-200 px-1.5 py-0.2 text-[10px] font-semibold text-slate-700 dark:bg-slate-700 dark:text-slate-200">
                                  ×{item.count}
                                </span>
                              )}
                            </span>
                            <span className="font-mono font-extrabold text-slate-900 dark:text-white">
                              {pct}% confidence
                            </span>
                          </div>
                          <div className="h-2 w-full overflow-hidden rounded-full bg-slate-200 dark:bg-slate-700">
                            <div
                              className="h-full rounded-full transition-all duration-300"
                              style={{
                                width: `${Math.min(100, item.maxConfidence * 100)}%`,
                                backgroundColor: meta?.color ?? "#ef4444",
                              }}
                            />
                          </div>
                          {item.cnnVerifiedLabel && (
                            <div className="text-[11px] text-slate-500 dark:text-slate-400">
                              CNN verification:{" "}
                              <strong className="text-slate-700 dark:text-slate-200">
                                {formatClassLabel(item.cnnVerifiedLabel)} (
                                {((item.cnnConfidence ?? 0) * 100).toFixed(1)}%)
                              </strong>
                            </div>
                          )}
                        </div>
                      );
                    })}
                  </div>
                )}

                <div className="rounded-xl border border-emerald-500/20 bg-emerald-500/5 p-3 text-xs text-slate-700 dark:text-slate-200">
                  <div className="mb-1 flex items-center gap-1.5 font-bold text-emerald-700 dark:text-emerald-300">
                    <Sparkles className="h-3.5 w-3.5" />
                    Agronomy Recommendation
                  </div>
                  {result.summary.recommendation}
                </div>
              </div>
            ) : (
              <p className="py-8 text-center text-xs text-slate-500">
                Upload an image or click a sample field photo to see whether weeds or crop plants are present, along with the detected weed type and confidence score.
              </p>
            )}
          </div>

          {/* Selected Box Inspector */}
          {selectedDet && (
            <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900">
              <div className="mb-3 flex items-center justify-between">
                <h3 className="text-sm font-bold">Detection #{selectedDet.id} Inspector</h3>
                <span
                  className={`rounded-full border px-2 py-0.5 text-[11px] font-bold ${
                    CLASS_META[selectedDet.label]?.badgeBg ?? ""
                  }`}
                >
                  {formatClassLabel(selectedDet.label)}
                </span>
              </div>
              <div className="flex gap-3">
                <canvas
                  ref={cropCanvasRef}
                  className="h-24 w-24 shrink-0 rounded-xl border border-slate-200 bg-slate-100 object-cover dark:border-slate-700"
                />
                <div className="space-y-1 text-xs">
                  <div>
                    <span className="text-slate-500">YOLO Confidence:</span>{" "}
                    <span className="font-mono font-bold">
                      {(selectedDet.confidence * 100).toFixed(1)}%
                    </span>
                  </div>
                  <div>
                    <span className="text-slate-500">Canopy Area:</span>{" "}
                    <span className="font-mono font-semibold">{selectedDet.area_percent}%</span>
                  </div>
                  <div>
                    <span className="text-slate-500">Category:</span>{" "}
                    <span className="font-semibold">
                      {selectedDet.is_weed ? "Weed Species" : "Crop Plant"}
                    </span>
                  </div>
                  {selectedDet.cnn_verification && (
                    <div className="pt-1">
                      <span
                        className={`inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-[11px] font-semibold ${
                          selectedDet.cnn_verification.agrees_with_yolo
                            ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                            : "bg-amber-500/15 text-amber-700 dark:text-amber-300"
                        }`}
                      >
                        <CheckCircle2 className="h-3 w-3" />
                        CNN: {formatClassLabel(selectedDet.cnn_verification.label)} (
                        {(selectedDet.cnn_verification.confidence * 100).toFixed(1)}%)
                      </span>
                    </div>
                  )}
                </div>
              </div>
              <p className="mt-2.5 text-[11px] text-slate-500">
                {CLASS_META[selectedDet.label]?.description}
              </p>
            </div>
          )}

          {/* Detections List */}
          {filteredDetections.length > 0 && (
            <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900">
              <h3 className="mb-2.5 text-sm font-bold">
                All Detected Objects ({filteredDetections.length})
              </h3>
              <div className="scrollbar-thin max-h-56 space-y-1.5 overflow-y-auto pr-1">
                {filteredDetections.map((det) => (
                  <button
                    key={det.id}
                    type="button"
                    onClick={() => setSelectedDet(det)}
                    onMouseEnter={() => setHoveredId(det.id)}
                    onMouseLeave={() => setHoveredId(null)}
                    className={`flex w-full items-center justify-between rounded-xl border px-3 py-2 text-left text-xs transition ${
                      selectedDet?.id === det.id
                        ? "border-emerald-500 bg-emerald-50/70 dark:bg-emerald-950/40"
                        : "border-slate-100 hover:bg-slate-50 dark:border-slate-800 dark:hover:bg-slate-800/60"
                    }`}
                  >
                    <span className="flex items-center gap-2 font-semibold">
                      <span
                        className="h-2.5 w-2.5 rounded-full"
                        style={{ backgroundColor: CLASS_META[det.label]?.color ?? "#64748b" }}
                      />
                      #{det.id} {formatClassLabel(det.label)}
                      <span className="text-[10px] font-normal text-slate-400">
                        ({det.is_weed ? "Weed" : "Crop"})
                      </span>
                    </span>
                    <span className="font-mono font-bold text-slate-700 dark:text-slate-200">
                      {(det.confidence * 100).toFixed(1)}%
                    </span>
                  </button>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
