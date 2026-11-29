import React, { useRef, useState } from "react";
import { Download, FileSpreadsheet, FolderUp, Loader2, Trash2 } from "lucide-react";
import { runBatchDetection } from "../api";
import { SEVERITY_STYLES, formatClassLabel } from "../constants";
import { BatchDetectionResponse } from "../types";

export const BatchView: React.FC<{ backendOnline: boolean }> = ({ backendOnline }) => {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [files, setFiles] = useState<File[]>([]);
  const [conf, setConf] = useState(0.25);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [batchResult, setBatchResult] = useState<BatchDetectionResponse | null>(null);

  const runBatch = async () => {
    if (!backendOnline) {
      setError("FastAPI backend is offline. Start uvicorn on port 8000 to process batches.");
      return;
    }
    if (files.length === 0) return;
    setLoading(true);
    setError(null);
    try {
      const res = await runBatchDetection({ files, conf, iou: 0.45 });
      setBatchResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Batch screening failed");
    } finally {
      setLoading(false);
    }
  };

  const exportSummaryCsv = () => {
    if (!batchResult) return;
    const headers = ["filename", "crops", "weeds", "severity", "dominant_weed", "inference_ms"];
    const rows = batchResult.results.map((r) => [
      r.filename,
      r.crop_count,
      r.weed_count,
      r.severity,
      r.dominant_weed ?? "",
      r.inference_ms,
    ]);
    const csv = [headers.join(","), ...rows.map((r) => r.join(","))].join("\n");
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "batch_weed_report.csv";
    a.click();
  };

  return (
    <div className="space-y-6">
      <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h2 className="text-lg font-bold">Batch Field Screening</h2>
            <p className="text-xs text-slate-500">
              Upload multiple drone/field images to screen weed pressure across an entire plot and export a CSV audit.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-3">
            <label className="flex items-center gap-2 text-xs font-medium">
              <span>Conf:</span>
              <input
                type="range"
                min={0.1}
                max={0.8}
                step={0.05}
                value={conf}
                onChange={(e) => setConf(parseFloat(e.target.value))}
                className="w-24 accent-emerald-600"
              />
              <span className="font-mono font-bold text-emerald-600">{conf.toFixed(2)}</span>
            </label>
            <input
              ref={inputRef}
              type="file"
              multiple
              accept="image/*"
              className="hidden"
              onChange={(e) => setFiles(Array.from(e.target.files ?? []))}
            />
            <button
              type="button"
              onClick={() => inputRef.current?.click()}
              className="inline-flex items-center gap-2 rounded-xl border border-slate-200 px-4 py-2 text-xs font-semibold hover:bg-slate-50 dark:border-slate-700 dark:hover:bg-slate-800"
            >
              <FolderUp className="h-4 w-4" />
              Select Images ({files.length})
            </button>
            {files.length > 0 && (
              <>
                <button
                  type="button"
                  onClick={() => {
                    setFiles([]);
                    setBatchResult(null);
                  }}
                  className="inline-flex items-center gap-1 rounded-xl border border-slate-200 px-3 py-2 text-xs font-semibold text-slate-500 hover:text-red-600 dark:border-slate-700"
                >
                  <Trash2 className="h-4 w-4" />
                  Clear
                </button>
                <button
                  type="button"
                  onClick={runBatch}
                  disabled={loading}
                  className="inline-flex items-center gap-2 rounded-xl bg-emerald-600 px-4 py-2 text-xs font-semibold text-white hover:bg-emerald-700 disabled:opacity-60"
                >
                  {loading && <Loader2 className="h-4 w-4 animate-spin" />}
                  Run Batch Analysis
                </button>
              </>
            )}
          </div>
        </div>
        {error && (
          <div className="mt-4 rounded-xl border border-red-300 bg-red-50 px-4 py-2.5 text-xs text-red-700 dark:border-red-800 dark:bg-red-950/40 dark:text-red-200">
            {error}
          </div>
        )}
      </div>

      {batchResult && (
        <>
          <div className="grid gap-4 sm:grid-cols-4">
            <div className="rounded-2xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
              <div className="text-xs text-slate-500">Images Screened</div>
              <div className="mt-1 text-2xl font-extrabold">{batchResult.total_images}</div>
            </div>
            <div className="rounded-2xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
              <div className="text-xs text-slate-500">Total Weeds Flagged</div>
              <div className="mt-1 text-2xl font-extrabold text-red-600">{batchResult.total_weeds}</div>
            </div>
            <div className="rounded-2xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
              <div className="text-xs text-slate-500">Total Crops Detected</div>
              <div className="mt-1 text-2xl font-extrabold text-emerald-600">{batchResult.total_crops}</div>
            </div>
            <div className="flex items-center justify-between rounded-2xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
              <div>
                <div className="text-xs text-slate-500">Avg Latency</div>
                <div className="mt-1 font-mono text-xl font-extrabold">
                  {batchResult.avg_inference_ms} ms
                </div>
              </div>
              <button
                type="button"
                onClick={exportSummaryCsv}
                className="inline-flex items-center gap-1.5 rounded-xl bg-slate-900 px-3 py-2 text-xs font-semibold text-white dark:bg-emerald-600"
              >
                <FileSpreadsheet className="h-4 w-4" />
                CSV
              </button>
            </div>
          </div>

          <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
            {batchResult.results.map((item) => (
              <div
                key={item.filename}
                className="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-sm dark:border-slate-800 dark:bg-slate-900"
              >
                {item.annotated_image_base64 && (
                  <img
                    src={item.annotated_image_base64}
                    alt={item.filename}
                    className="h-52 w-full bg-slate-950 object-contain"
                  />
                )}
                <div className="space-y-2 p-4">
                  <div className="flex items-center justify-between gap-2">
                    <span className="truncate font-mono text-xs font-bold">{item.filename}</span>
                    <span
                      className={`rounded-full border px-2 py-0.5 text-[11px] font-bold ${
                        SEVERITY_STYLES[item.severity]
                      }`}
                    >
                      {item.severity}
                    </span>
                  </div>
                  <div className="flex justify-between text-xs text-slate-500">
                    <span>
                      Weeds: <strong className="text-red-600">{item.weed_count}</strong> · Crops:{" "}
                      <strong className="text-emerald-600">{item.crop_count}</strong>
                    </span>
                    <span className="font-mono">{item.inference_ms} ms</span>
                  </div>
                  {item.dominant_weed && (
                    <div className="text-[11px] text-slate-500">
                      Dominant weed:{" "}
                      <strong className="text-slate-800 dark:text-slate-200">
                        {formatClassLabel(item.dominant_weed)}
                      </strong>
                    </div>
                  )}
                  {item.annotated_image_base64 && (
                    <a
                      href={item.annotated_image_base64}
                      download={`annotated_${item.filename}`}
                      className="inline-flex items-center gap-1.5 text-xs font-semibold text-emerald-600 hover:underline"
                    >
                      <Download className="h-3.5 w-3.5" /> Download Annotated
                    </a>
                  )}
                </div>
              </div>
            ))}
          </div>
        </>
      )}
    </div>
  );
};
