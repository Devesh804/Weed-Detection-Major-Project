import React, { useState } from "react";
import { BarChart3, CheckCircle2, Cpu, Database, Image as ImageIcon, Layers } from "lucide-react";
import { resolveAssetUrl } from "../api";
import { formatClassLabel } from "../constants";
import { MetricsOverviewResponse } from "../types";
import { PerClassApBarChart, TrainingCurveChart } from "./MetricsCharts";

export const EvaluationView: React.FC<{ metrics: MetricsOverviewResponse | null }> = ({
  metrics,
}) => {
  const [curveMode, setCurveMode] = useState<"metrics" | "loss">("metrics");
  const [selectedPlotIdx, setSelectedPlotIdx] = useState(0);

  if (!metrics) {
    return (
      <div className="rounded-2xl border border-slate-200 bg-white p-8 text-center text-sm text-slate-500 dark:border-slate-800 dark:bg-slate-900">
        Connect the FastAPI backend to load live training curves from{" "}
        <code className="font-mono">metrics/yolo_baseline/results.csv</code> and{" "}
        <code className="font-mono">metrics/cnn/cnn_metrics.json</code>.
      </div>
    );
  }

  const yolo = metrics.yolo_test_summary;
  const cnn = metrics.cnn_metrics;
  const allPlots = [...metrics.cnn_plots, ...metrics.yolo_plots];
  const activePlot = allPlots[selectedPlotIdx] ?? allPlots[0];

  return (
    <div className="space-y-6">
      {/* Headline Test KPIs: Both YOLO + CNN */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-6">
        {[
          { label: "YOLO Test mAP@50", value: `${(yolo.map50 * 100).toFixed(1)}%`, sub: "112 held-out images" },
          { label: "YOLO Precision / Recall", value: `${(yolo.precision * 100).toFixed(0)}% / ${(yolo.recall * 100).toFixed(0)}%`, sub: `${yolo.model} @ ${yolo.imgsz}px` },
          {
            label: "CNN Plant vs Weed Acc",
            value: cnn ? `${(cnn.plant_vs_weed.accuracy * 100).toFixed(1)}%` : "—",
            sub: cnn ? `Weed Recall ${(cnn.plant_vs_weed.weed.recall * 100).toFixed(1)}%` : "Pending",
          },
          {
            label: "CNN 6-Class Acc",
            value: cnn ? `${(cnn.six_class.accuracy * 100).toFixed(1)}%` : "—",
            sub: cnn ? `${cnn.test_images} test crops` : "Pending",
          },
          {
            label: "CNN Macro F1",
            value: cnn ? `${(cnn.six_class.macro_f1 * 100).toFixed(1)}%` : "—",
            sub: cnn ? `Calibrated (A=${cnn.calibration.A})` : "Pending",
          },
          { label: "YOLO T4 Latency", value: `${yolo.inference_ms_t4} ms`, sub: `${yolo.gflops} GFLOPs` },
        ].map((card) => (
          <div
            key={card.label}
            className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900"
          >
            <div className="text-[11px] font-medium text-slate-500">{card.label}</div>
            <div className="mt-1 text-xl font-extrabold text-slate-900 dark:text-white">
              {card.value}
            </div>
            <div className="mt-0.5 text-[11px] text-emerald-600">{card.sub}</div>
          </div>
        ))}
      </div>

      {/* Charts Row */}
      <div className="grid gap-6 lg:grid-cols-12">
        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900 lg:col-span-7">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="flex items-center gap-2 text-sm font-bold">
                <BarChart3 className="h-4 w-4 text-emerald-600" />
                YOLOv11s Training Progression (58 Epochs)
              </h3>
              <p className="text-xs text-slate-500">
                Early-stopped baseline at imgsz=1024, batch=8, patience=20
              </p>
            </div>
            <div className="inline-flex rounded-xl bg-slate-100 p-1 text-xs font-semibold dark:bg-slate-800">
              <button
                type="button"
                onClick={() => setCurveMode("metrics")}
                className={`rounded-lg px-3 py-1 transition ${
                  curveMode === "metrics"
                    ? "bg-white text-slate-900 shadow-sm dark:bg-slate-700 dark:text-white"
                    : "text-slate-500"
                }`}
              >
                mAP / P / R
              </button>
              <button
                type="button"
                onClick={() => setCurveMode("loss")}
                className={`rounded-lg px-3 py-1 transition ${
                  curveMode === "loss"
                    ? "bg-white text-slate-900 shadow-sm dark:bg-slate-700 dark:text-white"
                    : "text-slate-500"
                }`}
              >
                Box Loss
              </button>
            </div>
          </div>
          <TrainingCurveChart rows={metrics.yolo_training_epochs} mode={curveMode} />
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900 lg:col-span-5">
          <h3 className="mb-1 text-sm font-bold">YOLOv11s Per-Class Test AP@50</h3>
          <p className="mb-4 text-xs text-slate-500">
            Horseweed leads at 91.7%; Waterhemp is hardest at 69.3%
          </p>
          <PerClassApBarChart scores={metrics.yolo_per_class_ap50} />
        </div>
      </div>

      {/* Model Comparison Table: YOLO vs MobileNetV2 CNN */}
      <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <div className="mb-3">
          <h3 className="flex items-center gap-2 text-sm font-bold">
            <Cpu className="h-4 w-4 text-emerald-600" />
            Model Comparison: YOLOv11s Detector vs MobileNetV2 CNN Classifier
          </h3>
          <p className="text-xs text-slate-500">
            YOLOv11s localizes multiple plants in full-field photos; MobileNetV2 CNN classifies 224×224 patches with calibrated priors.
          </p>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500 dark:border-slate-800">
                <th className="py-2.5 pr-4 font-semibold">Model</th>
                <th className="py-2.5 pr-4 font-semibold">Role</th>
                <th className="py-2.5 pr-4 font-semibold">Input Size</th>
                <th className="py-2.5 pr-4 font-semibold">Primary Accuracy / mAP</th>
                <th className="py-2.5 pr-4 font-semibold">Secondary Metrics</th>
                <th className="py-2.5 font-semibold">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
              <tr>
                <td className="py-3 pr-4 font-bold">YOLOv11s (Baseline)</td>
                <td className="py-3 pr-4">Multi-object Localization + Species</td>
                <td className="py-3 pr-4 font-mono">1024×1024</td>
                <td className="py-3 pr-4 font-mono font-bold text-emerald-600">
                  {(yolo.map50 * 100).toFixed(1)}% mAP@50
                </td>
                <td className="py-3 pr-4 font-mono">
                  P: {(yolo.precision * 100).toFixed(1)}% · R: {(yolo.recall * 100).toFixed(1)}%
                </td>
                <td className="py-3">
                  <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/15 px-2.5 py-0.5 text-[11px] font-semibold text-emerald-700 dark:text-emerald-300">
                    <CheckCircle2 className="h-3 w-3" /> best.pt
                  </span>
                </td>
              </tr>
              {cnn && (
                <>
                  <tr>
                    <td className="py-3 pr-4 font-bold">MobileNetV2 (6-Class)</td>
                    <td className="py-3 pr-4">Crop & 5-Weed Species Classifier</td>
                    <td className="py-3 pr-4 font-mono">224×224</td>
                    <td className="py-3 pr-4 font-mono font-bold text-emerald-600">
                      {(cnn.six_class.accuracy * 100).toFixed(1)}% Acc
                    </td>
                    <td className="py-3 pr-4 font-mono">
                      Macro F1: {(cnn.six_class.macro_f1 * 100).toFixed(1)}% (n={cnn.test_images})
                    </td>
                    <td className="py-3">
                      <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/15 px-2.5 py-0.5 text-[11px] font-semibold text-emerald-700 dark:text-emerald-300">
                        <CheckCircle2 className="h-3 w-3" /> weed_cnn.keras
                      </span>
                    </td>
                  </tr>
                  <tr>
                    <td className="py-3 pr-4 font-bold">MobileNetV2 (Plant vs Weed)</td>
                    <td className="py-3 pr-4">Binary Weed Screening</td>
                    <td className="py-3 pr-4 font-mono">224×224</td>
                    <td className="py-3 pr-4 font-mono font-bold text-emerald-600">
                      {(cnn.plant_vs_weed.accuracy * 100).toFixed(1)}% Acc
                    </td>
                    <td className="py-3 pr-4 font-mono">
                      Weed F1: {(cnn.plant_vs_weed.weed["f1-score"] * 100).toFixed(1)}% · Crop F1:{" "}
                      {(cnn.plant_vs_weed.crop["f1-score"] * 100).toFixed(1)}%
                    </td>
                    <td className="py-3">
                      <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/15 px-2.5 py-0.5 text-[11px] font-semibold text-emerald-700 dark:text-emerald-300">
                        Calibrated (A={cnn.calibration.A})
                      </span>
                    </td>
                  </tr>
                </>
              )}
            </tbody>
          </table>
        </div>

        {/* CNN Per-Class Breakdown */}
        {cnn && (
          <div className="mt-5 border-t border-slate-200 pt-4 dark:border-slate-800">
            <h4 className="mb-2.5 text-xs font-bold uppercase tracking-wider text-slate-500">
              CNN Per-Class Test Metrics (1,788 Crops)
            </h4>
            <div className="grid gap-2.5 sm:grid-cols-2 lg:grid-cols-6">
              {cnn.class_names.map((cls) => {
                const s = cnn.six_class.per_class[cls];
                if (!s) return null;
                return (
                  <div
                    key={cls}
                    className="rounded-xl border border-slate-200 bg-slate-50/60 p-3 text-xs dark:border-slate-800 dark:bg-slate-800/50"
                  >
                    <div className="font-bold">{formatClassLabel(cls)}</div>
                    <div className="mt-1 font-mono text-lg font-extrabold text-emerald-600">
                      {(s["f1-score"] * 100).toFixed(1)}% F1
                    </div>
                    <div className="mt-1 font-mono text-[11px] text-slate-500">
                      P {(s.precision * 100).toFixed(0)}% · R {(s.recall * 100).toFixed(0)}% · n=
                      {s.support}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        )}
      </div>

      {/* Dataset Split Breakdown + Evaluation Curves Viewer */}
      <div className="grid gap-6 lg:grid-cols-12">
        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900 lg:col-span-5">
          <h3 className="mb-1 flex items-center gap-2 text-sm font-bold">
            <Database className="h-4 w-4 text-emerald-600" />
            Dataset Distribution
          </h3>
          <p className="mb-3 text-xs text-slate-500">{metrics.dataset_stats.source}</p>
          <div className="space-y-2 text-xs">
            <div className="rounded-xl bg-slate-50 p-3 dark:bg-slate-800/70">
              <div>
                <strong>Raw Field Images:</strong> {metrics.dataset_stats.total_images}
              </div>
              <div>
                <strong>Split:</strong> {metrics.dataset_stats.split_ratio}
              </div>
              <div>
                <strong>CNN Crop Patch:</strong> {metrics.dataset_stats.cnn_crop_size}
              </div>
            </div>
            <table className="w-full text-left">
              <thead>
                <tr className="border-b border-slate-200 text-slate-500 dark:border-slate-800">
                  <th className="py-1.5">Class</th>
                  <th className="py-1.5 text-right">Train</th>
                  <th className="py-1.5 text-right">Val</th>
                  <th className="py-1.5 text-right">Test</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-mono dark:divide-slate-800">
                {["crop", "ragweed", "kochia", "waterhemp", "redroot_pigweed", "horseweed"].map(
                  (cls) => (
                    <tr key={cls}>
                      <td className="py-1.5 font-sans font-medium">{formatClassLabel(cls)}</td>
                      <td className="py-1.5 text-right">
                        {metrics.dataset_stats.splits.train[cls]}
                      </td>
                      <td className="py-1.5 text-right">
                        {metrics.dataset_stats.splits.val[cls]}
                      </td>
                      <td className="py-1.5 text-right">
                        {metrics.dataset_stats.splits.test[cls]}
                      </td>
                    </tr>
                  )
                )}
              </tbody>
            </table>
          </div>
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900 lg:col-span-7">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <h3 className="flex items-center gap-2 text-sm font-bold">
              <ImageIcon className="h-4 w-4 text-emerald-600" />
              Official CNN & YOLO Evaluation Plots
            </h3>
            <span className="inline-flex items-center gap-1 text-[11px] text-slate-400">
              <Layers className="h-3.5 w-3.5" /> {allPlots.length} artifacts
            </span>
          </div>

          <div className="mb-3 flex flex-wrap gap-1.5">
            {allPlots.map((p, idx) => (
              <button
                key={p.url}
                type="button"
                onClick={() => setSelectedPlotIdx(idx)}
                className={`rounded-lg px-2.5 py-1 text-[11px] font-semibold transition ${
                  idx === selectedPlotIdx
                    ? "bg-emerald-600 text-white"
                    : "bg-slate-100 text-slate-600 hover:bg-slate-200 dark:bg-slate-800 dark:text-slate-300"
                }`}
              >
                {p.title}
              </button>
            ))}
          </div>

          {activePlot && (
            <div className="overflow-hidden rounded-xl border border-slate-200 bg-white p-2 dark:border-slate-800">
              <img
                src={resolveAssetUrl(activePlot.url)}
                alt={activePlot.title}
                className="mx-auto max-h-96 w-full object-contain"
              />
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
