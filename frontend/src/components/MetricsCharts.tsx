import React from "react";
import { CLASS_META, formatClassLabel } from "../constants";

interface EpochPoint {
  epoch: number;
  map50: number;
  map50_95: number;
  precision: number;
  recall: number;
  trainBoxLoss: number;
  valBoxLoss: number;
}

export const TrainingCurveChart: React.FC<{
  rows: Array<Record<string, number | string | null>>;
  mode: "metrics" | "loss";
}> = ({ rows, mode }) => {
  const data: EpochPoint[] = rows
    .map((r) => ({
      epoch: Number(r["epoch"] ?? 0),
      map50: Number(r["metrics/mAP50(B)"] ?? 0),
      map50_95: Number(r["metrics/mAP50-95(B)"] ?? 0),
      precision: Number(r["metrics/precision(B)"] ?? 0),
      recall: Number(r["metrics/recall(B)"] ?? 0),
      trainBoxLoss: Number(r["train/box_loss"] ?? 0),
      valBoxLoss: Number(r["val/box_loss"] ?? 0),
    }))
    .filter((d) => d.epoch > 0);

  if (data.length === 0) {
    return (
      <div className="flex h-60 items-center justify-center rounded-xl border border-dashed border-slate-300 text-sm text-slate-500 dark:border-slate-700">
        No epoch telemetry available.
      </div>
    );
  }

  const w = 640;
  const h = 250;
  const pad = { top: 18, right: 20, bottom: 32, left: 44 };
  const innerW = w - pad.left - pad.right;
  const innerH = h - pad.top - pad.bottom;

  const minEpoch = data[0].epoch;
  const maxEpoch = Math.max(minEpoch + 1, data[data.length - 1].epoch);

  const series =
    mode === "metrics"
      ? [
          { key: "map50" as const, label: "mAP@50", color: "#10b981" },
          { key: "precision" as const, label: "Precision", color: "#3b82f6" },
          { key: "recall" as const, label: "Recall", color: "#f59e0b" },
          { key: "map50_95" as const, label: "mAP@50-95", color: "#8b5cf6" },
        ]
      : [
          { key: "trainBoxLoss" as const, label: "Train Box Loss", color: "#10b981" },
          { key: "valBoxLoss" as const, label: "Val Box Loss", color: "#ef4444" },
        ];

  const allVals = series.flatMap((s) => data.map((d) => d[s.key]));
  const yMin = mode === "metrics" ? 0 : Math.floor(Math.min(...allVals) * 10) / 10;
  const yMax = mode === "metrics" ? 1.0 : Math.ceil(Math.max(...allVals) * 10) / 10;
  const ySpan = Math.max(0.1, yMax - yMin);

  const xOf = (ep: number) => pad.left + ((ep - minEpoch) / (maxEpoch - minEpoch)) * innerW;
  const yOf = (val: number) => pad.top + (1 - (val - yMin) / ySpan) * innerH;

  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((t) => yMin + t * ySpan);

  return (
    <div>
      <div className="mb-3 flex flex-wrap items-center gap-4 text-xs">
        {series.map((s) => (
          <div key={s.key} className="flex items-center gap-1.5 font-medium text-slate-600 dark:text-slate-300">
            <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: s.color }} />
            {s.label}
          </div>
        ))}
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} className="w-full overflow-visible">
        {yTicks.map((tick, idx) => {
          const y = yOf(tick);
          return (
            <g key={idx}>
              <line
                x1={pad.left}
                x2={w - pad.right}
                y1={y}
                y2={y}
                stroke="currentColor"
                className="text-slate-200 dark:text-slate-800"
                strokeDasharray="3 3"
              />
              <text
                x={pad.left - 8}
                y={y + 4}
                textAnchor="end"
                fontSize={10}
                className="fill-slate-500 font-mono"
              >
                {tick.toFixed(2)}
              </text>
            </g>
          );
        })}

        {[1, 15, 30, 45, maxEpoch]
          .filter((v, i, arr) => v <= maxEpoch && arr.indexOf(v) === i)
          .map((ep) => (
            <text
              key={ep}
              x={xOf(ep)}
              y={h - 8}
              textAnchor="middle"
              fontSize={10}
              className="fill-slate-500 font-mono"
            >
              Ep {ep}
            </text>
          ))}

        {series.map((s) => {
          const path = data
            .map((d, idx) => `${idx === 0 ? "M" : "L"}${xOf(d.epoch).toFixed(1)},${yOf(d[s.key]).toFixed(1)}`)
            .join(" ");
          return (
            <path
              key={s.key}
              d={path}
              fill="none"
              stroke={s.color}
              strokeWidth={2.2}
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          );
        })}
      </svg>
    </div>
  );
};

export const PerClassApBarChart: React.FC<{ scores: Record<string, number> }> = ({ scores }) => {
  const entries = Object.entries(scores).sort((a, b) => b[1] - a[1]);
  return (
    <div className="space-y-3">
      {entries.map(([cls, ap]) => {
        const color = CLASS_META[cls]?.color ?? "#10b981";
        return (
          <div key={cls} className="space-y-1">
            <div className="flex items-center justify-between text-xs font-medium">
              <span className="flex items-center gap-2 text-slate-700 dark:text-slate-200">
                <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: color }} />
                {formatClassLabel(cls)}
              </span>
              <span className="font-mono font-semibold text-slate-900 dark:text-white">
                {(ap * 100).toFixed(1)}%
              </span>
            </div>
            <div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-100 dark:bg-slate-800">
              <div
                className="h-full rounded-full transition-all duration-500"
                style={{ width: `${Math.min(100, ap * 100)}%`, backgroundColor: color }}
              />
            </div>
          </div>
        );
      })}
    </div>
  );
};
