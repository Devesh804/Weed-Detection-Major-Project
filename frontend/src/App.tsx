import React, { useEffect, useState } from "react";
import {
  Activity,
  BarChart3,
  FolderKanban,
  Moon,
  ScanLine,
  Sprout,
  Sun,
} from "lucide-react";
import { fetchMetrics, fetchSamples, fetchStatus } from "./api";
import { BatchView } from "./components/BatchView";
import { EvaluationView } from "./components/EvaluationView";
import { WorkbenchView } from "./components/WorkbenchView";
import { MetricsOverviewResponse, ModelStatusResponse, SampleImageInfo } from "./types";

type TabId = "workbench" | "batch" | "evaluation";

export const App: React.FC = () => {
  const [tab, setTab] = useState<TabId>("workbench");
  const [dark, setDark] = useState(false);
  const [backendOnline, setBackendOnline] = useState(false);
  const [status, setStatus] = useState<ModelStatusResponse | null>(null);
  const [samples, setSamples] = useState<SampleImageInfo[]>([]);
  const [metrics, setMetrics] = useState<MetricsOverviewResponse | null>(null);

  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
  }, [dark]);

  useEffect(() => {
    const loadAll = async () => {
      try {
        const [st, smp, met] = await Promise.all([
          fetchStatus(),
          fetchSamples(),
          fetchMetrics(),
        ]);
        setStatus(st);
        setSamples(smp);
        setMetrics(met);
        setBackendOnline(true);
      } catch {
        setBackendOnline(false);
      }
    };
    loadAll();
  }, []);

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 transition-colors dark:bg-slate-950 dark:text-slate-100">
      {/* Header */}
      <header className="sticky top-0 z-30 border-b border-slate-200 bg-white/85 backdrop-blur-md dark:border-slate-800 dark:bg-slate-900/85">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-4 py-3 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-gradient-to-br from-emerald-500 to-teal-700 text-white shadow-sm">
              <Sprout className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-base font-extrabold tracking-tight">
                AgriVision <span className="text-emerald-600">WeedAI</span>
              </h1>
              <p className="text-[11px] text-slate-500 dark:text-slate-400">
                Deep Learning Weed Detection & Classification · YOLOv11s + CNN
              </p>
            </div>
          </div>

          <nav className="flex items-center gap-1 rounded-xl bg-slate-100 p-1 dark:bg-slate-800">
            {[
              { id: "workbench" as const, label: "Detect & Analyze", icon: ScanLine },
              { id: "batch" as const, label: "Batch Screening", icon: FolderKanban },
              { id: "evaluation" as const, label: "Model Analytics", icon: BarChart3 },
            ].map((item) => {
              const Icon = item.icon;
              const active = tab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setTab(item.id)}
                  className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                    active
                      ? "bg-white text-slate-900 shadow-sm dark:bg-slate-700 dark:text-white"
                      : "text-slate-600 hover:text-slate-900 dark:text-slate-300"
                  }`}
                >
                  <Icon className="h-3.5 w-3.5" />
                  {item.label}
                </button>
              );
            })}
          </nav>

          <div className="flex items-center gap-2.5">
            <div
              className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-[11px] font-semibold ${
                backendOnline
                  ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300"
                  : "border-red-500/30 bg-red-500/10 text-red-700 dark:text-red-300"
              }`}
            >
              <Activity className="h-3 w-3" />
              {backendOnline
                ? `API Online · YOLO ${status?.yolo_loaded ? "Ready" : "Missing"}${
                    status?.cnn_loaded ? " + CNN" : ""
                  }`
                : "API Offline"}
            </div>

            <button
              type="button"
              onClick={() => setDark((d) => !d)}
              aria-label="Toggle theme"
              className="rounded-xl border border-slate-200 p-2 text-slate-600 hover:bg-slate-100 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800"
            >
              {dark ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            </button>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="mx-auto max-w-7xl px-4 py-6 sm:px-6">
        {tab === "workbench" && (
          <WorkbenchView status={status} samples={samples} backendOnline={backendOnline} />
        )}
        {tab === "batch" && <BatchView backendOnline={backendOnline} />}
        {tab === "evaluation" && <EvaluationView metrics={metrics} />}
      </main>
    </div>
  );
};

export default App;
