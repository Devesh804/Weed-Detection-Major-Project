import { SeverityLevel } from "./types";

export const CLASS_META: Record<
  string,
  { label: string; color: string; badgeBg: string; isWeed: boolean; description: string }
> = {
  crop: {
    label: "Crop",
    color: "#10b981",
    badgeBg: "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border-emerald-500/30",
    isWeed: false,
    description: "Cultivated field crop (Blackbean, Canola, Corn, Pea, Flax, Lentil, Soybean, Sugar beet).",
  },
  kochia: {
    label: "Kochia",
    color: "#f59e0b",
    badgeBg: "bg-amber-500/15 text-amber-700 dark:text-amber-300 border-amber-500/30",
    isWeed: true,
    description: "Fast-spreading broadleaf tumbleweed; high herbicide-resistance risk.",
  },
  horseweed: {
    label: "Horseweed",
    color: "#ef4444",
    badgeBg: "bg-red-500/15 text-red-700 dark:text-red-300 border-red-500/30",
    isWeed: true,
    description: "Marestail (Erigeron canadensis); aggressive rosette & tall stem competitor.",
  },
  waterhemp: {
    label: "Waterhemp",
    color: "#a855f7",
    badgeBg: "bg-purple-500/15 text-purple-700 dark:text-purple-300 border-purple-500/30",
    isWeed: true,
    description: "Amaranthus tuberculatus; prolific seed producer impacting row crops.",
  },
  ragweed: {
    label: "Ragweed",
    color: "#f97316",
    badgeBg: "bg-orange-500/15 text-orange-700 dark:text-orange-300 border-orange-500/30",
    isWeed: true,
    description: "Broadleaf invasive weed competing heavily for soil moisture and nitrogen.",
  },
  redroot_pigweed: {
    label: "Redroot Pigweed",
    color: "#ec4899",
    badgeBg: "bg-pink-500/15 text-pink-700 dark:text-pink-300 border-pink-500/30",
    isWeed: true,
    description: "Amaranthus retroflexus; dense canopy weed reducing crop light interception.",
  },
};

export const SEVERITY_STYLES: Record<SeverityLevel, string> = {
  Clean: "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border-emerald-500/30",
  Low: "bg-sky-500/15 text-sky-700 dark:text-sky-300 border-sky-500/30",
  Moderate: "bg-amber-500/15 text-amber-700 dark:text-amber-300 border-amber-500/30",
  High: "bg-orange-500/15 text-orange-700 dark:text-orange-300 border-orange-500/30",
  Critical: "bg-red-500/15 text-red-700 dark:text-red-300 border-red-500/30",
};

export function formatClassLabel(key: string): string {
  return CLASS_META[key]?.label ?? key.replace(/_/g, " ");
}
