import React from "react";
import { CLASS_META, formatClassLabel } from "../constants";
import { DetectionItem } from "../types";

interface DetectionOverlayProps {
  imageUrl: string;
  width: number;
  height: number;
  detections: DetectionItem[];
  selectedId: number | null;
  hoveredId: number | null;
  showLabels: boolean;
  showBoxes: boolean;
  onSelect: (det: DetectionItem) => void;
  onHover: (id: number | null) => void;
}

export const DetectionOverlay: React.FC<DetectionOverlayProps> = ({
  imageUrl,
  width,
  height,
  detections,
  selectedId,
  hoveredId,
  showLabels,
  showBoxes,
  onSelect,
  onHover,
}) => {
  const strokeBase = Math.max(2, Math.round(Math.min(width, height) / 340));
  const fontSize = Math.max(12, Math.round(Math.min(width, height) / 56));

  return (
    <div className="relative w-full overflow-hidden rounded-xl border border-slate-200 bg-slate-950/90 dark:border-slate-800">
      <img
        src={imageUrl}
        alt="Field inspection preview"
        className="block h-auto max-h-[620px] w-full object-contain select-none"
      />
      {showBoxes && width > 0 && height > 0 && (
        <svg
          viewBox={`0 0 ${width} ${height}`}
          preserveAspectRatio="xMidYMid meet"
          className="pointer-events-none absolute inset-0 h-full w-full"
        >
          {detections.map((det) => {
            const color = CLASS_META[det.label]?.color ?? "#3b82f6";
            const isActive = det.id === selectedId || det.id === hoveredId;
            const bw = Math.max(1, det.box.x2 - det.box.x1);
            const bh = Math.max(1, det.box.y2 - det.box.y1);
            const labelText = `#${det.id} ${formatClassLabel(det.label)} ${(det.confidence * 100).toFixed(0)}%${
              det.cnn_verification ? ` · CNN: ${formatClassLabel(det.cnn_verification.label)}` : ""
            }`;
            const pillWidth = Math.min(width - det.box.x1, labelText.length * fontSize * 0.56 + 14);
            const pillHeight = fontSize + 10;
            const labelY = det.box.y1 > pillHeight + 2 ? det.box.y1 - pillHeight : det.box.y1;

            return (
              <g
                key={det.id}
                className="pointer-events-auto cursor-pointer"
                onClick={(e) => {
                  e.stopPropagation();
                  onSelect(det);
                }}
                onMouseEnter={() => onHover(det.id)}
                onMouseLeave={() => onHover(null)}
              >
                <rect
                  x={det.box.x1}
                  y={det.box.y1}
                  width={bw}
                  height={bh}
                  fill={isActive ? color : "transparent"}
                  fillOpacity={isActive ? 0.16 : 0}
                  stroke={color}
                  strokeWidth={isActive ? strokeBase * 1.8 : strokeBase}
                  rx={4}
                />
                {showLabels && (
                  <g>
                    <rect
                      x={det.box.x1}
                      y={labelY}
                      width={pillWidth}
                      height={pillHeight}
                      fill={color}
                      rx={4}
                    />
                    <text
                      x={det.box.x1 + 7}
                      y={labelY + fontSize - 1}
                      fill="#ffffff"
                      fontSize={fontSize}
                      fontWeight={700}
                      fontFamily="Plus Jakarta Sans, sans-serif"
                    >
                      {labelText}
                    </text>
                  </g>
                )}
              </g>
            );
          })}
        </svg>
      )}
    </div>
  );
};
