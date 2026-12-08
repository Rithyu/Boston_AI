// One stored player frame with boxes, polygons or points drawn over it in working-resolution pixels (the run's
// src_size). Used by chapters 3 (perception) and 4 (trigger zone).
import type { ReactNode } from "react";
import { frameUrl } from "../lib/format";

export interface DrawBox { x1: number; y1: number; x2: number; y2: number; label: string; color: string; dashed?: boolean }

export function FrameBoxes({ camera, frame, have, size, boxes = [], tag, children }: {
  camera: string; frame: number; have: number | undefined; size: [number, number]; boxes?: DrawBox[]; tag?: string;
  children?: ReactNode;
}) {
  const [W, H] = size;
  const ok = have !== undefined && frame < have;
  return (
    <div className="framebox">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${camera} frame ${frame}${boxes.length ? ` with ${boxes.length} boxes` : ""}`}>
        {ok ? <image href={frameUrl(camera, frame)} width={W} height={H} preserveAspectRatio="none" />
            : <><rect width={W} height={H} fill="var(--frame-bg)" />
                <text x={W / 2} y={H / 2} textAnchor="middle" className="fb-missing">Frame not extracted (main.py precompute)</text></>}
        {boxes.map((b, i) => (
          <g key={i}>
            <rect x={b.x1} y={b.y1} width={b.x2 - b.x1} height={b.y2 - b.y1} fill="none" stroke={b.color} strokeWidth={4}
                  strokeDasharray={b.dashed ? "12 8" : undefined} />
            <rect x={b.x1} y={Math.max(0, b.y1 - 34)} width={Math.max(60, b.label.length * 15 + 14)} height={32} fill={b.color} />
            <text x={b.x1 + 7} y={Math.max(0, b.y1 - 34) + 23} className="fb-label">{b.label}</text>
          </g>
        ))}
        {children}
      </svg>
      {tag && <span className="tag">{tag}</span>}
    </div>
  );
}

// Drawn over video frames: the on-video palette (app.css), which is the same in both themes.
const PALETTE = ["var(--video-person)", "var(--video-stack)", "var(--video-pallet)", "var(--video-robot)", "var(--video-forklift)", "var(--video-other)"];
/** A stable colour per track number, so one id keeps its colour along a filmstrip. */
export const trackColor = (trackId: string) => PALETTE[(parseInt(trackId.split(":").pop() ?? "0", 10) || 0) % PALETTE.length];
