// Hand-built SVG charts (owner decision, D-059). Rules: a null value is drawn as "not measured" text, never as a
// zero-height bar; every number on a chart is the value from the API (no animation of values); axes start at 0 for
// counts. Shapes and colour both carry meaning so colour is never the only cue.
import { useLayoutEffect, useMemo, useRef, useState, type ReactNode } from "react";
import type { Num } from "../lib/api";

const W0 = 760;

/** Width of the chart's box in CSS pixels, so 12 px text stays 12 px at any card width. */
export function useWidth(): [React.RefObject<HTMLDivElement | null>, number] {
  const ref = useRef<HTMLDivElement>(null);
  const [w, setW] = useState(W0);
  useLayoutEffect(() => {
    const el = ref.current; if (!el) return;
    const ro = new ResizeObserver(([e]) => setW(Math.max(320, Math.round(e.contentRect.width))));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  return [ref, w];
}

function niceTicks(max: number, n = 4): number[] {
  if (!(max > 0)) return [0];
  const raw = max / n, mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw) ?? raw;
  const out: number[] = [];
  for (let v = 0; ; v += step) { out.push(+v.toFixed(10)); if (v >= max * 0.9999) break; } // top tick ≥ the largest value
  return out;
}

const fmtTick = (v: number) => (Math.abs(v) >= 1000 ? `${+(v / 1000).toFixed(1)}k` : `${+v.toFixed(2)}`);

export function Legend({ items }: { items: { label: string; color: string; dashed?: boolean }[] }) {
  return (
    <div className="legend">
      {items.map((i) => (
        <span key={i.label}><i style={{ background: i.dashed ? "transparent" : i.color, border: i.dashed ? `2px dashed ${i.color}` : undefined }} />{i.label}</span>
      ))}
    </div>
  );
}

// ------------------------------------------------------------------------------------------ vertical grouped bars
export function Bars({ categories, series, height = 300, yLabel, unit = "", whiskers }: {
  categories: string[];
  series: { name: string; color: string; values: Num[] }[];
  height?: number; yLabel?: string; unit?: string;
  whiskers?: Num[][]; // optional per-series upper value (e.g. p99) drawn as a whisker
}) {
  const [box, W] = useWidth();
  const m = { l: 56, r: 12, t: 30, b: 44 };
  const iw = W - m.l - m.r, ih = height - m.t - m.b;
  const all = series.flatMap((s, i) => s.values.map((v, j) => Math.max(v ?? 0, whiskers?.[i]?.[j] ?? 0)));
  const ticks = niceTicks(Math.max(1, ...all) * 1.15);
  const max = ticks[ticks.length - 1];
  const y = (v: number) => m.t + ih - (v / max) * ih;
  const band = iw / Math.max(1, categories.length);
  const bw = Math.min(64, (band * 0.72) / Math.max(1, series.length));
  return (
    <div ref={box}><svg className="chart" viewBox={`0 0 ${W} ${height}`} role="img" aria-label={yLabel ?? "bar chart"}>
      <g className="grid">{ticks.map((t) => <line key={t} x1={m.l} x2={W - m.r} y1={y(t)} y2={y(t)} />)}</g>
      {ticks.map((t) => <text key={t} x={m.l - 8} y={y(t) + 4} textAnchor="end">{fmtTick(t)}</text>)}
      {yLabel && <text className="title" x={m.l} y={12}>{yLabel}</text>}
      {categories.map((c, ci) => {
        const x0 = m.l + ci * band + (band - bw * series.length) / 2;
        return (
          <g key={c}>
            {series.map((s, si) => {
              const v = s.values[ci], x = x0 + si * bw, wv = whiskers?.[si]?.[ci];
              if (v === null || v === undefined)
                return <text key={s.name} x={x + bw / 2} y={m.t + ih - 6} textAnchor="middle" style={{ fontStyle: "italic", fill: "var(--nm)", fontSize: 11 }}>n/m</text>;
              return (
                <g key={s.name}>
                  <rect x={x + 2} y={y(v)} width={bw - 4} height={Math.max(0, m.t + ih - y(v))} rx={6} fill={s.color} />
                  {wv !== null && wv !== undefined && wv > v && <>
                    <line x1={x + bw / 2} x2={x + bw / 2} y1={y(v)} y2={y(wv)} stroke="var(--muted)" strokeWidth={1.5} />
                    <line x1={x + bw / 2 - 7} x2={x + bw / 2 + 7} y1={y(wv)} y2={y(wv)} stroke="var(--muted)" strokeWidth={1.5} />
                  </>}
                  <text className="label" x={x + bw / 2} y={y(wv && wv > v ? wv : v) - 7} textAnchor="middle">{fmtTick(v)}{unit}</text>
                </g>
              );
            })}
            <text x={m.l + ci * band + band / 2} y={height - 18} textAnchor="middle" style={{ fill: "var(--text)" }}>{c}</text>
          </g>
        );
      })}
      <line x1={m.l} x2={W - m.r} y1={m.t + ih} y2={m.t + ih} stroke="var(--line-strong)" />
    </svg></div>
  );
}

// ------------------------------------------------------------------------------------------ horizontal bars
export function HBars({ items, log = false, unit = "", height }: {
  items: { label: string; value: Num; color?: string; note?: string }[]; log?: boolean; unit?: string; height?: number;
}) {
  const [box, W] = useWidth();
  const row = 38, m = { l: 260, r: 110, t: 8, b: 26 };
  const h = height ?? m.t + m.b + row * items.length;
  const iw = W - m.l - m.r;
  const vals = items.map((i) => i.value).filter((v): v is number => v !== null && v > 0);
  const vmax = Math.max(1, ...vals), vmin = log ? Math.min(...vals, vmax) : 0;
  const lo = log ? Math.floor(Math.log10(Math.max(vmin, 1e-3))) : 0, hi = log ? Math.ceil(Math.log10(vmax)) : vmax;
  const x = (v: number) => log ? m.l + ((Math.log10(Math.max(v, 10 ** lo)) - lo) / Math.max(1, hi - lo)) * iw : m.l + (v / hi) * iw;
  const ticks = log ? Array.from({ length: hi - lo + 1 }, (_, i) => 10 ** (lo + i)) : niceTicks(vmax);
  return (
    <div ref={box}><svg className="chart" viewBox={`0 0 ${W} ${h}`} role="img" aria-label="horizontal bar chart">
      <g className="grid">{ticks.map((t) => <line key={t} x1={x(t)} x2={x(t)} y1={m.t} y2={h - m.b} />)}</g>
      {ticks.map((t) => <text key={t} x={x(t)} y={h - 6} textAnchor="middle">{fmtTick(t)}</text>)}
      {items.map((it, i) => {
        const yy = m.t + i * row;
        return (
          <g key={it.label + i}>
            <text x={m.l - 12} y={yy + row / 2 + 4} textAnchor="end" style={{ fill: "var(--text)", fontSize: 13 }}>{it.label}</text>
            {it.value === null ? <text x={m.l + 6} y={yy + row / 2 + 4} style={{ fontStyle: "italic", fill: "var(--nm)" }}>not measured</text> : <>
              <rect x={m.l} y={yy + 7} width={Math.max(3, x(it.value) - m.l)} height={row - 14} rx={6} fill={it.color ?? "var(--series-1)"} />
              <text className="label" x={x(it.value) + 8} y={yy + row / 2 + 4}>{fmtTick(it.value)}{unit}{it.note ? ` ${it.note}` : ""}</text>
            </>}
          </g>
        );
      })}
    </svg></div>
  );
}

// ------------------------------------------------------------------------------------------ swimlane
const SHAPE: Record<string, string> = {
  object_appearance: "M0,-7 L7,6 L-7,6 Z", object_disappearance: "M0,7 L7,-6 L-7,-6 Z",
  zone_entry: "M-6,-6 H6 V6 H-6 Z", zone_exit: "M-6,-6 H6 V6 H-6 Z", stationary_object: "",
};

export function Swimlane<E extends { event_id: string; camera: string; type: string; t_start: number; t_end: number }>({
  events, lanes, color, onPick, span = 60,
}: { events: E[]; lanes: string[]; color: (e: E) => string; onPick?: (e: E) => void; span?: number }) {
  const [box, W] = useWidth();
  const m = { l: 96, r: 16, t: 10, b: 34 }, lane = 58;
  const h = m.t + m.b + lane * lanes.length, iw = W - m.l - m.r;
  const x = (t: number) => m.l + (Math.max(0, Math.min(span, t)) / span) * iw;
  const [hover, setHover] = useState<E | null>(null);
  const ticks = niceTicks(span, 6);
  return (
    <div ref={box} style={{ position: "relative" }}>
      <svg className="chart" viewBox={`0 0 ${W} ${h}`} role="img" aria-label="events per camera over scene time">
        <g className="grid">{ticks.map((t) => <line key={t} x1={x(t)} x2={x(t)} y1={m.t} y2={h - m.b} />)}</g>
        {ticks.map((t) => <text key={t} x={x(t)} y={h - 14} textAnchor="middle">{t}s</text>)}
        {lanes.map((ln, i) => (
          <g key={ln}>
            <rect x={m.l} y={m.t + i * lane + 6} width={iw} height={lane - 12} rx={10} fill="var(--surface-2)" />
            <text x={m.l - 12} y={m.t + i * lane + lane / 2 + 4} textAnchor="end" style={{ fill: "var(--text)", fontFamily: "var(--mono)" }}>{ln.replace("Camera_", "cam ")}</text>
          </g>
        ))}
        {events.map((e) => {
          const i = lanes.indexOf(e.camera); if (i < 0) return null;
          const cy = m.t + i * lane + lane / 2, c = color(e), d = SHAPE[e.type];
          return (
            <g key={e.event_id} style={{ cursor: onPick ? "pointer" : undefined }} onClick={() => onPick?.(e)}
               onMouseEnter={() => setHover(e)} onMouseLeave={() => setHover(null)} tabIndex={onPick ? 0 : -1}
               onKeyDown={(k) => k.key === "Enter" && onPick?.(e)} aria-label={`${e.type} on ${e.camera} at ${e.t_start.toFixed(1)} s`}>
              <rect x={x(e.t_start)} y={cy - 2} width={Math.max(2, x(e.t_end) - x(e.t_start))} height={4} rx={2} fill={c} opacity={0.35} />
              {d ? <path d={d} transform={`translate(${x(e.t_start)},${cy})`} fill={e.type === "zone_exit" ? "none" : c} stroke={c} strokeWidth={2} />
                 : <circle cx={x(e.t_start)} cy={cy} r={6} fill={c} />}
            </g>
          );
        })}
      </svg>
      {hover && <div className="chip mono" style={{ position: "absolute", right: 0, top: -6 }}>
        {hover.type.replace("object_", "")} · {hover.camera.replace("Camera_", "cam ")} · {hover.t_start.toFixed(1)} s</div>}
    </div>
  );
}

// ------------------------------------------------------------------------------------------ box plot with dots
function quantile(s: number[], q: number) {
  const p = (s.length - 1) * q, lo = Math.floor(p), hi = Math.ceil(p);
  return s[lo] + (s[hi] - s[lo]) * (p - lo);
}

export function BoxPlot({ groups, height = 320, yLabel, unit = "" }: {
  groups: { label: string; color: string; values: number[] }[]; height?: number; yLabel?: string; unit?: string;
}) {
  const [box, W] = useWidth();
  const m = { l: 56, r: 12, t: 30, b: 70 };
  const iw = W - m.l - m.r, ih = height - m.t - m.b;
  const ticks = niceTicks(Math.max(1, ...groups.flatMap((g) => g.values)) * 1.15);
  const max = ticks[ticks.length - 1];
  const y = (v: number) => m.t + ih - (v / max) * ih;
  const band = iw / Math.max(1, groups.length);
  return (
    <div ref={box}><svg className="chart" viewBox={`0 0 ${W} ${height}`} role="img" aria-label={yLabel ?? "distribution"}>
      <g className="grid">{ticks.map((t) => <line key={t} x1={m.l} x2={W - m.r} y1={y(t)} y2={y(t)} />)}</g>
      {ticks.map((t) => <text key={t} x={m.l - 8} y={y(t) + 4} textAnchor="end">{fmtTick(t)}</text>)}
      {yLabel && <text className="title" x={m.l} y={12}>{yLabel}</text>}
      {groups.map((g, i) => {
        const s = [...g.values].sort((a, b) => a - b), cx = m.l + band * i + band / 2, bw = Math.min(70, band * 0.42);
        if (!s.length) return <text key={g.label} x={cx} y={m.t + ih - 8} textAnchor="middle" style={{ fontStyle: "italic", fill: "var(--nm)" }}>not measured</text>;
        const q1 = quantile(s, 0.25), q2 = quantile(s, 0.5), q3 = quantile(s, 0.75);
        return (
          <g key={g.label}>
            <line x1={cx} x2={cx} y1={y(s[0])} y2={y(s[s.length - 1])} stroke={g.color} strokeWidth={1.5} />
            <rect x={cx - bw / 2} y={y(q3)} width={bw} height={Math.max(2, y(q1) - y(q3))} rx={8} fill={g.color} fillOpacity={0.18} stroke={g.color} strokeWidth={2} />
            <line x1={cx - bw / 2} x2={cx + bw / 2} y1={y(q2)} y2={y(q2)} stroke={g.color} strokeWidth={3} />
            {s.map((v, k) => <circle key={k} cx={cx + bw * 0.75 + ((k * 37) % 23) - 11} cy={y(v)} r={3.5} fill={g.color} opacity={0.85} />)}
            <text className="label" x={cx} y={y(s[s.length - 1]) - 8} textAnchor="middle">p50 {fmtTick(q2)}{unit}</text>
            {(() => { const [a, ...rest] = g.label.split(" · "); const first = rest.length > 1 ? `${a} · ${rest[0]}` : a, second = rest.length > 1 ? rest.slice(1).join(" · ") : rest.join(" · ");
              return <>
                <text x={cx} y={height - 46} textAnchor="middle" style={{ fill: "var(--text)" }}>{first}</text>
                {second && <text x={cx} y={height - 28} textAnchor="middle" style={{ fontFamily: "JetBrains Mono", fontSize: 11 }}>{second}</text>}
              </>; })()}
            <text x={cx} y={height - 10} textAnchor="middle">n = {s.length}</text>
          </g>
        );
      })}
    </svg></div>
  );
}

// ------------------------------------------------------------------------------------------ step lines (log y)
export function StepLines({ series, height = 280, xLabel, yLabel, linear = false }: {
  series: { name: string; color: string; points: [number, number][] }[]; height?: number; xLabel: string; yLabel: string;
  linear?: boolean; // counts that start at 0 read better on a linear axis; the default stays log
}) {
  const [box, W] = useWidth();
  const m = { l: 56, r: 16, t: 22, b: 40 };
  const iw = W - m.l - m.r, ih = height - m.t - m.b;
  const xs = series.flatMap((s) => s.points.map((p) => p[0])), ys = series.flatMap((s) => s.points.map((p) => p[1])).filter((v) => v > 0);
  const xmax = Math.max(1, ...xs), hi = Math.ceil(Math.log10(Math.max(10, ...ys)));
  const x = (v: number) => m.l + (v / xmax) * iw;
  const lt = niceTicks(Math.max(1, ...ys) * 1.15), lmax = lt[lt.length - 1];
  const y = (v: number) => linear ? m.t + ih - (v / lmax) * ih : m.t + ih - (Math.log10(Math.max(1, v)) / hi) * ih;
  const yt = linear ? lt : Array.from({ length: hi + 1 }, (_, i) => 10 ** i);
  const xt = niceTicks(xmax, 6);
  return (
    <div ref={box}><svg className="chart" viewBox={`0 0 ${W} ${height}`} role="img" aria-label={yLabel}>
      <g className="grid">{yt.map((v) => <line key={v} x1={m.l} x2={W - m.r} y1={y(v)} y2={y(v)} />)}</g>
      {yt.map((v) => <text key={v} x={m.l - 8} y={y(v) + 4} textAnchor="end">{fmtTick(v)}</text>)}
      {xt.map((t) => <text key={t} x={x(t)} y={height - 18} textAnchor="middle">{t}</text>)}
      <text className="title" x={m.l} y={12}>{yLabel}</text>
      <text className="title" x={W - m.r} y={height - 2} textAnchor="end">{xLabel}</text>
      {series.map((s) => {
        if (!s.points.length) return null;
        let d = `M${x(s.points[0][0])},${y(s.points[0][1])}`;
        for (const [a, b] of s.points.slice(1)) d += ` H${x(a)} V${y(b)}`;
        return <path key={s.name} d={d} fill="none" stroke={s.color} strokeWidth={2.5} />;
      })}
      {(() => { // end labels, pushed apart so equal-ish values do not overprint
        const ends = series.filter((s) => s.points.length).map((s) => ({ s, v: s.points[s.points.length - 1][1], yy: y(s.points[s.points.length - 1][1]) - 6 }))
          .sort((a, b) => a.yy - b.yy);
        for (let k = 1; k < ends.length; k++) ends[k].yy = Math.max(ends[k].yy, ends[k - 1].yy + 15);
        return ends.map((e) => <text key={e.s.name} className="label" x={W - m.r} y={e.yy} textAnchor="end" style={{ fill: e.s.color }}>{e.v}</text>);
      })()}
    </svg></div>
  );
}

// ------------------------------------------------------------------------------------------ site map
export interface MapLayers { points: boolean; tracks: boolean; links: boolean }
const ALL_LAYERS: MapLayers = { points: true, tracks: true, links: true };

export function SiteMap({ data, now, layers = ALL_LAYERS, children }: {
  data: { cameras: { camera_id: string; x: number; y: number; heading_deg: number }[]; region: [number, number][];
          points: { label: string; x: number; y: number; t_s: number }[]; links: { incident_id: string; path: [number, number][] }[];
          global_tracks?: { gid: string; label: string; path: [number, number, number][] }[] | null };
  now?: number; // scene seconds: draw points up to now, the last 3 s bright
  layers?: MapLayers; // which layers to draw; the extent stays the same so the map does not jump
  children?: ReactNode;
}) {
  const [box, W] = useWidth();
  const bb = useMemo(() => {
    const xs = [...data.region.map((p) => p[0]), ...data.cameras.map((c) => c.x), ...data.points.map((p) => p.x)];
    const ys = [...data.region.map((p) => p[1]), ...data.cameras.map((c) => c.y), ...data.points.map((p) => p.y)];
    const pad = 3;
    return { x0: Math.min(...xs) - pad, x1: Math.max(...xs) + pad, y0: Math.min(...ys) - pad, y1: Math.max(...ys) + pad };
  }, [data]);
  const H = 520, sx = W / (bb.x1 - bb.x0), sy = H / (bb.y1 - bb.y0), s = Math.min(sx, sy);
  const ox = (W - (bb.x1 - bb.x0) * s) / 2, oy = (H - (bb.y1 - bb.y0) * s) / 2;
  const X = (v: number) => ox + (v - bb.x0) * s, Y = (v: number) => H - (oy + (v - bb.y0) * s); // y up
  return (
    <div ref={box}><svg className="chart" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="site map: cameras, ground tracks, tentative incident links">
      <polygon points={data.region.map((p) => `${X(p[0])},${Y(p[1])}`).join(" ")} fill="var(--accent)" fillOpacity={0.05} stroke="var(--line-strong)" strokeDasharray="4 6" />
      {layers.points && data.points.filter((p) => now === undefined || p.t_s <= now).map((p, i) => {
        const fresh = now !== undefined && now - p.t_s <= 3;
        return <circle key={i} cx={X(p.x)} cy={Y(p.y)} r={fresh ? 5 : 2.6} fill={p.label === "person" ? "var(--series-1)" : "var(--series-4)"} opacity={fresh ? 0.95 : 0.3} />;
      })}
      {/* floor-plane tracks (D-066): one line per global id up to now, labelled at its newest point; identity tentative */}
      {layers.tracks && (data.global_tracks ?? []).map((g) => {
        const pts = g.path.filter((p) => now === undefined || p[0] <= now);
        if (pts.length < 2) return null;
        const last = pts[pts.length - 1], active = now !== undefined && now - last[0] <= 1;
        return (
          <g key={g.gid} opacity={now === undefined || active ? 1 : 0.45}>
            <polyline points={pts.map((p) => `${X(p[1])},${Y(p[2])}`).join(" ")} fill="none" stroke="var(--series-1)" strokeWidth={1.75} strokeLinejoin="round" />
            <circle cx={X(last[1])} cy={Y(last[2])} r={4} fill="var(--series-1)" stroke="var(--surface)" strokeWidth={1.5} />
            <text x={X(last[1]) + 7} y={Y(last[2]) - 7} style={{ fill: "var(--text)", fontFamily: "var(--mono)", fontWeight: 600, fontSize: 12 }}>{g.gid}</text>
          </g>
        );
      })}
      {layers.links && data.links.map((l) => (
        <polyline key={l.incident_id} points={l.path.map((p) => `${X(p[0])},${Y(p[1])}`).join(" ")} fill="none" stroke="var(--tentative)" strokeWidth={2.5} strokeDasharray="7 6" />
      ))}
      {data.cameras.map((c) => {
        const h = (c.heading_deg * Math.PI) / 180, L = 2.4;
        return (
          <g key={c.camera_id}>
            <line x1={X(c.x)} y1={Y(c.y)} x2={X(c.x + L * Math.cos(h))} y2={Y(c.y + L * Math.sin(h))} stroke="var(--text)" strokeWidth={2} />
            <rect x={X(c.x) - 7} y={Y(c.y) - 7} width={14} height={14} fill="var(--text)" />
            <text x={X(c.x)} y={Y(c.y) - 14} textAnchor="middle" style={{ fill: "var(--text)", fontFamily: "var(--sans)", fontWeight: 600, fontSize: 12 }}>{c.camera_id.replace("Camera_", "Cam ")}</text>
          </g>
        );
      })}
      {children}
    </svg></div>
  );
}
