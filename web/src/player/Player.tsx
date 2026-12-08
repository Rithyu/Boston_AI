// Synchronised 2×2 canvas player (port of the Step 4 player): JPEG frames at the working rate (5 fps, frame-exact),
// stored track boxes drawn on top. Seek, speed, class toggles, click a box to follow its track; space plays,
// arrows step. Frames come from `main.py precompute`; a camera without frames shows boxes on black and says so.
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { Overlays } from "../lib/api";
import { frameUrl } from "../lib/format";
import { classToken, useThemeColors } from "../lib/theme";

const TOKENS = ["video-person", "video-stack", "video-pallet", "video-forklift", "video-robot", "video-other", "video-follow", "video-scrim"] as const;
const DRAW_W = 960, DRAW_H = 540;

/** A request to jump: `id` changes on every request so the same frame can be sought twice. */
export interface Seek { frame: number; follow: string[]; id: number; play?: boolean }

export default function Player({ cams, frames, overlays, fps, srcSize, seek, onFrame }: {
  cams: string[]; frames: Record<string, number>; overlays: Overlays; fps: number; srcSize: [number, number];
  seek?: Seek; onFrame?: (f: number) => void;
}) {
  const n = Math.max(1, ...Object.values(frames), ...cams.map((c) => Math.max(0, ...Object.keys(overlays[c] ?? {}).map(Number)) + 1));
  const clamp = (f: number) => Math.min(Math.max(0, Math.round(f)), n - 1);
  const [frame, setFrame] = useState(clamp(seek?.frame ?? 0));
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [highlight, setHighlight] = useState<Set<string>>(new Set(seek?.follow ?? []));
  const labels = useMemo(() => [...new Set(cams.flatMap((c) => Object.values(overlays[c] ?? {}).flat().map((b) => b[1])))].sort(), [cams, overlays]);
  const [hidden, setHidden] = useState<Set<string>>(new Set());
  const canvases = useRef<(HTMLCanvasElement | null)[]>([]);
  const images = useRef<Map<string, HTMLImageElement>>(new Map());
  const [, force] = useState(0);
  const col = useThemeColors(TOKENS);
  const colour = (label: string) => col[classToken(label) as (typeof TOKENS)[number]];

  useEffect(() => {
    if (!seek) return;
    setFrame(clamp(seek.frame)); setHighlight(new Set(seek.follow)); setPlaying(!!seek.play);
  }, [seek?.id]);  // eslint-disable-line react-hooks/exhaustive-deps
  const reported = useRef(-1);

  const img = useCallback((cam: string, i: number) => {
    if (!frames[cam] || i >= frames[cam]) return null;
    const key = `${cam}/${i}`;
    let im = images.current.get(key);
    if (!im) {
      im = new Image();
      im.onload = () => force((x) => x + 1);
      im.src = frameUrl(cam, i);
      images.current.set(key, im);
    }
    return im;
  }, [frames]);

  // draw
  useEffect(() => {
    const [SW, SH] = srcSize, sx = DRAW_W / SW, sy = DRAW_H / SH;
    cams.forEach((cam, k) => {
      const cv = canvases.current[k]; if (!cv) return;
      const c = cv.getContext("2d"); if (!c) return;
      c.fillStyle = col["video-scrim"]; c.fillRect(0, 0, DRAW_W, DRAW_H);
      const im = img(cam, frame);
      if (im && im.complete && im.naturalWidth) c.drawImage(im, 0, 0, DRAW_W, DRAW_H);
      for (const b of overlays[cam]?.[String(frame)] ?? []) {
        if (hidden.has(b[1])) continue;
        const id = `${cam}:${b[0]}`, hl = highlight.has(id), dim = highlight.size > 0 && !hl;
        c.globalAlpha = dim ? 0.3 : 1;
        c.lineWidth = hl ? 4 : 2;
        c.strokeStyle = hl ? col["video-follow"] : colour(b[1]);
        c.setLineDash(b[6] === "lost" ? [6, 5] : []);
        c.strokeRect(b[2] * sx, b[3] * sy, (b[4] - b[2]) * sx, (b[5] - b[3]) * sy);
        c.setLineDash([]);
        const txt = b[7] ? `${b[7]} · ${b[1]} ${b[0]}` : `${b[1]} ${b[0]}`; // global id first (D-066, tentative)
        c.font = "600 15px 'JetBrains Mono', monospace";
        const w = c.measureText(txt).width + 10;
        c.fillStyle = col["video-scrim"]; c.fillRect(b[2] * sx, Math.max(0, b[3] * sy - 22), w, 21);
        c.fillStyle = c.strokeStyle as string; c.fillText(txt, b[2] * sx + 5, Math.max(15, b[3] * sy - 6));
        c.globalAlpha = 1;
      }
    });
    for (let k = 1; k < 12; k++) cams.forEach((cam) => img(cam, Math.min(n - 1, frame + k)));
    if (reported.current !== frame) { reported.current = frame; onFrame?.(frame); }
  });

  // play loop
  useEffect(() => {
    if (!playing) return;
    let raf = 0, last = performance.now(), acc = 0;
    const tick = (now: number) => {
      acc += ((now - last) / 1000) * speed; last = now;
      const step = Math.floor(acc * fps);
      if (step > 0) {
        acc -= step / fps;
        setFrame((f) => { const nf = Math.min(n - 1, f + step); if (nf >= n - 1) setPlaying(false); return nf; });
      }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [playing, speed, fps, n]);

  // keys
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement).tagName;
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
      if (e.code === "Space") { e.preventDefault(); setPlaying((p) => !p); }
      if (e.code === "ArrowRight") setFrame((f) => Math.min(n - 1, f + 1));
      if (e.code === "ArrowLeft") setFrame((f) => Math.max(0, f - 1));
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [n]);

  const click = (k: number, ev: React.MouseEvent<HTMLCanvasElement>) => {
    const cam = cams[k], r = ev.currentTarget.getBoundingClientRect();
    const x = ((ev.clientX - r.left) / r.width) * srcSize[0], y = ((ev.clientY - r.top) / r.height) * srcSize[1];
    const hit = (overlays[cam]?.[String(frame)] ?? []).find((b) => !hidden.has(b[1]) && x >= b[2] && x <= b[4] && y >= b[3] && y <= b[5]);
    if (!hit) return setHighlight(new Set());
    const id = `${cam}:${hit[0]}`;
    setHighlight((h) => (h.has(id) ? new Set() : new Set([id])));
  };

  const missing = cams.filter((c) => !frames[c]);
  return (
    <div className="player" role="region" aria-label="Synchronised camera player">
      <div className="tiles">
        {cams.map((cam, k) => (
          <div className="tile" key={cam}>
            <canvas ref={(el) => { canvases.current[k] = el; }} width={DRAW_W} height={DRAW_H} onClick={(e) => click(k, e)}
                    role="img" aria-label={`${cam} frame ${frame} with track boxes`} />
            <span className="tag">{cam}</span>
          </div>
        ))}
      </div>
      <div className="bar">
        <button className="btn primary" onClick={() => setPlaying((p) => !p)} aria-label={playing ? "Pause" : "Play"}>
          {playing ? "Pause" : "Play"}</button>
        <input type="range" min={0} max={n - 1} value={frame} aria-label="Frame"
               onChange={(e) => { setFrame(+e.target.value); }} />
        <span className="clock">t = {(frame / fps).toFixed(1)} s · frame {frame}/{n - 1}</span>
        <select value={speed} onChange={(e) => setSpeed(+e.target.value)} aria-label="Playback speed">
          <option value={0.5}>0.5×</option><option value={1}>1×</option><option value={2}>2×</option>
        </select>
      </div>
      <div className="chips classes mt-3">
        {labels.map((l) => (
          <button key={l} className="btn" aria-pressed={!hidden.has(l)} title={hidden.has(l) ? `Show ${l}` : `Hide ${l}`}
                  onClick={() => setHidden((h) => { const s = new Set(h); s.has(l) ? s.delete(l) : s.add(l); return s; })}>
            <i className="swatch" style={{ background: `var(--${classToken(l)})` }} aria-hidden />{l}</button>
        ))}
        {highlight.size > 0 && <span className="chip accent">following {[...highlight].join(", ")}</span>}
      </div>
      <p className="source mb-0">
        {missing.length ? `No frames extracted for ${missing.join(", ")} (main.py precompute): boxes only. ` : ""}
        Boxes are the tracks stored for this run (dashed = lost); G ids are floor-plane tracks, identity tentative. Click a box to follow it · space plays · ← → step.
      </p>
    </div>
  );
}
