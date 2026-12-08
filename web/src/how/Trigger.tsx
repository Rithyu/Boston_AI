// Chapter 4 · Trigger: four rules turn tracks into event candidates, per camera. Each track's life is a bar; each
// candidate the Trigger emitted sits on its track's bar at the time its rule fired. The rule settings are read
// from config/triggers.yaml; the zone and the inside/outside test are the Trigger's own.
import { useMemo, useState } from "react";
import { Link } from "react-router";
import { useApi, type EventRow, type HowTrigger } from "../lib/api";
import { cam, typeName } from "../lib/format";
import { useRun } from "../lib/run";
import { useWidth } from "../charts/charts";
import { Chip, ErrorPanel, Loading } from "../components/ui";
import { FrameBoxes } from "./FrameBoxes";

const RULES: { key: string; type: string[]; what: string; color: string; shape: string }[] = [
  { key: "appearance", type: ["object_appearance"], what: "a new track has been matched for long enough to be real, and was not there at the start", color: "var(--verified)", shape: "M0,-8 L8,7 L-8,7 Z" },
  { key: "disappearance", type: ["object_disappearance"], what: "a confirmed track has gone unmatched for long enough that it is gone, not just hidden for a moment", color: "var(--alert)", shape: "M0,8 L8,-7 L-8,-7 Z" },
  { key: "zone", type: ["zone_entry", "zone_exit"], what: "a track's bottom-centre (where it stands) crosses into or out of a marked zone and stays across for a few frames", color: "var(--series-1)", shape: "M-7,-7 H7 V7 H-7 Z" },
  { key: "stationary", type: ["stationary_object"], what: "a track stays within a small, size-relative distance of one spot for long enough", color: "var(--tentative)", shape: "M0,-8 L8,0 L0,8 L-8,0 Z" },
];
const ruleOf = (t: string) => RULES.find((r) => r.type.includes(t));

function settings(cfg: Record<string, unknown>, key: string): [string, unknown][] {
  const v = cfg[key];
  return v && typeof v === "object" ? Object.entries(v as Record<string, unknown>).filter(([k]) => k !== "enabled") : [];
}

function Lanes({ tracks, events, span }: { tracks: HowTrigger["tracks"]; events: EventRow[]; span: number }) {
  const [box, W] = useWidth();
  const row = 24, m = { l: 130, r: 16, t: 26, b: 30 };
  const H = m.t + m.b + row * tracks.length;
  const x = (t: number) => m.l + (t / span) * (W - m.l - m.r);
  const idx = new Map(tracks.map((t, i) => [t.track_id, i]));
  const ticks = Array.from({ length: Math.floor(span / 10) + 1 }, (_, i) => i * 10);
  return (
    <div ref={box}><svg className="chart" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Track lives and the candidates fired on them">
      <g className="grid">{ticks.map((t) => <line key={t} x1={x(t)} x2={x(t)} y1={m.t - 6} y2={H - m.b} />)}</g>
      {ticks.map((t) => <text key={t} x={x(t)} y={H - 10} textAnchor="middle">{t}</text>)}
      <text className="title" x={W - m.r} y={H - 10} textAnchor="end">scene s</text>
      {tracks.map((t, i) => (
        <g key={t.track_id}>
          <text x={m.l - 10} y={m.t + i * row + 16} textAnchor="end" style={{ fill: "var(--muted)", fontSize: 12, fontFamily: "var(--mono)" }}>
            #{t.track_id.split(":")[1]} {t.label}</text>
          <rect x={x(t.t_first)} y={m.t + i * row + 6} width={Math.max(3, x(t.t_last) - x(t.t_first))} height={row - 12} rx={5} fill="var(--surface-3)" />
        </g>
      ))}
      {events.map((e) => {
        const r = ruleOf(e.type);
        const i = e.tracks.map((t) => idx.get(t)).find((v) => v !== undefined);
        if (!r || i === undefined) return null;
        return (
          <Link key={e.event_id} to={`/events/${e.event_id}`} aria-label={`${typeName(e.type)} at ${e.detected.toFixed(1)} s`}>
            <path d={r.shape} transform={`translate(${x(e.detected)},${m.t + i * row + row / 2})`} fill={r.color} stroke="var(--surface)" strokeWidth={1.5}>
              <title>{`${typeName(e.type)} · fired at ${e.detected.toFixed(1)} s · spans ${e.t_start.toFixed(1)}–${e.t_end.toFixed(1)} s`}</title>
            </path>
          </Link>);
      })}
    </svg></div>
  );
}

export default function Trigger() {
  const { api, run } = useRun();
  const t = useApi<HowTrigger>(api("/how/trigger"));
  const events = useApi<EventRow[]>(api("/events"));
  const [camera, setCamera] = useState<string | null>(null);
  const cams = run?.cameras ?? [];
  const c = camera ?? cams[cams.length - 1] ?? "";
  const tracks = useMemo(() => (t.data?.tracks ?? []).filter((x) => x.camera === c), [t.data, c]);
  const evs = useMemo(() => (events.data ?? []).filter((e) => e.camera === c), [events.data, c]);
  if (!run) return null;
  if (t.error || events.error) return <ErrorPanel error={(t.error ?? events.error)!} />;
  if (!t.data || !events.data) return <Loading />;
  const d = t.data;
  const span = Math.max(1, ...d.tracks.map((x) => x.t_last), ...events.data.map((e) => e.t_end));
  const zones = d.zones[c] ?? [];
  const zoneEvent = evs.find((e) => e.type === "zone_entry" && d.zone_paths[e.tracks[0]]);
  const path = zoneEvent ? d.zone_paths[zoneEvent.tracks[0]] : undefined;
  const zoneFrame = zoneEvent ? Math.round(zoneEvent.t_start * run.fps) : 0;
  const counts = RULES.map((r) => evs.filter((e) => r.type.includes(e.type)).length);

  return (
    <div className="grid gap-4">
      <div className="grid g2" data-reveal>
        {RULES.map((r, i) => (
          <div key={r.key} className="card tight">
            <div className="headline mb-2">
              <h3 style={{ margin: 0, display: "flex", gap: 10, alignItems: "center" }}>
                <svg width="20" height="20" viewBox="-10 -10 20 20" aria-hidden><path d={r.shape} fill={r.color} /></svg>{r.key}</h3>
              <span className="chips"><Chip kind="mono">{counts[i]} on {cam(c)}</Chip></span>
            </div>
            <p className="muted" style={{ margin: "0 0 8px" }}>Fires when {r.what}.</p>
            <div className="chips">{settings(d.config, r.key).map(([k, v]) => <Chip key={k} kind="mono">{k}: {Array.isArray(v) ? (v.length ? v.join(",") : "any class") : String(v)}</Chip>)}</div>
          </div>))}
      </div>

      <div className="card" data-reveal>
        <div className="headline">
          <h2 className="m-0">Every track on {cam(c)}, and what fired on it</h2>
          <div className="viewtoggle" role="group" aria-label="Camera">
            {cams.map((x) => <button key={x} aria-pressed={x === c} onClick={() => setCamera(x)}>{cam(x).toUpperCase()}</button>)}
          </div>
        </div>
        {tracks.length ? <Lanes tracks={tracks} events={evs} span={span} /> : <p className="muted">No track is stored for this camera.</p>}
        <p className="source">Bars: first to last observation of each track (tracks table). Marks: each candidate at the scene time its rule fired
          (events.detected_unix); click one for the event. Every transition event spans event_window_s = {String(d.config.event_window_s)} s. Rules: {d.source};
          code: agents/trigger_agent.py.</p>
      </div>

      {zones.length > 0 && <div className="split" data-reveal>
        <div className="card">
          <h2>The zone on {cam(c)}</h2>
          <FrameBoxes camera={c} frame={zoneFrame} have={run.frames[c]} size={run.src_size}
                      tag={zoneEvent ? `${zoneEvent.t_start.toFixed(1)} s · track ${zoneEvent.tracks[0]}` : cam(c)}>
            {zones.map((z) => <polygon key={z.zone_id} points={z.polygon.map((p) => p.join(",")).join(" ")} fill="var(--video-person)" fillOpacity={0.14}
                                       stroke="var(--video-person)" strokeWidth={4} strokeDasharray="14 8" />)}
            {path?.points.map(([ts, px, py, inside], i) => (
              <circle key={i} cx={px} cy={py} r={ts <= (zoneEvent?.t_end ?? 0) ? 12 : 7} fill={inside ? "var(--video-person)" : "var(--video-other)"} stroke="var(--frame-bg)" strokeWidth={2}
                      opacity={ts <= (zoneEvent?.t_end ?? 0) ? 0.95 : 0.35} />))}
          </FrameBoxes>
        </div>
        <div className="card">
          <h2>Inside or outside</h2>
          {zones.map((z) => <p className="mt-0" key={z.zone_id}><b>{z.zone_id}</b>{z.name ? ` · ${z.name}` : ""}</p>)}
          <p className="muted">Each dot is where the track stood in one frame: the bottom-centre of its box. <span className="swatch" style={{ background: "var(--video-person)" }} aria-hidden /> Blue is
            inside the polygon, grey outside, by the same test the Trigger runs. A crossing counts after {String((d.config.zone as Record<string, unknown>)?.confirm_frames)} frames
            on the new side, and only for a track first seen on the other side.</p>
          {path && zoneEvent ? <>
            <div className="kv"><span>track</span><b>{zoneEvent.tracks[0]}</b></div>
            <div className="kv"><span>frames outside, then inside</span><b>{path.points.filter((p) => !p[3]).length} · {path.points.filter((p) => p[3]).length}</b></div>
            <div className="kv"><span>candidate</span><b><Link className="linkish" to={`/events/${zoneEvent.event_id}`}>{typeName(zoneEvent.type)} · {zoneEvent.t_start.toFixed(1)} s ▸</Link></b></div>
            <p className="muted">{zoneEvent.reason}</p>
          </> : <p className="muted">No zone entry was fired on this camera.</p>}
          <p className="source">Zone polygon: the clip set's scene (working-resolution pixels). Path: track_observations of this run.</p>
        </div>
      </div>}
    </div>
  );
}
