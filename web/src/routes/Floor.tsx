// FLOOR: watch the run. The player is the stored result of the run (replay, never live); the rail lists the events
// up to the playhead. Other screens seek here with ?t=<scene s>&follow=<cam:track,...>.
import { useEffect, useMemo, useRef, useState } from "react";
import { Link, useSearchParams } from "react-router";
import { useApi, type EventRow, type MapData, type Overlays } from "../lib/api";
import { cam, typeName, outcome, VERDICT_COLOR } from "../lib/format";
import { useReveal } from "../lib/motion";
import { useRun } from "../lib/run";
import Player, { type Seek } from "../player/Player";
import { Legend, SiteMap, type MapLayers } from "../charts/charts";
import { Chip, Empty, ErrorPanel, Hero, Loading, Stat, Tentative, Verdict } from "../components/ui";

type Filter = "all" | "sent" | "incidents";

export default function Floor() {
  const { run, api } = useRun();
  const [params] = useSearchParams();
  // A run being written right now (PLAY) is re-read every 2 s; a finished one is read once.
  const running = !!run && !run.finished && !run.interrupted;
  const overlays = useApi<Overlays>(api("/overlays"), running ? 2000 : undefined);
  const events = useApi<EventRow[]>(api("/events"), running ? 2000 : undefined);
  const [view, setView] = useState<"cameras" | "map">("cameras");
  const [filter, setFilter] = useState<Filter>("all");
  const fps = run?.fps ?? 5;
  const initial = useMemo<Seek>(() => ({
    frame: Math.round(Number(params.get("t") ?? 0) * fps),
    follow: (params.get("follow") ?? "").split(",").filter(Boolean),
    id: 0,
    play: false,
  }), [params, fps]);
  const [seek, setSeek] = useState<Seek>(initial);
  const [frame, setFrame] = useState(initial.frame);
  const ref = useRef<HTMLDivElement>(null);
  useReveal(ref, run?.run_id);
  // While the run is being written, the player follows the newest frame the agents have processed.
  const head = useMemo(() => Math.max(-1, ...Object.values(overlays.data ?? {}).flatMap((f) => Object.keys(f).map(Number))),
                       [overlays.data]);
  useEffect(() => {
    if (running && head >= 0) setSeek({ frame: head, follow: [], id: Date.now() });
  }, [running, head]);

  if (!run) return <Empty title="No run">No run is stored in this database. Build one with <span className="mono">main.py precompute</span>.</Empty>;
  const now = frame / fps;
  const all = events.data ?? [];
  const shown = all
    .filter((e) => filter === "all" || (filter === "sent" ? e.route === "local" || e.route === "cloud" : !!e.incident_id))
    .filter((e) => e.t_start <= now)
    .sort((a, b) => b.t_start - a.t_start)
    .slice(0, 12);
  const jump = (e: EventRow) => setSeek({ frame: Math.round(e.t_start * fps), follow: e.tracks, id: Date.now() });

  return (
    <div ref={ref}>
      <Hero title="Floor"
            actions={<div className="viewtoggle" role="group" aria-label="View">
              <button aria-pressed={view === "cameras"} onClick={() => setView("cameras")}>Cameras</button>
              <button aria-pressed={view === "map"} onClick={() => setView("map")}>Map</button>
            </div>}
            aside={<div className="statstrip">
              <Stat k="Events" v={run.counts.events} />
              <Stat k="Sent to a model" v={run.counts.sent} />
              <Stat k="Verdicts" v={run.counts.verdicts} />
              <Stat k="Incidents" v={run.counts.incidents} accent />
            </div>}>
        {heroText(run, running)}
      </Hero>

      <div className="split">
        <div className="card" data-reveal>
          <div style={{ display: view === "cameras" ? "block" : "none" }}>
            {overlays.error ? <ErrorPanel error={overlays.error} what="the track boxes could not be loaded" />
              : !overlays.data ? <Loading what="Loading frames" />
              : <Player cams={run.cameras} frames={run.frames} overlays={overlays.data} fps={fps} srcSize={run.src_size}
                        seek={seek} onFrame={setFrame} />}
          </div>
          {view === "map" && <FloorMap now={now} onTime={(t) => setSeek({ frame: Math.round(t * fps), follow: [], id: Date.now() })} />}
        </div>

        <aside className="card" data-reveal aria-label="Alerts up to the playhead">
          <div className="headline">
            <h2 className="m-0">Alerts · t ≤ {now.toFixed(1)} s</h2>
          </div>
          <div className="tabs mb-4" role="tablist" aria-label="Filter alerts">
            {(["all", "sent", "incidents"] as Filter[]).map((f) => (
              <button key={f} role="tab" aria-selected={filter === f} onClick={() => setFilter(f)}>
                {f === "all" ? "All" : f === "sent" ? "Sent to a model" : "In incidents"}</button>
            ))}
          </div>
          {events.error ? <ErrorPanel error={events.error} what="the events could not be loaded" />
            : !events.data ? <Loading />
            : shown.length === 0 ? <Empty title="No alert yet">Nothing of this kind before {now.toFixed(1)} s.{running ? " The run is still going." : " Press play."}</Empty>
            : <div className="rail">
              {shown.map((e) => (
                <div key={e.event_id} className={`row p${e.priority}`} style={{ borderLeftColor: VERDICT_COLOR[outcome(e)] }}>
                  <span className="t">{e.t_start.toFixed(1)}s</span>
                  <div>
                    <div className="what">{typeName(e.type)} · <span className="mono">{cam(e.camera)}</span></div>
                    <div className="chips meta">
                      <Chip kind={`p${e.priority}` as "p1"}>P{e.priority}</Chip>
                      {e.route === "local" || e.route === "cloud" ? <Verdict v={e.verdict} /> : <Chip>not sent · {e.reason_code}</Chip>}
                      {e.incident_id && <Tentative />}
                    </div>
                    <div className="chips meta">
                      <button className="btn sm" onClick={() => jump(e)}
                              aria-label={`Seek to ${e.t_start.toFixed(1)} s and follow ${e.tracks.join(", ")}`}>Seek</button>
                      <Link className="go" to={`/events/${e.event_id}`}>Details</Link>
                    </div>
                  </div>
                </div>
              ))}
            </div>}
          <p className="source">Newest first, up to the playhead. Priority: P1 zone entry, P3 stationary, P5 appear/disappear.</p>
        </aside>
      </div>
    </div>
  );
}

const LAYERS: { key: keyof MapLayers; label: string; color: string }[] = [
  { key: "points", label: "Ground points", color: "var(--series-1)" },
  { key: "tracks", label: "Floor-plane tracks (G)", color: "var(--series-1)" },
  { key: "links", label: "Incident links", color: "var(--tentative)" },
];

function FloorMap({ now, onTime }: { now: number; onTime: (t: number) => void }) {
  const { api, run } = useRun();
  const [layers, setLayers] = useState<MapLayers>({ points: true, tracks: true, links: true });
  const map = useApi<MapData>(api("/map"));
  const span = run ? Math.max(...Object.values(run.frames), 1) / run.fps : 60;
  if (map.error) return <ErrorPanel error={map.error} what="the site map could not be drawn" />;
  if (!map.data) return <Loading what="Loading map" />;
  const hasTracks = !!map.data.global_tracks;
  return (
    <div>
      <Legend items={[{ label: "Person (ground point)", color: "var(--series-1)" }, { label: "Other class", color: "var(--series-4)" },
                      ...(hasTracks ? [{ label: "Floor-plane track (G id)", color: "var(--series-1)" }] : []),
                      { label: "Incident link", color: "var(--tentative)", dashed: true }]} />
      <div className="cluster mb-3" role="group" aria-label="Map layers">
        {LAYERS.filter((l) => l.key !== "tracks" || hasTracks).map((l) => (
          <button key={l.key} className="btn sm" aria-pressed={layers[l.key]} title={layers[l.key] ? `Hide ${l.label.toLowerCase()}` : `Show ${l.label.toLowerCase()}`}
                  onClick={() => setLayers((v) => ({ ...v, [l.key]: !v[l.key] }))}>
            <i className="swatch" style={{ background: l.color, ...(l.key === "links" ? { outline: "1px dashed var(--tentative)" } : {}) }} aria-hidden />{l.label}
          </button>))}
        <span className="muted fs-sm">Floor-plane tracks and incident links are TENTATIVE: joined by position and timing, never by appearance.</span>
      </div>
      <SiteMap data={map.data} now={now} layers={layers} />
      <div className="player"><div className="bar">
        <input type="range" min={0} max={span} step={0.2} value={now} aria-label="Map time"
               onChange={(e) => onTime(+e.target.value)} />
        <span className="clock">t = {now.toFixed(1)} s</span>
      </div></div>
      <p className="source">Track foot points projected to the ground with {map.data.source} (every {map.data.every_n_frames}th frame);
        the last 3 s are bright. Links join the events of an incident and are never an identity claim.
        {map.data.global_tracks
          ? ` Lines are floor-plane tracks: views from different cameras${map.data.ground_config?.merge_m != null ? ` within ${map.data.ground_config.merge_m} m` : ""} at the same instant are joined, with no appearance re-identification (D-066)${map.data.ground_summary ? `; ${map.data.ground_summary.global_tracks} tracks from ${map.data.ground_summary.local_tracks} per-camera person tracks` : ""}.`
          : " This run stored no floor-plane tracks."}</p>
    </div>
  );
}

/** What the Floor is showing, in plain words: never a live feed unless it is one (CLAUDE.md). */
function heroText(run: NonNullable<ReturnType<typeof useRun>["run"]>, running: boolean): string {
  const r = run.replay;
  const answers = run.recorded_answers
    ? ` No model is called: the model answers are replayed from a recording${r ? ` (${r.replayed} of ${r.recorded} used; ${r.not_recorded} request(s) had no recorded answer)` : ""}.`
    : "";
  if (run.live) {
    return running
      ? "A live run is processing the video files now at 1×: YOLO and the local model on this machine. The player follows the newest processed frame."
      : "A realtime run at 1× over the video files, played back from its stored rows. This is a recording, not a live feed.";
  }
  if (run.playback_mode === "stepped") {
    return "A stepped replay: every frame was processed, then the stored result is played back here. This is a recording, not a live feed." + answers;
  }
  return (running
    ? "A replay is running now: the recorded scene goes through the real agents at scene speed. The player follows the newest processed frame. This is a replay, not a live feed."
    : "A realtime replay of the recorded scene, played back from its stored rows. This is a recording, not a live feed.") + answers;
}
