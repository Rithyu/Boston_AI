import { NavLink, Outlet, useLocation } from "react-router";
import { modeLabel, useRun } from "../lib/run";
import { Chip, ErrorBoundary, ErrorPanel, Loading, NM } from "./ui";

const STAGES = [
  { to: "/", label: "FLOOR", end: true },
  { to: "/incidents", label: "INCIDENTS" },
  { to: "/ask", label: "ASK" },
  { to: "/agents", label: "AGENTS" },
  { to: "/scoreboard", label: "SCOREBOARD" },
  { to: "/how", label: "HOW IT WORKS" },
];

export default function Shell() {
  const { meta, runId, run, setRunId, error, loading, projector, setProjector, play, startPlay, playError } = useRun();
  const loc = useLocation();
  const mode = modeLabel(run);
  return (
    <>
      <header className="topbar">
        <div className="brand"><span className="logo" aria-hidden>V</span><span className="name">VISION<b>//</b>WH-026</span></div>
        <nav className="nav" aria-label="Stage select">
          {STAGES.map((s) => (
            <NavLink key={s.to} to={s.to} end={s.end} className={({ isActive }) => (isActive ? "active" : "")}>{s.label}</NavLink>
          ))}
        </nav>
        <div className="spacer" />
        {play?.enabled && <PlayControls running={play.running} mode={play.mode ?? null} exit={play.exit_code ?? null}
                                         log={play.log ?? null} error={playError} start={startPlay} />}
        {meta && meta.runs.length > 1 && (
          <label>
            <span className="sr-only">Run</span>
            <select value={runId ?? ""} onChange={(e) => setRunId(e.target.value)} title={`Runs stored in ${meta.db}`}>
              {[...meta.runs].reverse().map((r) => <option key={r.run_id} value={r.run_id}>{r.run_id}</option>)}
            </select>
          </label>
        )}
        <label className="toggle" title="Turns off the grid, scanlines, glow and animation">
          <input type="checkbox" checked={projector} onChange={(e) => setProjector(e.target.checked)} /> Projector
        </label>
      </header>

      <div className="hud" aria-label="What this screen shows">
        <span className={`cart ${mode.realtime ? "realtime" : ""}`}><span className="dot" aria-hidden />{mode.text}</span>
        {run ? <>
          <span className="item"><span className="k">run</span><span className="v">{run.run_id}</span></span>
          <span className="item"><span className="k">machine</span>{run.machine ? <span className="v">{run.machine}</span> : <NM text="not recorded" />}</span>
          <span className="item"><span className="k">condition</span>{run.condition
            ? <Chip kind={run.condition.startsWith("controlled") ? "ok" : "warn"}>{run.condition}</Chip> : <NM text="not recorded" />}</span>
          <span className="item"><span className="k">slow loop</span><span className="v">{run.models.join(", ") || "no model answered"}</span></span>
          <span className="item"><span className="k">database</span><span className="v">{meta?.db}</span></span>
        </> : <span className="muted">{meta?.problem ?? (loading ? "loading…" : "no run selected")}</span>}
      </div>

      <main className="page">
        {error ? <>
            <ErrorPanel error={error} what="the run could not be loaded" hint="The Scoreboard reads report files only and still works." />
            {/* the Scoreboard reads report files only, so it still works without the database */}
            {loc.pathname === "/scoreboard" && <div style={{ marginTop: 22 }}><ErrorBoundary resetKey={loc.pathname}><Outlet /></ErrorBoundary></div>}
          </>
          : loading && !run && !meta?.problem ? <Loading what="INSERT COIN" />
          : <ErrorBoundary resetKey={loc.pathname}><Outlet /></ErrorBoundary>}
      </main>
    </>
  );
}

/** PLAY (D-064): starts a new run in this demo session's database. REPLAY is the default demo: the recorded scene
 *  through the real agents at scene speed with recorded model answers (offline). LIVE decodes the video files through
 *  YOLO and the local model. The new run is selected when it appears; the HUD names its mode. */
function PlayControls({ running, mode, exit, log, error, start }: {
  running: boolean; mode: string | null; exit: number | null; log: string | null; error: Error | undefined;
  start: (mode: "replay" | "live") => Promise<void>;
}) {
  return (
    <div className="play" role="group" aria-label="Start a run">
      {running
        ? <span className="play-state" aria-live="polite"><span className="dot" aria-hidden />{mode === "live" ? "LIVE RUN" : "REPLAY"} RUNNING</span>
        : <>
            <button className="btn-arcade" onClick={() => start("replay")}
                    title="The recorded scene through the real agents at scene speed, with the model answers recorded earlier. No model call, no network.">
              ▶ PLAY REPLAY
            </button>
            <button className="btn-arcade ghost" onClick={() => start("live")}
                    title="The video files through YOLO and the local model at 1x on this machine (needs Ollama).">
              LIVE
            </button>
          </>}
      {!running && exit != null && exit !== 0 && <Chip kind="warn">last run stopped (exit {exit}; see {log})</Chip>}
      {error && <Chip kind="warn">{error.message}</Chip>}
    </div>
  );
}
