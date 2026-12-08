import { NavLink, Outlet, useLocation } from "react-router";
import { modeLabel, useRun } from "../lib/run";
import { useTheme } from "../lib/theme";
import { Chip, ErrorBoundary, ErrorPanel, Loading, NM } from "./ui";

const PAGES = [
  { to: "/", label: "Floor", end: true },
  { to: "/incidents", label: "Incidents" },
  { to: "/ask", label: "Ask" },
  { to: "/agents", label: "Agents" },
  { to: "/scoreboard", label: "Scoreboard" },
  { to: "/how", label: "How it works" },
];

export default function Shell() {
  const { meta, runId, run, setRunId, error, loading, projector, setProjector, play, startPlay, playError } = useRun();
  const loc = useLocation();
  const mode = modeLabel(run);
  const [theme, setTheme] = useTheme();
  return (
    <>
      <header className="topbar">
        <div className="brand"><span className="logo" aria-hidden>V</span><span className="name">Vision System<b>/</b>Warehouse 026</span></div>
        <nav className="nav" aria-label="Main navigation">
          {PAGES.map((s) => (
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
        <div className="seg" role="group" aria-label="Colour theme">
          <button aria-pressed={theme === "light"} onClick={() => setTheme("light")}>Light</button>
          <button aria-pressed={theme === "dark"} onClick={() => setTheme("dark")}>Dark</button>
        </div>
        <label className="toggle" title="Larger text and no animation, for a projector">
          <input type="checkbox" checked={projector} onChange={(e) => setProjector(e.target.checked)} /> Projector
        </label>
      </header>

      <div className="hud" role="status" aria-label="What this screen shows">
        <span className={`cart ${mode.realtime ? "realtime" : ""}`}><span className="dot" aria-hidden />{mode.text}</span>
        {run ? <>
          <span className="item"><span className="k">Run</span><span className="v">{run.run_id}</span></span>
          <span className="item"><span className="k">Machine</span>{run.machine ? <span className="v">{run.machine}</span> : <NM text="not recorded" />}</span>
          <span className="item"><span className="k">Condition</span>{run.condition
            ? <Chip kind={run.condition.startsWith("controlled") ? "ok" : "warn"}>{run.condition}</Chip> : <NM text="not recorded" />}</span>
          <span className="item"><span className="k">Detector</span>{run.detector ? <span className="v">{run.detector}</span> : <NM text="not recorded" />}</span>
          <span className="item"><span className="k">Slow loop</span><span className="v">{run.models.join(", ") || "no model answered"}</span></span>
          <span className="item"><span className="k">Database</span><span className="v">{meta?.db}</span></span>
        </> : <span className="muted">{meta?.problem ?? (loading ? "loading…" : "no run selected")}</span>}
      </div>

      <main className="page">
        {error ? <>
            <ErrorPanel error={error} what="the run could not be loaded" hint="The Scoreboard reads report files only and still works." />
            {/* the Scoreboard reads report files only, so it still works without the database */}
            {loc.pathname === "/scoreboard" && <div className="section"><ErrorBoundary resetKey={loc.pathname}><Outlet /></ErrorBoundary></div>}
          </>
          : loading && !run && !meta?.problem ? <Loading what="Loading the run" />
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
        ? <span className="play-state" aria-live="polite"><span className="dot" aria-hidden />{mode === "live" ? "Live run" : "Replay"} running</span>
        : <>
            <button className="btn primary" onClick={() => start("replay")}
                    title="The recorded scene through the real agents at scene speed, with the model answers recorded earlier. No model call, no network.">
              Play replay
            </button>
            <button className="btn" onClick={() => start("live")}
                    title="The video files through YOLO and the local model at 1x on this machine (needs Ollama).">
              Run live
            </button>
          </>}
      {!running && exit != null && exit !== 0 && <Chip kind="warn">last run stopped (exit {exit}; see {log})</Chip>}
      {error && <Chip kind="warn">{error.message}</Chip>}
    </div>
  );
}
