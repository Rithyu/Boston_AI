// Which database and run every screen shows. The run is chosen once (top bar) and kept in localStorage.
import { createContext, useContext, useEffect, useState, type ReactNode } from "react";
import { postJson, useApi, type Meta, type PlayStatus, type Run } from "./api";

interface RunState {
  meta: Meta | undefined;
  runId: string | null;
  run: Run | undefined;
  setRunId: (id: string) => void;
  error: Error | undefined;
  loading: boolean;
  projector: boolean;
  setProjector: (on: boolean) => void;
  api: (path: string) => string | null; // "/events" -> "/api/runs/<run>/events"
  play: PlayStatus | undefined;          // PLAY (D-064): enabled only in `main.py demo`
  startPlay: (mode: "replay" | "live") => Promise<void>;
  playError: Error | undefined;
}

const Ctx = createContext<RunState | null>(null);

export function RunProvider({ children }: { children: ReactNode }) {
  const [enabled, setEnabled] = useState(false);
  const play = useApi<PlayStatus>("/api/play", enabled ? 2000 : undefined);
  const playing = !!play.data?.running;
  const [startedAt, setStartedAt] = useState<number | null>(null); // wall time of the PLAY press, until its run appears
  const [playError, setPlayError] = useState<Error | undefined>();
  // While a run is being written the list of runs grows: re-read it; otherwise read it once.
  const meta = useApi<Meta>("/api/meta", playing || startedAt !== null ? 2000 : undefined);
  const [chosen, setChosen] = useState<string | null>(() => localStorage.getItem("vs.run"));
  useEffect(() => { if (play.data?.enabled) setEnabled(true); }, [play.data?.enabled]);
  const [projector, setProjector] = useState(() => localStorage.getItem("vs.projector") === "1");
  const ids = meta.data?.runs.map((r) => r.run_id) ?? [];
  const runId = chosen && ids.includes(chosen) ? chosen : meta.data?.default_run ?? null;
  const summary = useApi<Run>(runId ? `/api/runs/${runId}` : null);
  // A run still recording re-reads its summary; a finished one never polls.
  const live = useApi<Run>(runId && summary.data && !summary.data.finished ? `/api/runs/${runId}` : null, 2000);

  // Show the run PLAY started as soon as the database lists it.
  useEffect(() => {
    if (startedAt === null || !meta.data) return;
    const fresh = meta.data.runs.filter((r) => r.started_wall != null && r.started_wall >= startedAt - 5);
    if (fresh.length) {
      const id = fresh[fresh.length - 1].run_id;
      localStorage.setItem("vs.run", id);
      setChosen(id);
      setStartedAt(null);
    } else if (play.data && !play.data.running && play.data.exit_code != null) {
      setStartedAt(null); // the process ended before it wrote a run: nothing to show
    }
  }, [meta.data, startedAt, play.data]);

  useEffect(() => {
    document.documentElement.classList.toggle("projector", projector);
    localStorage.setItem("vs.projector", projector ? "1" : "0");
  }, [projector]);

  const value: RunState = {
    meta: meta.data,
    runId,
    run: live.data ?? summary.data,
    setRunId: (id) => { localStorage.setItem("vs.run", id); setChosen(id); },
    error: meta.error ?? summary.error,
    loading: meta.loading || summary.loading,
    projector,
    setProjector,
    api: (path) => (runId ? `/api/runs/${runId}${path}` : null),
    play: play.data,
    playError,
    startPlay: async (mode) => {
      setPlayError(undefined);
      try {
        const s = await postJson<PlayStatus & { started_wall: number }>("/api/play", { mode });
        setStartedAt(s.started_wall);
        setEnabled(true);
      } catch (e) {
        setPlayError(e as Error);
      }
    },
  };
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}

export function useRun(): RunState {
  const v = useContext(Ctx);
  if (!v) throw new Error("useRun outside RunProvider");
  return v;
}

/** What the screen shows, in the words of CLAUDE.md: replay is never presented as live. */
export function modeLabel(run: Run | undefined): { text: string; realtime: boolean } {
  if (!run) return { text: "NO RUN", realtime: false };
  const state = run.finished ? "" : run.interrupted ? " · STOPPED" : " · RUNNING";
  if (run.playback_mode === "stepped") return { text: "STEPPED REPLAY" + state, realtime: false };
  if (!run.live) return { text: "REALTIME REPLAY" + state, realtime: true }; // recorded SceneStates, paced at scene time
  return { text: run.finished ? "REALTIME 1× · RECORDED" : run.interrupted ? "REALTIME 1× · STOPPED" : "REALTIME 1× · RECORDING",
           realtime: true };
}
