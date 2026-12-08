// AGENTS: who did what. Roster cards from agent_status, work over the run (wall clock), the routing log and one
// event traced hop by hop.
import { useMemo, useRef, useState } from "react";
import { Link } from "react-router";
import { useApi, type Agents, type EventRow, type Hop, type RoutingRow, type EventDetail } from "../lib/api";
import { cam, typeName } from "../lib/format";
import { useReveal } from "../lib/motion";
import { useRun } from "../lib/run";
import { HBars, Legend, StepLines } from "../charts/charts";
import { Chip, Empty, ErrorPanel, Hero, Loading, NM, Source, Tabs, Val } from "../components/ui";

const JOB: Record<string, string> = {
  perception: "frames → YOLO11n → ByteTrack → SceneState", trigger: "SceneState → event candidates (rules)",
  router: "candidates → send to a model, or skip with a reason", reasoner: "keyframes → VLM → claims",
  verifier: "claims ↔ recorded tracks → verdicts", memory: "every message → SQLite",
};
const WORK: [string, string, string][] = [["trigger", "handled", "#a78bfa"], ["router", "decisions", "#ffb547"],
  ["reasoner", "calls", "#22d3ee"], ["verifier", "verified", "#34d399"], ["memory", "events", "#ff3ea5"]];

type Tab = "work" | "routing" | "trace";

export default function AgentsScreen() {
  const { run, api } = useRun();
  const agents = useApi<Agents>(api("/agents"), run && !run.finished ? 2000 : undefined);
  const [tab, setTab] = useState<Tab>("work");
  const ref = useRef<HTMLDivElement>(null);
  useReveal(ref, `${!!agents.data}`);
  if (!run) return null;
  const stepped = run.playback_mode === "stepped";

  return (
    <div ref={ref}>
      <Hero stage="STAGE 4 · AGENTS" glow="Six agents," title="two loops">
        The fast loop (perception, trigger) keeps up with the cameras; the slow loop (router, reasoner, verifier, memory)
        works through what the router sends it. Each card is the last status the agent stored for this run.
      </Hero>

      {agents.error ? <ErrorPanel error={agents.error} /> : !agents.data ? <Loading />
        : agents.data.status.length === 0 ? <Empty title="NO STATUS">No agent status is stored for this run.</Empty>
        : <div className="roster">
          {agents.data.status.map((a) => (
            <div className="card" key={a.agent} data-reveal>
              <h3>{a.agent} <Chip kind={a.loop === "fast" ? "accent" : "mono"}>{a.loop} loop</Chip>
                <Chip kind={a.state === "running" || a.state === "ready" ? "ok" : ""}>{a.state}</Chip></h3>
              <div className="job">{JOB[a.agent] ?? ""}{a.detail ? ` · ${a.detail}` : ""}</div>
              {Object.entries(a.counters).map(([k, v]) => (
                <div className="kv" key={k}><span>{k.replace(/_/g, " ")}</span><b>{v.toLocaleString("en-US")}</b></div>
              ))}
              {Object.entries(a.metrics).map(([k, v]) => (
                <div className="kv" key={k}><span>{a.agent === "perception" && k === "last_detect_ms" ? "detector time" : k.replace(/_/g, " ")}</span>
                  {a.agent === "perception" && k === "last_detect_ms" && stepped ? <NM text="not measured in a stepped replay" /> : <Val v={v} digits={2} />}</div>
              ))}
            </div>
          ))}
        </div>}
      {stepped && agents.data && <p className="source">Stepped replay: Perception re-plays a recorded run, so its timing is replay
        overhead, not detector time. Detector timings are on the Scoreboard (Speed), from the measured reports.</p>}

      <div style={{ marginTop: 34 }}>
        <Tabs label="Agent detail" value={tab} onChange={setTab}
              tabs={[{ id: "work", label: "WORK OVER TIME" }, { id: "routing", label: "ROUTING LOG" }, { id: "trace", label: "ONE EVENT, HOP BY HOP" }]} />
      </div>
      {tab === "work" && agents.data && <Work data={agents.data} stepped={stepped} />}
      {tab === "routing" && <Routing />}
      {tab === "trace" && <Trace />}
    </div>
  );
}

function Work({ data, stepped }: { data: Agents; stepped: boolean }) {
  const series = WORK.map(([agent, counter, color]) => ({
    name: `${agent}: ${counter}`, color,
    points: data.series.filter((s) => s.agent === agent && s.counters[counter] !== undefined)
      .map((s) => [s.wall_s, s.counters[counter]] as [number, number]),
  })).filter((s) => s.points.length);
  if (!series.length) return <Empty title="NO SAMPLES">No status samples are stored for this run.</Empty>;
  return (
    <div className="card" data-reveal>
      <h2>Cumulative work · wall clock</h2>
      <Legend items={series.map((s) => ({ label: s.name, color: s.color }))} />
      <StepLines series={series} xLabel="wall seconds since the first sample" yLabel="cumulative count (log)" />
      <Source summary={<>From agent_status_log ({data.series.length} samples). Log scale: Trigger handles one SceneState per camera per frame, the Reasoner a handful of calls.</>}>
        <p>{stepped ? "Stepped replay: the fast loop finishes the scene within seconds; the rest of the curve is the slow loop working through its queue."
          : "Realtime: the scene advances with the wall clock."}</p>
      </Source>
    </div>
  );
}

function Routing() {
  const { api, run } = useRun();
  const rows = useApi<RoutingRow[]>(api("/routing"));
  const [route, setRoute] = useState<string | null>(null);
  const counts = useMemo(() => {
    const m = new Map<string, { n: number; send: boolean }>();
    for (const r of rows.data ?? []) {
      const k = `${r.route} · ${r.reason_code}`;
      m.set(k, { n: (m.get(k)?.n ?? 0) + 1, send: r.route === "local" || r.route === "cloud" });
    }
    return [...m.entries()].sort((a, b) => b[1].n - a[1].n);
  }, [rows.data]);
  if (rows.error) return <ErrorPanel error={rows.error} />;
  if (!rows.data) return <Loading />;
  const routes = [...new Set(rows.data.map((r) => r.route))].sort();
  const shown = rows.data.filter((r) => !route || r.route === route);
  return (
    <div className="grid">
      <div className="card" data-reveal>
        <h2>Decisions · {rows.data.length}</h2>
        <HBars items={counts.map(([k, v]) => ({ label: k, value: v.n, color: v.send ? "#22d3ee" : "#5b6478" }))} />
        <p className="source">An event can receive several decisions: a send that waits in a full queue can later be skipped
          (reasoner_saturated) or evicted for a higher-priority event.</p>
      </div>
      <div className="card" data-reveal>
        <div className="headline"><h2 style={{ margin: 0 }}>Log</h2>
          <div className="chips">{[null, ...routes].map((r) => (
            <button key={r ?? "all"} className="btn" aria-pressed={route === r} style={{ minHeight: 36, padding: "6px 12px", fontSize: 14 }}
                    onClick={() => setRoute(r)}>{r ?? "all"}</button>))}</div></div>
        <div className="table-wrap" style={{ maxHeight: 560, overflowY: "auto" }}>
          <table className="t"><thead><tr><th>scene s</th><th>event</th><th>route</th><th>reason</th><th>{run?.recorded_answers ? "replayed wait s" : "model s"}</th></tr></thead>
            <tbody>{shown.map((r, i) => (
              <tr key={i}><td className="num">{r.t_start.toFixed(1)}</td>
                <td><Link className="glow" to={`/events/${r.event_id}`}>{typeName(r.type)}</Link> <span className="faint mono">{cam(r.camera)}</span></td>
                <td><Chip kind={r.route === "local" || r.route === "cloud" ? "accent" : ""}>{r.route}</Chip></td>
                <td><span className="mono" style={{ fontSize: 13 }}>{r.reason_code}</span><div className="muted" style={{ fontSize: 14 }}>{r.reason}</div></td>
                <td className="num"><Val v={r.latency_ms === null ? null : r.latency_ms / 1000} digits={1} nm="not sent" /></td></tr>))}</tbody></table>
        </div>
        <p className="source">Model latency is not measured for an event that never reached a model.</p>
      </div>
    </div>
  );
}

function Trace() {
  const { api } = useRun();
  const traced = useApi<{ event_id: string; hops: number }[]>(api("/traces"));
  const events = useApi<EventRow[]>(api("/events"));
  const [pick, setPick] = useState<string | null>(null);
  const id = pick ?? traced.data?.[0]?.event_id ?? null;
  const detail = useApi<EventDetail>(id ? api(`/events/${id}`) : null);
  if (traced.error) return <ErrorPanel error={traced.error} />;
  if (!traced.data) return <Loading />;
  if (!traced.data.length) return <Empty title="NO TRACE">No trace is stored for this run.</Empty>;
  const ev = new Map((events.data ?? []).map((e) => [e.event_id, e]));
  const hops: Hop[] = detail.data?.hops ?? [];
  const timed = hops.filter((h) => h.ms_since_prev !== null);
  const total = timed.reduce((s, h) => s + (h.ms_since_prev ?? 0), 0);
  return (
    <div className="card" data-reveal>
      <div className="headline">
        <h2 style={{ margin: 0 }}>One event, hop by hop</h2>
        <label><span className="sr-only">Event</span>
          <select className="btn" value={id ?? ""} onChange={(e) => setPick(e.target.value)} style={{ fontFamily: "var(--mono)" }}>
            {traced.data.map((t) => {
              const e = ev.get(t.event_id);
              return <option key={t.event_id} value={t.event_id}>{e ? `${e.t_start.toFixed(1)} s · ${cam(e.camera)} · ${typeName(e.type)}` : t.event_id.slice(0, 8)} · {t.hops} hops</option>;
            })}
          </select></label>
      </div>
      {detail.error ? <ErrorPanel error={detail.error} /> : !detail.data ? <Loading /> : <>
        <p className="muted">Hop 0: {hops[0]?.agent} · {hops[0]?.action} (start). End to end: <Val v={total} unit="ms" digits={1} /></p>
        <HBars log unit=" ms" items={timed.map((h) => ({ label: `${h.hop}. ${h.agent} · ${h.action}`, value: h.ms_since_prev,
          color: h.agent === "reasoner" ? "#22d3ee" : "#7c8aa8" }))} />
        <p className="source">perf_counter time from the previous hop (trace_hops), log scale. The Reasoner hop includes the wait in
          its queue, not only the model call. <Link className="glow" to={`/events/${id}`}>Event details ▸</Link></p>
      </>}
    </div>
  );
}
