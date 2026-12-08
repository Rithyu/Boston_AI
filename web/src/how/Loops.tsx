// Chapter 2 · The two loops: the recorded bus log replayed on the architecture diagram. Every dot is one stored
// bus_log row (one publish into one consumer's queue); a red ✕ is a publish the queue refused. The clock is the
// run's own perf_counter time, so a stepped replay plays at processing speed, not camera speed.
import { useEffect, useMemo, useRef, useState } from "react";
import { useApi, type BusLog, type How, type HowChannel, type TourHop } from "../lib/api";
import { reducedMotion } from "../lib/motion";
import { useRun } from "../lib/run";
import { Chip, Empty, ErrorPanel, Loading, NM } from "../components/ui";
import { AGENT_LABEL, Diagram, edgeKey, edgeLine, JOB, type EdgeState } from "./Diagram";

const SPEEDS = [0.05, 0.25, 1, 4, 16];
const TRAVEL_S = 0.45; // on-screen seconds a dot takes to cross its edge (display only, not a measurement)
const MAX_DOTS = 320;

/** Index of the first value > x in a sorted array. */
function upper(a: number[], x: number): number {
  let lo = 0, hi = a.length;
  while (lo < hi) { const m = (lo + hi) >> 1; if (a[m] <= x) lo = m + 1; else hi = m; }
  return lo;
}

export default function Loops({ how }: { how: How }) {
  const { api, run } = useRun();
  const bus = useApi<BusLog>(api("/how/bus"));
  const sample = useApi<TourHop[]>(how.tour.default ? api(`/how/tour/${how.tour.default}`) : null);
  const [now, setNow] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(0.25);
  const [pick, setPick] = useState<string | null>("router");
  const last = useRef<number | null>(null);
  const chans = how.topology.channels;

  const span = bus.data?.span_s ?? 0;
  // the replay opens just before the first drawn message (the log's clock starts at the run's first publish of any topic)
  const start = bus.data?.n ? Math.max(0, bus.data.t[0] - 0.05) : 0;
  useEffect(() => { setNow(start); }, [start]);
  // Per edge: sorted publish times, delivered and refused apart, for counts "so far" by binary search.
  const perEdge = useMemo(() => {
    const out: Record<string, { ok: number[]; no: number[] }> = {};
    const b = bus.data;
    if (!b) return out;
    for (let i = 0; i < b.n; i++) {
      const k = edgeKey(b.channels[b.c[i]], b.to[i]);
      (out[k] ??= { ok: [], no: [] })[b.ok[i] ? "ok" : "no"].push(b.t[i]);
    }
    return out;
  }, [bus.data]);

  useEffect(() => {
    if (!playing) { last.current = null; return; }
    let raf = 0;
    const tick = (ts: number) => {
      const dt = last.current === null ? 0 : (ts - last.current) / 1000;
      last.current = ts;
      setNow((n) => {
        const next = n + dt * speed;
        if (next >= span) { setPlaying(false); return span; }
        return next;
      });
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [playing, speed, span]);

  if (bus.error) return <ErrorPanel error={bus.error} />;
  if (!bus.data) return <Loading what="LOADING THE BUS LOG" />;
  const b = bus.data;
  if (!b.n) return <Empty title="NO BUS LOG">This run stored no bus log, so there is nothing to replay.</Empty>;

  const travel = TRAVEL_S * speed;
  const edgeState: Record<string, EdgeState> = {};
  for (const [k, v] of Object.entries(perEdge)) edgeState[k] = { delivered: upper(v.ok, now), refused: upper(v.no, now) };
  const active: Record<string, boolean> = {};
  const lo = upper(b.t, now - travel), hi = upper(b.t, now);
  const dots = [];
  const chanBy = new Map(chans.map((c) => [c.name, c]));
  for (let i = Math.max(lo, hi - MAX_DOTS); i < hi; i++) {
    const c = chanBy.get(b.channels[b.c[i]])!;
    const [x1, y1, x2, y2] = edgeLine(c, b.to[i]);
    const f = Math.min(1, (now - b.t[i]) / travel);
    active[c.from] = true;
    if (b.ok[i]) {
      dots.push(<circle key={i} className="dg-dot" cx={x1 + (x2 - x1) * f} cy={y1 + (y2 - y1) * f} r={5} />);
    } else { // a refused publish stops at the queue's door
      const g = Math.min(f, 0.5);
      dots.push(<text key={i} className="dg-x" x={x1 + (x2 - x1) * g} y={y1 + (y2 - y1) * g + 5} textAnchor="middle">✕</text>);
    }
  }
  // The two loops' spans, from the rows: when the fast loop's last message went out, and when the slow loop's first
  // and last model answers came back.
  const fastIdx = new Set(["scene_states.trigger", "scene_states.memory", "candidates.router", "candidates.memory"].map((n) => b.channels.indexOf(n)));
  let fastEnd = 0, slowFirst: number | null = null, slowEnd = 0;
  const resIdx = b.channels.indexOf("reasoning_results");
  for (let i = 0; i < b.n; i++) {
    if (fastIdx.has(b.c[i])) fastEnd = Math.max(fastEnd, b.t[i]);
    if (b.c[i] === resIdx) { slowFirst = slowFirst ?? b.t[i]; slowEnd = Math.max(slowEnd, b.t[i]); }
  }
  const total = (k: string): [number, number] => perEdge[k] ? [perEdge[k].ok.length, perEdge[k].no.length] : [0, 0];
  const refusedTotal = Object.values(perEdge).reduce((s, v) => s + v.no.length, 0);

  return (
    <div className="grid" style={{ gap: 18 }}>
      <div className="card" data-reveal>
        <div className="headline">
          <div className="chips">
            <button className="btn-arcade" onClick={() => { if (now >= span) setNow(start); setPlaying((p) => !p); }} aria-pressed={playing}>
              {playing ? "❚❚ PAUSE" : "▶ PLAY"}</button>
            <div className="viewtoggle" role="group" aria-label="Replay speed">
              {SPEEDS.map((s) => <button key={s} aria-pressed={speed === s} onClick={() => setSpeed(s)}>{s}×</button>)}
            </div>
            <button className="btn" onClick={() => { setPlaying(false); setNow(start); }}>⏮ Start</button>
            {slowFirst !== null && <button className="btn" onClick={() => { setNow(Math.max(0, slowFirst! - 1)); setSpeed(4); setPlaying(true); }}>
              Skip to the first model answer ▸</button>}
          </div>
          <span className="mono" aria-live="off">{now.toFixed(1)} s <span className="faint">of {span.toFixed(1)} s</span></span>
        </div>
        <p className="muted" style={{ marginTop: 0 }}>
          The fast loop's last message went out at <b className="mono">{fastEnd.toFixed(2)} s</b>.{" "}
          {slowFirst !== null
            ? <>The first model answer came back at <b className="mono">{slowFirst.toFixed(1)} s</b>, the last at <b className="mono">{slowEnd.toFixed(1)} s</b>.</>
            : <>No model answer is in the bus log.</>}
          {run?.source_run ? <> In this run perception replays the stored SceneStates of <span className="mono">{run.source_run.split("/").pop()}</span>, so
            the fast loop runs at replay speed, not camera speed.</> : null}
        </p>
        <label className="sr-only" htmlFor="bus-scrub">Replay time</label>
        <input id="bus-scrub" className="scrub" type="range" min={0} max={span} step={0.05} value={now}
               onChange={(e) => { setPlaying(false); setNow(+e.target.value); }} />
        <Diagram channels={chans} highlight={pick} onPick={setPick} edgeState={edgeState} active={active}
                 label="The six agents and the bus channels between them, replaying the recorded bus log">
          {dots}
        </Diagram>
        <div className="chips" style={{ marginTop: 8 }}>
          <Chip kind="accent">● delivered into a queue</Chip>
          <Chip kind="bad">✕ refused: the queue was full</Chip>
          <span className="muted" style={{ fontSize: 14 }}>Numbers on an edge: messages so far · ✕ refused so far. Click an agent.</span>
        </div>
        {reducedMotion() && <p className="source">Reduced motion is on: the replay does not start by itself; drag the slider to move through it.</p>}
        <p className="source">
          {b.n.toLocaleString()} stored bus_log rows, replayed on the run's {run?.playback_mode === "stepped"
            ? "processing clock: in a stepped replay perception waits for each frame, so this is not camera time"
            : "clock"} ({b.clock}).
          {refusedTotal ? ` ${refusedTotal} publishes were refused.` : " No publish was refused."}
          {Object.keys(b.left_out).length > 0 && ` Not drawn: ${Object.entries(b.left_out).map(([k, v]) => `${k} (${v})`).join(", ")}.`}
          {" "}Queue depth over time is not stored in the bus log, so it is not drawn. Source: {how.topology.source}, bus_log.
        </p>
      </div>

      {pick && <AgentCard agent={pick} chans={chans} total={total} sample={sample.data} file={how.topology.agents.find((a) => a.agent === pick)?.file} />}
    </div>
  );
}

function AgentCard({ agent, chans, total, sample, file }: {
  agent: string; chans: HowChannel[]; total: (k: string) => [number, number]; sample: TourHop[] | undefined; file?: string;
}) {
  const ins = chans.filter((c) => c.to.includes(agent));
  const outs = chans.filter((c) => c.from === agent);
  const hop = sample?.find((h) => h.agent === agent && outs.some((c) => c.message_type === h.message_type)) ?? null;
  const row = (c: HowChannel, to: string) => {
    const [ok, no] = total(edgeKey(c.name, to));
    return (
    <div className="kv" key={c.name + to}>
      <span><span className="mono">{c.name}</span> → {AGENT_LABEL[to] ?? to} <span className="faint">({c.message_type})</span></span>
      <b>{ok} delivered{no ? <span style={{ color: "var(--alert)" }}> · {no} refused</span> : null} · cap {c.capacity} · {c.policy.replace(/_/g, " ")}</b>
    </div>
  ); };
  return (
    <div className="grid g2" data-reveal>
      <div className="card">
        <h2>{AGENT_LABEL[agent]}</h2>
        <h3 style={{ fontWeight: 500 }}>{JOB[agent]}</h3>
        <p className="muted" style={{ marginTop: 0 }}>File: <span className="mono">{file}</span></p>
        <div className="section-title" style={{ fontSize: 11, marginTop: 14 }}>IN</div>
        {ins.length ? ins.map((c) => row(c, agent)) : <p className="muted">Reads the camera frames (the frames channel is outside the six agents).</p>}
        <div className="section-title" style={{ fontSize: 11, marginTop: 14 }}>OUT</div>
        {outs.length ? outs.flatMap((c) => c.to.map((to) => row(c, to))) : <p className="muted">Publishes nothing on the bus: it writes rows to SQLite.</p>}
        {[...ins, ...outs].filter((c) => c.note).map((c) => <p key={c.name} className="source"><span className="mono">{c.name}</span>: {c.note}</p>)}
      </div>
      <div className="card">
        <h2>A REAL MESSAGE IT SENT</h2>
        {!sample ? <Loading /> : !hop
          ? <p className="muted">{outs.length ? <NM text="no stored copy for the traced event" /> : "Memory sends no message; what it writes is every row the other screens show."}</p>
          : <>
            <p className="muted" style={{ marginTop: 0 }}>Hop {hop.hop} of the traced event, <b>{hop.message_type}</b>, as stored in <span className="mono">{hop.table ?? "nowhere"}</span>.
              {hop.note ? ` ${hop.note}` : ""}</p>
            <pre className="code">{JSON.stringify(hop.message, null, 2)}</pre>
          </>}
      </div>
    </div>
  );
}
