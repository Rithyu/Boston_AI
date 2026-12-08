// Chapter 5 · Triage: where every candidate of the run went. A small flow chart from the stored routing decisions
// (first decision per event, then what happened to each one sent), the sends against the answers over wall time,
// and the per-priority table from the run's routing log. Counts only.
import { useMemo } from "react";
import type { How } from "../lib/api";
import { Legend, StepLines, useWidth } from "../charts/charts";
import { Chip, Empty } from "../components/ui";


const WORDS: Record<string, string> = {
  sent_local: "sent to the local model", sent_cloud: "sent to the cloud model",
  low_track_quality: "skipped: track too uncertain", coalesced: "skipped: same track just asked about",
  stale: "skipped: too old to matter", no_backend: "skipped: no model available", no_decision: "no decision stored",
  answered: "answered", reasoner_saturated: "refused: the model's queue was full",
  evicted_lowest_priority: "pushed out by a more urgent request", failed: "the call failed", no_answer_stored: "no answer stored",
  reasoning_unavailable: "the model was unavailable",
};
const word = (k: string) => WORDS[k] ?? k.replace(/_/g, " ");
const COLOR = (k: string) => k === "answered" || k === "verified" ? "var(--verified)" : k.startsWith("sent_") ? "var(--series-1)"
  : k === "reasoner_saturated" || k === "evicted_lowest_priority" || k === "failed" ? "var(--alert)" : "var(--faint)";

interface Seg { key: string; n: number; color: string; parent?: string }

function Flow({ t }: { t: How["triage"] }) {
  const [box, W] = useWidth();
  const cols: Seg[][] = useMemo(() => {
    const first = Object.entries(t.first).sort((a, b) => (a[0].startsWith("sent_") ? -1 : 0) - (b[0].startsWith("sent_") ? -1 : 0) || b[1] - a[1]);
    const after = Object.entries(t.after_send).sort((a, b) => (a[0] === "answered" ? -1 : 0) - (b[0] === "answered" ? -1 : 0) || b[1] - a[1]);
    const sentKey = first.find(([k]) => k.startsWith("sent_"))?.[0];
    return [
      [{ key: "candidates", n: t.candidates, color: "var(--series-4)" }],
      first.map(([k, n]) => ({ key: k, n, color: COLOR(k), parent: "candidates" })),
      after.map(([k, n]) => ({ key: k, n, color: COLOR(k), parent: sentKey })),
      t.verified ? [{ key: "verified", n: t.verified, color: "var(--verified)", parent: "answered" }] : [],
    ];
  }, [t]);
  const H = 420, top = 30, gap = 14, bw = 22;
  const colX = (i: number) => 24 + i * ((W - 260) / 3);
  const scale = (H - top - 20 - gap * 4) / Math.max(1, t.candidates);
  const layout = new Map<string, { x: number; y: number; h: number; used: number }>();
  cols.forEach((col, i) => {
    let y = top;
    for (const s of col) {
      const p = s.parent ? layout.get(s.parent) : undefined;
      if (p && i > 0 && y < p.y) y = p.y; // children start level with their parent
      layout.set(s.key, { x: colX(i), y, h: Math.max(3, s.n * scale), used: 0 });
      y += Math.max(3, s.n * scale) + gap;
    }
  });
  const bands = cols.flatMap((col) => col.filter((s) => s.parent && layout.has(s.parent)).map((s) => {
    const p = layout.get(s.parent!)!, c = layout.get(s.key)!;
    const h = Math.max(3, s.n * scale), y0 = p.y + p.used;
    p.used += h;
    const x0 = p.x + bw, x1 = c.x, mx = (x0 + x1) / 2;
    return <path key={s.key} d={`M${x0},${y0} C${mx},${y0} ${mx},${c.y} ${x1},${c.y} L${x1},${c.y + h} C${mx},${c.y + h} ${mx},${y0 + h} ${x0},${y0 + h} Z`}
                 fill={s.color} opacity={0.22} />;
  }));
  return (
    <div ref={box}><svg className="chart" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Where every candidate went">
      {["every candidate", "router's first decision", "after it was sent", "verifier"].map((l, i) =>
        <text key={l} className="title" x={colX(i)} y={14}>{l}</text>)}
      {bands}
      {cols.flat().map((s) => {
        const L = layout.get(s.key)!;
        return (
          <g key={s.key}>
            <rect x={L.x} y={L.y} width={bw} height={L.h} rx={5} fill={s.color} />
            <text x={L.x + bw + 8} y={L.y + Math.min(L.h, 30) / 2 + 5} style={{ fill: "var(--text)", fontSize: 13 }}>
              <tspan style={{ fontFamily: "var(--mono)", fontWeight: 700 }}>{s.n}</tspan> {s.key === "candidates" ? "candidates" : s.key === "verified" ? "verified" : word(s.key)}
            </text>
          </g>
        );
      })}
    </svg></div>
  );
}

export default function Triage({ how }: { how: How }) {
  const t = how.triage;
  if (!t.candidates) return <Empty title="No candidates">This run stored no event candidates.</Empty>;
  const a = t.arrival;
  const lastSent = a.sent[a.sent.length - 1], lastAns = a.answered[a.answered.length - 1];
  return (
    <div className="grid gap-4">
      <div className="card" data-reveal>
        <div className="headline"><h2 className="m-0">Where every candidate went</h2><Chip kind="ok">MEASURED · {t.candidates} stored events</Chip></div>
        <Flow t={t} />
        <p className="source">First routing decision per event, then the later decision or answer for each one sent ({t.source}). The rules, in
          order, are in agents/router_agent.py: too old, too uncertain a track, the same track just asked about, then which backend. The thresholds
          are settings in config.py (router_*), not numbers chosen for this screen.</p>
      </div>
      <div className="grid g2">
        <div className="card" data-reveal>
          <h2>Sent against answered</h2>
          {lastSent ? <>
            <StepLines linear xLabel="wall s since the first send" yLabel="events, cumulative" series={[
              { name: "sent", color: "var(--series-1)", points: a.sent },
              { name: "answered", color: "var(--verified)", points: a.answered },
              { name: "refused or pushed out", color: "var(--alert)", points: a.dropped },
            ]} />
            <Legend items={[{ label: "sent to a model", color: "var(--series-1)" }, { label: "answered", color: "var(--verified)" }, { label: "refused or pushed out", color: "var(--alert)" }]} />
            <p className="muted">The Router had sent {lastSent[1]} by {lastSent[0].toFixed(1)} s; the model had answered {lastAns ? `${lastAns[1]} by ${lastAns[0].toFixed(1)} s` : "none"}.
              A queue that is full refuses the request instead of making the fast loop wait.</p>
          </> : <p className="muted">Nothing was sent to a model in this run.</p>}
          <p className="source">{a.clock}.</p>
        </div>
        <div className="card" data-reveal>
          <h2>By priority</h2>
          {t.priority.length ? <div className="table-wrap"><table className="t">
            <thead><tr><th>priority</th><th>sent</th><th>answered</th></tr></thead>
            <tbody>{t.priority.map((p) => (
              <tr key={p.priority}><td><Chip kind={p.priority <= 1 ? "p1" : p.priority <= 3 ? "p3" : "p5"}>P{p.priority}</Chip></td>
                <td className="num">{p.sent}</td><td className="num">{p.answered} of {p.sent}</td></tr>))}</tbody>
          </table></div> : <p className="muted">The run's routing log holds no sent request.</p>}
          <p className="muted">Lower number = more urgent. When the queue is full, the most urgent requests keep their place and the least
            urgent are refused or pushed out (the reasoning_requests channel's policy).</p>
          <p className="source">Distinct events per priority in the run's routing log (run_artifacts.routing_log).</p>
        </div>
      </div>
    </div>
  );
}
