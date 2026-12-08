// Chapter 8 · Across cameras: each camera tracks on its own, so a person walking from one view to another gets a new
// track id. The correlator links a departure on some cameras to an arrival on others when the walk between them is
// plausible, one-to-one. The link is always TENTATIVE: nothing compares how the people look.
import { useState } from "react";
import { Link } from "react-router";
import { useApi, type HowCorrelation, type MapData } from "../lib/api";
import { useRun } from "../lib/run";
import { SiteMap, useWidth } from "../charts/charts";
import { Chip, Empty, ErrorPanel, Loading, Tentative } from "../components/ui";

function TransitWindow({ c, pick, onPick }: { c: HowCorrelation; pick: string | null; onPick: (id: string) => void }) {
  const [box, W] = useWidth();
  const H = 340, m = { l: 56, r: 20, t: 22, b: 40 };
  const k = c.config;
  const pts = c.incidents.filter((i) => i.gap_s !== null && i.distance !== null);
  const gmax = Math.max(4, ...pts.map((p) => p.gap_s!)) * 1.15;
  const dmax = Math.max(k.speed_max_mps * gmax + k.slack_m, ...pts.map((p) => p.distance!)) * 1.05;
  const gmin = -k.window_s;
  const x = (g: number) => m.l + ((g - gmin) / (gmax - gmin)) * (W - m.l - m.r);
  const y = (d: number) => H - m.b - (d / dmax) * (H - m.t - m.b);
  // plausible: speed_min * gap - slack <= distance <= speed_max * max(gap, 0) + slack, and gap >= -window
  const N = 40, gs = Array.from({ length: N + 1 }, (_, i) => gmin + (i / N) * (gmax - gmin));
  const hi = gs.map((g) => [g, Math.min(dmax, k.speed_max_mps * Math.max(g, 0) + k.slack_m)]);
  const lo = gs.map((g) => [g, Math.max(0, k.speed_min_mps * g - k.slack_m)]).reverse();
  const band = [...hi, ...lo].map(([g, d]) => `${x(g)},${y(d)}`).join(" ");
  const xt = Array.from({ length: Math.floor(gmax / 2) + 2 }, (_, i) => i * 2 - 2).filter((v) => v >= gmin && v <= gmax);
  return (
    <div ref={box}><svg className="chart" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Transit window: gap against ground distance">
      <polygon points={band} fill="var(--verified)" fillOpacity={0.12} stroke="var(--verified)" strokeDasharray="6 6" />
      <line x1={x(0)} x2={x(0)} y1={m.t} y2={H - m.b} stroke="var(--line-strong)" />
      {xt.map((t) => <text key={t} x={x(t)} y={H - 18} textAnchor="middle">{t}</text>)}
      {[0, 0.25, 0.5, 0.75, 1].map((f) => <text key={f} x={m.l - 8} y={y(f * dmax) + 4} textAnchor="end">{(f * dmax).toFixed(0)}</text>)}
      <text className="title" x={m.l} y={12}>ground distance (calibration units)</text>
      <text className="title" x={W - m.r} y={H - 2} textAnchor="end">gap: arrival minus departure, s</text>
      {pts.map((p) => (
        <g key={p.incident_id} onClick={() => onPick(p.incident_id)} style={{ cursor: "pointer" }} role="button" tabIndex={0}
           aria-label={`incident: gap ${p.gap_s} s, distance ${p.distance}`} onKeyDown={(e) => e.key === "Enter" && onPick(p.incident_id)}>
          <circle cx={x(p.gap_s!)} cy={y(p.distance!)} r={pick === p.incident_id ? 10 : 7} fill="var(--tentative)" stroke={pick === p.incident_id ? "var(--text)" : "var(--surface)"} strokeWidth={2} />
        </g>))}
    </svg></div>
  );
}

export default function Across() {
  const { api } = useRun();
  const map = useApi<MapData>(api("/map"));
  const corr = useApi<HowCorrelation>(api("/how/correlation"));
  const [pick, setPick] = useState<string | null>(null);
  if (map.error || corr.error) return <ErrorPanel error={(map.error ?? corr.error)!} />;
  if (!map.data || !corr.data) return <Loading />;
  const c = corr.data, k = c.config;
  const sel = c.incidents.find((i) => i.incident_id === pick) ?? c.incidents[0];

  return (
    <div className="grid gap-4">
      <div className="split">
        <div className="card" data-reveal>
          <div className="headline"><h2 className="m-0">The site, from above</h2><Tentative /></div>
          <SiteMap data={map.data} />
          <p className="source">Cameras and headings from {map.data.source}; dots are tracks projected to the floor through each camera's homography
            (every {map.data.every_n_frames}th frame); the dashed outline is floor at least two cameras see; amber dashed lines are the stored incidents.</p>
        </div>
        <div className="card" data-reveal>
          <h2>How a link is made</h2>
          <ol className="answer-list" style={{ listStyle: "none" }}>
            <li><b>1 · Group.</b> Disappearances (and, apart, appearances) of the same class on cameras that see a common patch of floor, within {k.window_s} s
              and {k.group_m} units of each other, count as one departure (or one arrival).</li>
            <li><b>2 · Check the walk.</b> An arrival can follow a departure if the distance fits a walk between {k.speed_min_mps} and {k.speed_max_mps} units/s
              over the gap, give or take {k.slack_m} units for projection error: the green band on the right.</li>
            <li><b>3 · One-to-one.</b> Each departure gets at most one arrival, picked so the walks are closest to {k.speed_nominal_mps} units/s overall, so
              links cannot chain.</li>
          </ol>
          <p className="muted"><b>Why tentative:</b> the system never compares how two tracks look. A plausible walk between two views is evidence, not
            identity, so every link says TENTATIVE.</p>
          <p className="source">Settings: {c.source} (defaults; none set against the answer key, D-045). The labelled hand-off is a diagnosed 0/1 (D-050):
            see <Link className="linkish" to="/scoreboard">Scoreboard → Accuracy</Link>.</p>
        </div>
      </div>
      <div className="split">
        <div className="card" data-reveal>
          <h2>The transit window, and this run's links</h2>
          {c.incidents.length === 0 ? <Empty title="No links">No incident is stored for this run.</Empty> : <TransitWindow c={c} pick={sel?.incident_id ?? null} onPick={setPick} />}
          <p className="source">Band: computed from the settings above. Dots: each stored incident's gap and ground distance, read from its stored
            rationale. Click one.</p>
        </div>
        <div className="card" data-reveal>
          <h2>Link</h2>
          {sel ? <>
            <div className="chips mb-3"><Tentative />
              <Chip kind="mono">gap {sel.gap_s ?? "?"} s · distance {sel.distance ?? "?"}</Chip></div>
            <p className="mt-0">{sel.rationale}</p>
            <Link className="btn" to={`/incidents/${sel.incident_id}`}>Open the incident ▸</Link>
          </> : <p className="muted">No incident is stored for this run.</p>}
        </div>
      </div>
    </div>
  );
}
