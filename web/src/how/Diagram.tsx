// The six agents and the bus channels between them, drawn from the channel table the API reads out of
// infrastructure/event_bus.CHANNELS (so the picture cannot drift from the code). Used by chapter 2 (replay of the
// recorded bus log) and chapter 10 (one event, hop by hop). Fast loop on the left, slow loop on the right, Memory as
// the floor every agent writes to.
import type { ReactNode } from "react";
import type { HowChannel } from "../lib/api";

export const VB = { w: 1240, h: 500 };
const NODE = { w: 178, h: 92 };
const ROW_Y = 150;
const MEM = { x: 40, y: 388, w: 1160, h: 76 };
export const POS: Record<string, [number, number]> = {
  perception: [120, ROW_Y], trigger: [370, ROW_Y], router: [640, ROW_Y], reasoner: [890, ROW_Y], verifier: [1120, ROW_Y],
};
export const BOUNDARY_X = 505;

export const AGENT_LABEL: Record<string, string> = {
  perception: "PERCEPTION", trigger: "TRIGGER", router: "ROUTER", reasoner: "REASONER", verifier: "VERIFIER", memory: "MEMORY",
};
export const JOB: Record<string, string> = {
  perception: "frames → YOLO11n → ByteTrack → SceneState",
  trigger: "SceneState → event candidates (rules)",
  router: "candidates → send to a model, or skip with a reason",
  reasoner: "keyframes → VLM → claims",
  verifier: "claims ↔ recorded tracks → verdicts",
  memory: "every message → SQLite",
};

export const edgeKey = (channel: string, to: string) => `${channel}→${to}`;

/** Straight segment of a channel edge: horizontal between neighbours on the row, vertical down into Memory. */
export function edgeLine(c: HowChannel, to: string): [number, number, number, number] {
  const [sx, sy] = POS[c.from];
  if (to === "memory") {
    const off = c.from === "perception" || c.from === "trigger" ? (c.name.startsWith("scene") ? -30 : 30) : 0;
    return [sx + off, sy + NODE.h / 2, sx + off, MEM.y];
  }
  const [tx] = POS[to];
  return [sx + NODE.w / 2, sy, tx - NODE.w / 2, sy];
}

export interface EdgeState { delivered: number; refused: number }

export function Diagram({ channels, highlight, focusEdge, edgeState, active, onPick, children, label }: {
  channels: HowChannel[];
  highlight?: string | null;          // agent drawn as selected
  focusEdge?: string | null;          // edgeKey drawn bright
  edgeState?: Record<string, EdgeState>;
  active?: Record<string, boolean>;   // agent published within the last instant
  onPick?: (agent: string) => void;
  children?: ReactNode;               // moving dots, drawn above the edges
  label: string;
}) {
  const edges = channels.flatMap((c) => c.to.map((to) => ({ c, to, key: edgeKey(c.name, to) })));
  const node = (agent: string) => {
    const [x, y] = POS[agent];
    const sel = highlight === agent;
    return (
      <g key={agent} className={`dg-node ${sel ? "sel" : ""} ${active?.[agent] ? "busy" : ""}`} transform={`translate(${x - NODE.w / 2},${y - NODE.h / 2})`}
         onClick={onPick ? () => onPick(agent) : undefined} role={onPick ? "button" : undefined} tabIndex={onPick ? 0 : undefined}
         aria-label={onPick ? `${AGENT_LABEL[agent]}: show its job, inputs and outputs` : undefined}
         onKeyDown={onPick ? (e) => (e.key === "Enter" || e.key === " ") && onPick(agent) : undefined}>
        <rect width={NODE.w} height={NODE.h} rx={18} />
        <text className="dg-name" x={NODE.w / 2} y={38} textAnchor="middle">{AGENT_LABEL[agent]}</text>
        <text className="dg-job" x={NODE.w / 2} y={64} textAnchor="middle">{agent === "perception" || agent === "trigger" ? "fast loop" : "slow loop"}</text>
      </g>
    );
  };
  return (
    <svg className="diagram" viewBox={`0 0 ${VB.w} ${VB.h}`} role="img" aria-label={label}>
      <text className="dg-loop" x={40} y={44}>Fast loop · keeps up with the cameras</text>
      <text className="dg-loop" x={BOUNDARY_X + 24} y={44}>Slow loop · works through what the router sends</text>
      <line className="dg-boundary" x1={BOUNDARY_X} x2={BOUNDARY_X} y1={60} y2={MEM.y - 14} />
      {edges.map(({ c, to, key }) => {
        const [x1, y1, x2, y2] = edgeLine(c, to);
        const st = edgeState?.[key];
        const vertical = x1 === x2;
        return (
          <g key={key} className={`dg-edge ${focusEdge === key ? "focus" : ""}`}>
            <line x1={x1} y1={y1} x2={x2} y2={y2} markerEnd="url(#dg-arrow)" />
            {st && (vertical
              ? <text className="dg-count" x={x1 + 8} y={(y1 + y2) / 2 + 4}>{st.delivered}{st.refused ? <tspan className="dg-refused"> ✕{st.refused}</tspan> : null}</text>
              : <text className="dg-count" x={(x1 + x2) / 2} y={y1 - 12} textAnchor="middle">{st.delivered}{st.refused ? <tspan className="dg-refused"> ✕{st.refused}</tspan> : null}</text>)}
          </g>
        );
      })}
      <defs>
        <marker id="dg-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M0,0 L10,5 L0,10 z" fill="var(--line-strong)" />
        </marker>
      </defs>
      {Object.keys(POS).map(node)}
      <g className={`dg-node mem ${highlight === "memory" ? "sel" : ""} ${active?.memory ? "busy" : ""}`}
         onClick={onPick ? () => onPick("memory") : undefined} role={onPick ? "button" : undefined} tabIndex={onPick ? 0 : undefined}
         aria-label={onPick ? "MEMORY: show its job and inputs" : undefined}
         onKeyDown={onPick ? (e) => (e.key === "Enter" || e.key === " ") && onPick("memory") : undefined}>
        <rect x={MEM.x} y={MEM.y} width={MEM.w} height={MEM.h} rx={18} />
        <text className="dg-name" x={MEM.x + MEM.w / 2} y={MEM.y + 34} textAnchor="middle">Memory</text>
        <text className="dg-job" x={MEM.x + MEM.w / 2} y={MEM.y + 58} textAnchor="middle">every message → SQLite (the rows every other screen reads)</text>
      </g>
      {children}
    </svg>
  );
}
