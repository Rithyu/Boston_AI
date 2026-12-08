// Chapter 10 · Follow one event: a guided tour of one stored trace. Each step highlights its agent and the channel the
// message arrived on, shows the time since the previous hop (perf_counter, trace_hops) and the stored message behind
// it. The default event is the earliest zone entry among the longest traces; any traced event can be picked.
import { useLayoutEffect, useRef, useState } from "react";
import { useNavigate } from "react-router";
import gsap from "gsap";
import { useApi, type EventDetail, type How, type TourHop } from "../lib/api";
import { cam, typeName } from "../lib/format";
import { reducedMotion } from "../lib/motion";
import { useRun } from "../lib/run";
import { Chip, Empty, ErrorPanel, Loading, Thumb, Val, Verdict } from "../components/ui";
import { AGENT_LABEL, Diagram, edgeKey, edgeLine, JOB, POS } from "./Diagram";

export default function Follow({ how }: { how: How }) {
  const { api, run } = useRun();
  const nav = useNavigate();
  const [pick, setPick] = useState<string | null>(null);
  const id = pick ?? how.tour.default;
  const hops = useApi<TourHop[]>(id ? api(`/how/tour/${id}`) : null);
  const detail = useApi<EventDetail>(id ? api(`/events/${id}`) : null);
  const [step, setStep] = useState(0);
  const pulse = useRef<SVGCircleElement>(null);
  const chans = how.topology.channels;

  const list = hops.data ?? [];
  const h = list[Math.min(step, Math.max(0, list.length - 1))];
  // How the event reached this hop's agent. If a channel carries the hop's message type into the agent, the agent
  // received that message (Memory recording a candidate). Otherwise the agent produced it (the Reasoner's result), and
  // the event arrived on a channel from the most recent earlier hop's agent (the Router's request).
  const received = h ? chans.find((c) => c.message_type === h.message_type && c.to.includes(h.agent)) : undefined;
  const earlier = h ? list.slice(0, list.indexOf(h)).map((x) => x.agent).reverse() : [];
  const inbound = received ?? (h ? earlier.map((a) => chans.find((c) => c.from === a && c.to.includes(h.agent))).find(Boolean) : undefined);
  const focus = inbound && h ? edgeKey(inbound.name, h.agent) : null;

  useLayoutEffect(() => {
    const el = pulse.current;
    if (!el || !inbound || !h || reducedMotion()) return;
    const [x1, y1, x2, y2] = edgeLine(inbound, h.agent);
    const tw = gsap.fromTo(el, { attr: { cx: x1, cy: y1 }, autoAlpha: 1 }, { attr: { cx: x2, cy: y2 }, duration: 0.6, ease: "power2.inOut" });
    return () => { tw.kill(); };
  }, [step, id, inbound, h]);

  if (!how.tour.events.length) return <Empty title="NO TRACE">This run stored no event trace to follow.</Empty>;
  const choice = how.tour.events.find((e) => e.event_id === id);
  const total = list.reduce((s, x) => s + (x.ms_since_prev ?? 0), 0);
  const ev = detail.data;
  const frame = ev?.evidence.find((e) => e.frame_index !== null);
  const endXY = inbound && h ? edgeLine(inbound, h.agent).slice(2) : h ? (POS[h.agent] ?? [0, 0]) : [0, 0];

  return (
    <div className="grid" style={{ gap: 18 }}>
      <div className="card" data-reveal>
        <div className="headline">
          <div>
            <h2 style={{ margin: 0 }}>{choice ? `${typeName(choice.type)} · ${cam(choice.camera)} · ${choice.t_start.toFixed(1)} s` : "Traced event"}</h2>
            <div className="chips" style={{ marginTop: 10 }}>
              {choice?.zone && <Chip kind="mono">zone {choice.zone}</Chip>}
              {choice?.tracks.map((t) => <Chip key={t} kind="mono">{t}</Chip>)}
              <Verdict v={choice?.verdict} />
              {choice && (choice.answer_key.length
                ? <Chip kind="accent" title={`${how.key_file}: same type, camera and zone, overlapping time. Not the scoring rule (temporal IoU, on the Scoreboard).`}>
                    overlaps answer-key {choice.answer_key.join(", ")}</Chip>
                : <Chip title={`No event of the same type, camera and zone overlaps it in ${how.key_file}`}>not in the answer key</Chip>)}
            </div>
          </div>
          <label><span className="sr-only">Event to follow</span>
            <select className="btn" value={id ?? ""} onChange={(e) => { setPick(e.target.value); setStep(0); }} style={{ fontFamily: "var(--mono)", maxWidth: 440 }}>
              {how.tour.events.map((e) => (
                <option key={e.event_id} value={e.event_id}>{e.t_start.toFixed(1)} s · {cam(e.camera)} · {typeName(e.type)} · {e.hops} hops</option>))}
            </select></label>
        </div>

        {hops.error ? <ErrorPanel error={hops.error} /> : !hops.data ? <Loading /> : <>
          <div className="steps" role="tablist" aria-label="Hops">
            {list.map((x, i) => (
              <button key={x.hop} role="tab" aria-selected={i === step} onClick={() => setStep(i)}>
                <span className="n">{x.hop}</span>{AGENT_LABEL[x.agent] ?? x.agent}</button>))}
          </div>
          <Diagram channels={chans} highlight={h?.agent} focusEdge={focus}
                   label={`Hop ${h?.hop}: ${h?.agent} ${h?.action}`}>
            <circle ref={pulse} className="dg-pulse" r={8} cx={endXY[0]} cy={endXY[1]} style={{ visibility: inbound ? "visible" : "hidden" }} />
          </Diagram>
          <div className="headline" style={{ marginTop: 8 }}>
            <button className="btn" onClick={() => setStep((s) => Math.max(0, s - 1))} disabled={step === 0}>◀ Previous hop</button>
            <span className="muted">Hop {h?.hop} of {list.length - 1} · end to end <Val v={list.length > 1 ? total : null} unit="ms" digits={1} /></span>
            <button className="btn-arcade" onClick={() => setStep((s) => Math.min(list.length - 1, s + 1))} disabled={step >= list.length - 1}>NEXT HOP ▶</button>
          </div>
        </>}
      </div>

      {h && <div className="split">
        <div className="card" data-reveal>
          <div className="headline">
            <h2 style={{ margin: 0 }}>{h.hop}. {AGENT_LABEL[h.agent] ?? h.agent} · {h.action}</h2>
            <span className="mono">{h.ms_since_prev === null ? <Chip>start of the trace</Chip> : <>+<Val v={h.ms_since_prev} unit="ms" digits={h.ms_since_prev < 10 ? 2 : 0} /></>}</span>
          </div>
          <p style={{ marginTop: 0 }}>{JOB[h.agent]}.{" "}
            {h.ms_since_prev === null ? <>The trace starts with the <b>{h.message_type}</b> it published.</>
              : received ? <>It received the <b>{h.message_type}</b> on <span className="mono">{received.name}</span> (capacity {received.capacity}, {received.policy.replace(/_/g, " ")}).</>
              : <>It took the event from <span className="mono">{inbound?.name ?? "no drawn channel"}</span>{inbound ? ` (capacity ${inbound.capacity}, ${inbound.policy.replace(/_/g, " ")})` : ""} and
                  produced the <b>{h.message_type}</b>.</>}</p>
          {h.agent === "reasoner" && <p className="muted">This hop's time includes the wait in the Reasoner's queue, not only the model call.</p>}
          <p className="muted" style={{ marginBottom: 6 }}>The message, as stored in <span className="mono">{h.table ?? "no table"}</span>.{h.note ? ` ${h.note}` : ""}</p>
          {h.message ? <pre className="code">{JSON.stringify(h.message, null, 2)}</pre> : null}
        </div>
        <div className="card" data-reveal>
          <h2>The frame</h2>
          {ev && frame ? <Thumb camera={frame.camera_id} frame={frame.frame_index} have={run?.frames[frame.camera_id]}
                                label={`${cam(frame.camera_id)} · frame ${frame.frame_index}`} /> : detail.error ? <ErrorPanel error={detail.error} /> : <Loading />}
          {choice && <div className="actions" style={{ marginTop: 14, display: "flex", gap: 10, flexWrap: "wrap" }}>
            <button className="btn-arcade" onClick={() => nav(`/?t=${choice.t_start.toFixed(1)}&follow=${choice.tracks.join(",")}`)}>▶ PLAY IN FLOOR</button>
            <button className="btn" onClick={() => nav(`/events/${choice.event_id}`)}>Event details ▸</button>
          </div>}
          <p className="source">Times: perf_counter between hops (trace_hops.ms_since_prev). Messages: events, message_json,
            track_observations and the routing log of this run. Files: infrastructure/orchestrator.py (Tracer), {how.topology.agents.find((a) => a.agent === h.agent)?.file}.</p>
        </div>
      </div>}
    </div>
  );
}
