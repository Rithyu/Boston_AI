// Chapter 6 · Reasoner and Verifier: one real event that reached the model. The frames sent, what was asked (the
// system prompt and the question for this event type, as the code has them), the reply verbatim, the claims parsed
// out of it, and the Verifier's verdict on each claim against the recorded tracks. Nothing here is rewritten.
import { useState } from "react";
import { useApi, type EventDetail, type How, type HowReasoning } from "../lib/api";
import { cam, typeName } from "../lib/format";
import { useRun } from "../lib/run";
import { Chip, Empty, ErrorPanel, Loading, NM, Thumb, Val, Verdict } from "../components/ui";

export default function Reason({ how }: { how: How }) {
  const { api, run } = useRun();
  const setup = useApi<HowReasoning>(api("/how/reasoning"));
  const [pick, setPick] = useState<string | null>(null);
  const verified = setup.data?.verified_events ?? [];
  const id = pick ?? (how.tour.default && verified.includes(how.tour.default) ? how.tour.default : verified[0]) ?? null;
  const ev = useApi<EventDetail>(id ? api(`/events/${id}`) : null);
  const choices = how.tour.events.filter((e) => verified.includes(e.event_id));
  if (setup.error) return <ErrorPanel error={setup.error} />;
  if (!setup.data || !run) return <Loading />;
  if (!verified.length) return <Empty title="NO ANSWER">No event in this run reached a model and a Verifier.</Empty>;
  const s = setup.data, d = ev.data;
  const r = d?.reasoning.find((x) => !x.error) ?? d?.reasoning[0];

  return (
    <div className="grid" style={{ gap: 18 }}>
      <div className="card" data-reveal>
        <div className="headline">
          <h2 style={{ margin: 0 }}>{d ? `${typeName(d.event.type)} · ${cam(d.event.camera)} · ${d.event.t_start.toFixed(1)} s` : "Event"}</h2>
          <label><span className="sr-only">Event</span>
            <select className="btn" value={id ?? ""} onChange={(e) => setPick(e.target.value)} style={{ fontFamily: "var(--mono)", maxWidth: 440 }}>
              {(choices.length ? choices : verified.map((v) => ({ event_id: v, t_start: NaN, camera: "", type: v }))).map((e) => (
                <option key={e.event_id} value={e.event_id}>{Number.isNaN(e.t_start) ? e.event_id.slice(0, 8) : `${e.t_start.toFixed(1)} s · ${cam(e.camera)} · ${typeName(e.type)}`}</option>))}
            </select></label>
        </div>
        {ev.error ? <ErrorPanel error={ev.error} /> : !d || !r ? <Loading /> : <>
          <div className="steps-flow">
            <div className="flow-step">
              <div className="step-k">1 · FRAMES SENT</div>
              <div className="grid" style={{ gridTemplateColumns: `repeat(${Math.min(4, Math.max(1, r.evidence.length))}, minmax(0,1fr))`, gap: 10 }}>
                {r.evidence.map((e) => <Thumb key={e.evidence_id} camera={e.camera_id} frame={e.frame_index} have={run.frames[e.camera_id]}
                                              label={`${cam(e.camera_id)} · frame ${e.frame_index}`} />)}
              </div>
              <p className="muted">{r.evidence.length} frame{r.evidence.length === 1 ? "" : "s"}, long edge scaled to {s.image_long_edge_px ?? "?"} px
                (vlm_image_long_edge_px); the local model takes at most {s.max_frames ?? "?"} (vlm_local_max_images).</p>
            </div>
            <div className="flow-step">
              <div className="step-k">2 · WHAT WAS ASKED</div>
              <p className="muted" style={{ marginTop: 0 }}>System prompt ({s.json_mode ? "JSON mode" : s.json_mode === false ? "plain-text mode" : "mode not recorded"}):</p>
              {s.system_prompt ? <pre className="code" style={{ maxHeight: 180 }}>{s.system_prompt}</pre> : <NM text="mode not recorded" />}
              <p className="muted">Question for a {typeName(d.event.type)}:</p>
              <pre className="code" style={{ maxHeight: 120 }}>{s.questions[d.event.type] ?? "Describe what happens in these frames."}</pre>
              <p className="muted">Then "Known from tracking": facts from the tracks (labels, counts, times). <NM text="not stored per request" /></p>
            </div>
          </div>
          <div className="steps-flow">
            <div className="flow-step">
              <div className="step-k">3 · THE REPLY, VERBATIM</div>
              <div className="chips" style={{ marginBottom: 8 }}><Chip kind="mono">{r.backend}:{r.model}</Chip>
                <span className="mono">{r.model.startsWith("recorded:") ? "replayed wait" : "call"} <Val v={r.latency_ms === null ? null : r.latency_ms / 1000} unit="s" digits={1} /></span>
                <Chip>{r.uncertainty.replace(/_/g, " ")}</Chip>{r.error && <Chip kind="bad">{r.error}</Chip>}</div>
              <pre className="code">{r.raw_text}</pre>
            </div>
            <div className="flow-step">
              <div className="step-k">4 · CLAIMS → 5 · VERIFIER</div>
              <div className="chips" style={{ marginBottom: 10 }}>overall <Verdict v={r.verdict} /></div>
              {r.claims.length === 0 ? <p className="muted">The reply had no structured claims, so there was nothing for the Verifier to check.</p>
                : r.claims.map((c, i) => (
                  <div key={i} className={`claim ${c.verdict ?? ""}`}>
                    <div className="chips"><Chip kind={c.kind === "observation" ? "accent" : ""}>{c.kind}</Chip>
                      {c.object_label && <Chip kind="mono">{c.object_label}{c.count !== null ? ` × ${c.count}` : ""}</Chip>}
                      <Verdict v={c.verdict} /></div>
                    <p style={{ margin: "8px 0 4px" }}>{c.text}</p>
                    <div className="basis">{c.basis ?? "no basis stored"}</div>
                  </div>))}
            </div>
          </div>
          <p className="source">Observations (what the model says it sees) are kept apart from inferences (what it concludes). The Verifier checks each claim's camera,
            time, track, label and count against the tracks recorded in those frames, with no model call; an inference is checked the same way but is
            never more than uncertain. It never edits the reply. Files: agents/reasoner_agent.py,
            agents/verifier_agent.py. Rows: reasoning_results, verification_results.</p>
        </>}
      </div>
    </div>
  );
}
