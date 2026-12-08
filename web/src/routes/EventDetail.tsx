// One event: what fired it, its keyframes, the model's answer verbatim, the verifier's verdict per claim, and its
// route and trace. Nothing is summarised beyond the stored rows.
import { useRef, useState } from "react";
import { Link, useNavigate, useParams } from "react-router";
import { useApi, type EventDetail as Detail } from "../lib/api";
import { cam, typeName } from "../lib/format";
import { useReveal } from "../lib/motion";
import { useRun } from "../lib/run";
import { HBars } from "../charts/charts";
import { Chip, Empty, ErrorPanel, Hero, Loading, NM, Source, Tabs, Tentative, Thumb, Val, Verdict } from "../components/ui";

type Tab = "answer" | "verifier" | "route";

export default function EventDetail() {
  const { id } = useParams();
  const { run, api } = useRun();
  const d = useApi<Detail>(api(`/events/${id}`));
  const [tab, setTab] = useState<Tab>("answer");
  const nav = useNavigate();
  const ref = useRef<HTMLDivElement>(null);
  useReveal(ref, `${id}${!!d.data}`);
  if (!run) return null;
  if (d.error) return <ErrorPanel error={d.error} what="this event could not be loaded" />;
  if (!d.data) return <Loading />;
  const { event: e, reasoning, routing, hops, evidence } = d.data;
  const sent = e.route === "local" || e.route === "cloud";

  return (
    <div ref={ref}>
      <Hero eyebrow="Event" title={`${typeName(e.type)} · ${cam(e.camera)} · ${e.t_start.toFixed(1)}–${e.t_end.toFixed(1)} s`}
            actions={<>
              <button className="btn primary" onClick={() => nav(`/?t=${e.t_start.toFixed(1)}&follow=${e.tracks.join(",")}`)}>Play in floor view</button>
              {e.incident_id && <Link className="btn" to={`/incidents/${e.incident_id}`}>Open the incident</Link>}
            </>}>
        {e.reason}
      </Hero>

      <div className="chips mb-5" data-reveal>
        <Chip kind={`p${e.priority}` as "p1"}>P{e.priority}</Chip>
        {sent ? <Verdict v={e.verdict} /> : <Chip>not sent to a model</Chip>}
        <Chip kind="mono">rule {d.data.trigger_rule}</Chip>
        <Chip kind="mono">confidence {d.data.trigger_confidence === null ? "not recorded" : d.data.trigger_confidence.toFixed(2)}</Chip>
        <Chip kind="mono">route {e.route ?? "none"} · {e.reason_code ?? "no decision"}</Chip>
        {e.tracks.map((t) => <Chip key={t} kind="mono">{t}</Chip>)}
        {(e.global_ids ?? []).map((g) => <Chip key={g} kind="tentative" title="Floor-plane track (D-066): identity tentative, no appearance re-identification">{g}</Chip>)}
        {e.incident_id && <Tentative />}
      </div>

      <div className="grid g3 mb-5">
        {evidence.length === 0 ? <Empty title="No keyframe">No evidence frame is stored for this event.</Empty>
          : evidence.map((ev) => (
            <div key={ev.evidence_id} data-reveal>
              <Thumb camera={ev.camera_id} frame={ev.frame_index} have={run.frames[ev.camera_id]}
                     label={`${cam(ev.camera_id)} · ${ev.t_s === null ? "time not recorded" : `${ev.t_s.toFixed(1)} s`}`} />
            </div>
          ))}
      </div>

      <Tabs label="Event detail" value={tab} onChange={setTab} tabs={[
        { id: "answer", label: "Model answer" }, { id: "verifier", label: "Verifier" }, { id: "route", label: "Route & trace" }]} />

      {tab === "answer" && (reasoning.length === 0
        ? <Empty title="Not sent to a model">{routing.length ? routing[routing.length - 1].reason : "No routing decision is stored for this event."}</Empty>
        : reasoning.map((r, i) => (
          <div className="card mb-5" key={i} data-reveal>
            <div className="headline">
              <h2 className="m-0">{r.backend} · {r.model}</h2>
              <div className="chips"><span className="muted">{r.model.startsWith("recorded:") ? "replayed wait (recorded answer, no model called)" : "latency"}</span><Val v={r.latency_ms === null ? null : r.latency_ms / 1000} unit="s" digits={1} />
                <Chip>model says: {r.uncertainty}</Chip></div>
            </div>
            {r.error && <p style={{ color: "var(--alert)" }}>Error: <span className="mono">{r.error}</span></p>}
            {r.description && <p style={{ fontSize: 19 }}>{r.description}</p>}
            <Source summary="The answer exactly as the model returned it">
              <pre className="code">{r.raw_text || "(empty)"}</pre>
            </Source>
          </div>
        )))}

      {tab === "verifier" && (reasoning.length === 0 ? <Empty title="Nothing to verify">The event was not sent to a model, so there are no claims.</Empty>
        : reasoning.map((r, i) => (
          <div className="card" key={i} data-reveal>
            <div className="headline"><h2 className="m-0">Claims → verdict</h2><Verdict v={r.verdict} /></div>
            {r.claims.length === 0 ? <Empty title="No claim">The answer held no claim the verifier could check.</Empty>
              : <div className="rows">
                {r.claims.map((c, k) => (
                  <div key={k} className={`claim ${c.verdict ?? ""}`}>
                    <div className="chips mb-2">
                      <Chip kind="mono">{c.kind}</Chip>
                      {c.object_label && <Chip kind="mono">{c.object_label}{c.count !== null ? ` × ${c.count}` : ""}</Chip>}
                      <Verdict v={c.verdict} />
                    </div>
                    <div>{c.text}</div>
                    <div className="basis">{c.basis ?? "no basis recorded"}</div>
                  </div>
                ))}
              </div>}
            <p className="source">The verifier checks each claim against the recorded tracks. A class the detector does not have is
              "uncertain", never "unsupported": the absence of a track is not evidence.</p>
          </div>
        )))}

      {tab === "route" && (
        <div className="grid g2">
          <div className="card" data-reveal>
            <h2>Router decisions</h2>
            {routing.length === 0 ? <NM text="no routing decision stored" />
              : <div className="rows">{routing.map((r, i) => (
                <div key={i} className="claim">
                  <div className="chips mb-2"><Chip kind="accent">{r.route}</Chip><Chip kind="mono">{r.reason_code}</Chip>
                    {r.fallback_from && <Chip kind="warn">fallback from {r.fallback_from}</Chip>}</div>
                  <div className="muted">{r.reason}</div>
                </div>))}</div>}
            <p className="source">An event can get several decisions: a send that waits in a full queue may later be skipped or evicted.</p>
          </div>
          <div className="card" data-reveal>
            <h2>Trace · ms since the previous hop</h2>
            {hops.length === 0 ? <NM text="no trace stored for this event" /> : <>
              <HBars log unit=" ms" items={hops.filter((h) => h.ms_since_prev !== null).map((h) => ({
                label: `${h.hop}. ${h.agent} · ${h.action}`, value: h.ms_since_prev,
                color: h.agent === "reasoner" ? "var(--series-1)" : "var(--faint)" }))} />
              <p className="source">Hop 0: {hops[0].agent} · {hops[0].action} (start). Log scale. perf_counter time between hops; the
                Reasoner hop includes the wait in its queue, not only the model call.</p>
            </>}
          </div>
        </div>
      )}
    </div>
  );
}
