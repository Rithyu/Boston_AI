// INCIDENTS: events on different cameras joined into one story. Identity across cameras is always TENTATIVE.
import { useRef, useState } from "react";
import { Link, useNavigate } from "react-router";
import { useApi, type EventRow, type Incident } from "../lib/api";
import { cam, outcome, typeName, VERDICT_COLOR } from "../lib/format";
import { useReveal } from "../lib/motion";
import { useRun } from "../lib/run";
import { Legend, Swimlane } from "../charts/charts";
import { Chip, Empty, ErrorPanel, Hero, Loading, Source, Tabs, Tentative, Thumb } from "../components/ui";

export const subject = (inc: Incident) => inc.rationale.split(":")[0];

export function IncidentPath({ inc }: { inc: Incident }) {
  return (
    <div className="path">
      {inc.events.map((e, i) => (
        <span key={e.event_id} style={{ display: "contents" }}>
          {i > 0 && <span className="arrow" aria-label="then">⇢</span>}
          <span>{cam(e.camera)} <span className="faint">{typeName(e.type)} {e.t_start.toFixed(1)} s</span></span>
        </span>
      ))}
    </div>
  );
}

export default function Incidents() {
  const { run, api } = useRun();
  const incidents = useApi<Incident[]>(api("/incidents"));
  const events = useApi<EventRow[]>(api("/events"));
  const [tab, setTab] = useState<"incidents" | "events">("incidents");
  const nav = useNavigate();
  const ref = useRef<HTMLDivElement>(null);
  useReveal(ref, `${tab}${incidents.data?.length}`);
  if (!run) return null;
  const span = Math.max(...Object.values(run.frames), 1) / run.fps;

  return (
    <div ref={ref}>
      <Hero title="Cross-camera incidents">
        An incident joins a departure on one camera to an arrival on another by timing and ground position. The link is
        tentative: there is no appearance re-identification, so it never claims it is the same person or object.
      </Hero>
      <Tabs label="Incidents view" value={tab} onChange={setTab}
            tabs={[{ id: "incidents", label: `Incidents · ${incidents.data?.length ?? "…"}` }, { id: "events", label: `All events · ${events.data?.length ?? "…"}` }]} />

      {tab === "incidents" && (incidents.error ? <ErrorPanel error={incidents.error} />
        : !incidents.data ? <Loading />
        : incidents.data.length === 0 ? <Empty title="No incident">This run joined no events across cameras.</Empty>
        : <div className="masonry">
          {incidents.data.map((inc) => {
            const first = inc.events[0];
            return (
              <Link key={inc.incident_id} to={`/incidents/${inc.incident_id}`} className="card link" data-reveal>
                {first && <Thumb camera={first.camera} frame={Math.round(first.t_start * run.fps)} have={run.frames[first.camera]}
                                 label={`${cam(first.camera)} · ${first.t_start.toFixed(1)} s`} />}
                <h3 style={{ textTransform: "capitalize" }}>{subject(inc)}</h3>
                <IncidentPath inc={inc} />
                <div className="chips mt-4">
                  <Tentative />
                  <Chip kind="mono">{inc.events.length} events</Chip>
                  <Chip kind="mono">{inc.cameras.length} cameras</Chip>
                  {(inc.global_ids ?? []).map((g) => <Chip key={g} kind="tentative" title="Floor-plane track (D-066): identity tentative, no appearance re-identification">{g}</Chip>)}
                </div>
              </Link>
            );
          })}
        </div>)}

      {tab === "events" && (events.error ? <ErrorPanel error={events.error} />
        : !events.data ? <Loading />
        : <div className="card" data-reveal>
          <h2>Every event, per camera, over scene time</h2>
          <Legend items={Object.entries(VERDICT_COLOR).map(([label, color]) => ({ label, color }))} />
          <Swimlane events={events.data} lanes={run.cameras} span={span} color={(e) => VERDICT_COLOR[outcome(e)]}
                    onPick={(e) => nav(`/events/${e.event_id}`)} />
          <Source summary={<>Shape: ▲ appearance · ▼ disappearance · ■ zone entry · □ zone exit · ● stationary. Click a mark for its details.</>}>
            <p>Events of run <span className="mono">{run.run_id}</span> from the <span className="mono">events</span> table,
              coloured by what happened to each: the verifier's verdict, sent but no verdict, or never sent to a model
              (the Router's reason is on the event's page).</p>
          </Source>
        </div>)}
    </div>
  );
}
