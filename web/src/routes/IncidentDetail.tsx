// One incident as an ordered timeline. The dashed join between steps is the tentative hand-off.
import { useRef } from "react";
import { Link, useNavigate, useParams } from "react-router";
import { useApi, type Incident } from "../lib/api";
import { cam, typeName } from "../lib/format";
import { useReveal } from "../lib/motion";
import { useRun } from "../lib/run";
import { Chip, Empty, ErrorPanel, Hero, Loading, Source, Tentative, Thumb, Verdict } from "../components/ui";
import { subject } from "./Incidents";

export default function IncidentDetail() {
  const { id } = useParams();
  const { run, api } = useRun();
  const incidents = useApi<Incident[]>(api("/incidents"));
  const nav = useNavigate();
  const ref = useRef<HTMLDivElement>(null);
  useReveal(ref, id);
  if (!run) return null;
  if (incidents.error) return <ErrorPanel error={incidents.error} />;
  if (!incidents.data) return <Loading />;
  const inc = incidents.data.find((i) => i.incident_id === id);
  if (!inc) return <Empty title="No such incident">Incident <span className="mono">{id}</span> is not in run {run.run_id}. <Link className="linkish" to="/incidents">All incidents</Link></Empty>;
  const first = inc.events[0];
  const follow = [...new Set(inc.events.flatMap((e) => e.tracks))];

  return (
    <div ref={ref}>
      <Hero eyebrow="Incident" title={`${subject(inc)} · ${inc.cameras.map(cam).join(" → ")}`}
            actions={<>
              {first && <button className="btn primary" onClick={() => nav(`/?t=${first.t_start.toFixed(1)}&follow=${follow.join(",")}`)}>Play in floor view</button>}
              <Link className="btn" to="/incidents">All incidents</Link>
            </>}>
        {inc.rationale}
      </Hero>

      <div className="card" data-reveal>
        <div className="headline"><h2 className="m-0">Timeline</h2><Tentative /></div>
        {inc.global_ids && inc.global_ids.length > 0 && <p className="muted">Floor-plane tracks of these events: <span className="gids">{(inc.global_ids ?? []).map((g) => <Chip key={g} kind="tentative" title="Floor-plane track (D-066): identity tentative, no appearance re-identification">{g}</Chip>)}</span></p>}
        <div className="timeline">
          {inc.events.map((e, i) => (
            <div key={e.event_id}>
              {i > 0 && <div className="tl-gap">⇣ hand-off · identity TENTATIVE (timing and ground position only)</div>}
              <div className="tl-node">
                <Thumb camera={e.camera} frame={Math.round(e.t_start * run.fps)} have={run.frames[e.camera]} label={cam(e.camera)} />
                <div>
                  <h3 className="mb-2" style={{ textTransform: "capitalize" }}>{typeName(e.type)} · <span className="mono">{e.t_start.toFixed(1)}–{e.t_end.toFixed(1)} s</span></h3>
                  <p className="muted mb-3">{e.reason}</p>
                  <div className="chips">
                    <Chip kind={`p${e.priority}` as "p1"}>P{e.priority}</Chip>
                    {e.route === "local" || e.route === "cloud" ? <Verdict v={e.verdict} /> : <Chip>not sent · {e.reason_code}</Chip>}
                    {e.tracks.map((t) => <Chip key={t} kind="mono">{t}</Chip>)}
                    {(e.global_ids ?? []).map((g) => <Chip key={g} kind="tentative" title="Floor-plane track (D-066): identity tentative, no appearance re-identification">{g}</Chip>)}
                    <Link className="linkish" to={`/events/${e.event_id}`}>Event details</Link>
                  </div>
                </div>
              </div>
            </div>
          ))}
        </div>
        <Source summary={<>Incident <span className="mono">{inc.incident_id}</span> · same_object {String(inc.same_object)} · status {inc.identity_status}</>}>
          <p>From the <span className="mono">incidents</span> table of run <span className="mono">{run.run_id}</span>. The
            rationale is the correlator's own text. How hand-offs score against the answer key is on the
            Scoreboard (Accuracy), which scores the reference stepped CPU run, not this demo run.</p>
          <p className="mono">{inc.events.map((e) => e.event_id).join("\n")}</p>
        </Source>
      </div>
    </div>
  );
}
