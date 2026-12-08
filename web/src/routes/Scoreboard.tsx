// SCOREBOARD: what the measurements showed. Every figure is read from a report file on this machine; a figure a
// report does not hold reads "not measured". Counts, never percentages. Windows figures are not typed in (D-044).
import { useRef, useState } from "react";
import { useApi, type BenchRow, type LiveRow, type PerceptionRow, type Score, type TriageRun } from "../lib/api";
import { DEVICE_COLOR, stamp, typeName } from "../lib/format";
import { useReveal } from "../lib/motion";
import { Bars, BoxPlot, Legend } from "../charts/charts";
import { Chip, Empty, ErrorPanel, Hero, Loading, NM, Source, Tabs, Val } from "../components/ui";

type Tab = "findings" | "speed" | "accuracy";
const NO_DEVICE = "var(--faint)";
export const cfgLabel = (r: LiveRow) => (r.slow_loop === "stub" ? "stub (no model)" : `VLM ${r.local_model ?? "model not recorded"}`);
const devLabel = (d: string | null) => `detector on ${d ?? "device not recorded"}`;
export const WINDOWS = "Windows 11 (Ryzen 7735U): reports not on this machine, see DECISIONS D-044";

export default function Scoreboard() {
  const [tab, setTab] = useState<Tab>("findings");
  const perc = useApi<PerceptionRow[]>("/api/reports/perception");
  const live = useApi<LiveRow[]>("/api/reports/live");
  const bench = useApi<BenchRow[]>("/api/reports/bench");
  const triage = useApi<TriageRun[]>("/api/reports/triage");
  const score = useApi<Score | null>("/api/reports/score");
  const ref = useRef<HTMLDivElement>(null);
  useReveal(ref, tab);
  const err = perc.error ?? live.error ?? bench.error ?? triage.error ?? score.error;
  const ready = perc.data && live.data && bench.data && triage.data && score.data !== undefined;
  const conds = [...new Set([...(perc.data ?? []), ...(live.data ?? []), ...(bench.data ?? [])].map((r) => r.condition))].sort();
  const machines = [...new Set([...(perc.data ?? []), ...(live.data ?? []), ...(bench.data ?? [])].map((r) => r.machine).filter(Boolean))] as string[];

  return (
    <div ref={ref}>
      <Hero title="Scoreboard" eyebrow="Measured results">
        Every figure here is read from a report file on this machine, with the file named under it. Nothing is typed in;
        a figure a report does not hold reads "not measured".
      </Hero>
      <div className="chips mb-5">
        {machines.map((m) => <Chip key={m} kind="mono">machine: {m}</Chip>)}
        {conds.map((c) => <Chip key={c} kind={c.startsWith("controlled") ? "ok" : "warn"}>{c}</Chip>)}
        <NM text={WINDOWS} />
      </div>
      <Tabs label="Scoreboard" value={tab} onChange={setTab}
            tabs={[{ id: "findings", label: "Findings" }, { id: "speed", label: "Speed" }, { id: "accuracy", label: "Accuracy" }]} />
      {err ? <ErrorPanel error={err} what="the reports could not be read" /> : !ready ? <Loading what="Reading reports" />
        : tab === "findings" ? <Findings live={live.data!} triage={triage.data!} score={score.data!} />
        : tab === "speed" ? <Speed perc={perc.data!} live={live.data!} bench={bench.data!} />
        : <Accuracy score={score.data!} />}
    </div>
  );
}

function Finding({ n, title, ids, children }: { n: number; title: string; ids: string; children: React.ReactNode }) {
  return (
    <div className="card finding" data-reveal>
      <h3><span className="num">{n}</span>{title}<Chip kind="mono">{ids}</Chip></h3>
      {children}
    </div>
  );
}

export function latestPerConfig(rows: LiveRow[]) {
  const m = new Map<string, LiveRow>(); // files sort by timestamp: keep the newest per configuration
  for (const r of rows) m.set(`${r.slow_loop}|${r.local_model}|${r.device}`, r);
  return [...m.values()];
}

export function DroppedBars({ rows }: { rows: LiveRow[] }) {
  const cats = [...new Set(rows.map(cfgLabel))].sort((a, b) => Number(!a.startsWith("stub")) - Number(!b.startsWith("stub")) || a.localeCompare(b));
  const devs = [...new Set(rows.map((r) => r.device))];
  // The label comes from the reports: the cameras they list and the frames they decoded (a drop is a decoded frame
  // the detector had no time for). If the reports disagree, no single denominator is shown.
  const cams = new Set(rows.flatMap((r) => Object.keys(r.dropped_per_camera ?? {})));
  const decoded = [...new Set(rows.map((r) => r.decoded_total))];
  const yLabel = decoded.length === 1 && decoded[0] != null && cams.size
    ? `frames dropped (${cams.size} cameras, of ${decoded[0].toLocaleString("en-US")} decoded)`
    : "frames dropped (of each report's decoded frames)";
  return <>
    <Legend items={devs.map((d) => ({ label: devLabel(d), color: d ? DEVICE_COLOR[d] ?? NO_DEVICE : NO_DEVICE }))} />
    <Bars yLabel={yLabel} categories={cats} series={devs.map((d) => ({
      name: devLabel(d), color: d ? DEVICE_COLOR[d] ?? NO_DEVICE : NO_DEVICE,
      values: cats.map((c) => rows.filter((r) => r.device === d && cfgLabel(r) === c).at(-1)?.dropped_total ?? null),
    }))} />
  </>;
}

function Findings({ live, triage, score }: { live: LiveRow[]; triage: TriageRun[]; score: Score | null }) {
  const rows = latestPerConfig(live.filter((r) => r.device));
  return (
    <div className="grid g2">
      <Finding n={1} title="The detector and the local model compete; which device is better is not settled" ids="D-044 · D-056 · D-057">
        <p className="lede">Real video at 1× with YOLO and the slow loop running together, newest reading per configuration.
          Two uncontrolled sets of readings on this Mac disagree about which device drops fewer frames, and the first run
          after each model switch included a cold model load. The owner's controlled runs decide it; until then the config
          default (CPU) is unchanged.</p>
        {rows.length ? <DroppedBars rows={rows} /> : <NM text="no live report with a recorded device" />}
        <Source summary={<>{rows.length} report(s) · {[...new Set(rows.map((r) => r.condition))].join("; ")}</>}>
          <ul className="mono">{rows.map((r) => <li key={r.file}>{r.file}</li>)}</ul>
          <p>{WINDOWS}.</p>
        </Source>
      </Finding>

      <Finding n={2} title="Triage gives the urgent events the model's time" ids="D-040 · D-042 · D-047">
        <p className="lede">The Router cannot send every candidate to a model, so it ranks them: zone entries (P1) first,
          stationary objects (P3), then appearances and disappearances (P5). Per priority, events sent and how many got an answer.</p>
        {triage.length === 0 ? <NM text="no run with a routing log" /> : triage.map((t) => (
          <div key={t.file}>
            <Legend items={[{ label: "sent", color: "var(--line-strong)" }, { label: "answered", color: "var(--verified)" }]} />
            <Bars height={240} yLabel="events" categories={t.table.map((x) => `P${x.priority}`)}
                  series={[{ name: "sent", color: "var(--line-strong)", values: t.table.map((x) => x.sent) },
                           { name: "answered", color: "var(--verified)", values: t.table.map((x) => x.answered) }]} />
            <p className="source">{t.file} · {t.mode ?? "mode not recorded"} · {t.condition}</p>
          </div>
        ))}
      </Finding>

      <Finding n={3} title="Scored against the answer key, counts only" ids="D-015 · D-028 · D-036 · D-050">
        <p className="lede">Stepped mode against data/annotations/wh026.json. Zone entries are labelled exhaustively, so precision
          is stated for that type only; for the other types only how many labelled observations were found.</p>
        {!score ? <NM text="no score report" /> : <>
          <Legend items={[{ label: "labelled", color: "var(--line-strong)" }, { label: "found", color: "var(--series-1)" }]} />
          <Bars height={260} yLabel="labelled observations" categories={score.per_type.map((t) => typeName(t.type))}
                series={[{ name: "labelled", color: "var(--line-strong)", values: score.per_type.map((t) => t.observations_labelled) },
                         { name: "found", color: "var(--series-1)", values: score.per_type.map((t) => t.observations_matched) }]} />
          <p className="source">{score.file} (detector on CPU, the reference profile). Cross-camera hand-off:
            {score.incident_recall ? ` ${score.incident_recall[0]}/${score.incident_recall[1]}` : " not measured"} under the strict rule, diagnosed in D-050 (Accuracy tab).</p>
        </>}
      </Finding>

      <Finding n={4} title="Bugs found by measuring, each pinned by a test" ids="D-035 · D-053 · D-055 · D-057">
        <p className="lede">None of these failed a unit test before it was measured. Each was fixed only after a test showed it.</p>
        <div className="table-wrap"><table className="t"><thead><tr><th>found by</th><th>bug</th><th>D</th></tr></thead><tbody>
          {BUGS.map((b) => <tr key={b.test}><td>{b.by}</td><td>{b.bug}<div className="faint mono fs-xs">{b.test}</div></td><td className="mono">{b.d}</td></tr>)}
        </tbody></table></div>
      </Finding>
    </div>
  );
}

const BUGS = [
  { by: "track churn on the recorded run", bug: "a box of another class revived a person track", test: "test_detector_tracker.py::test_class_aware_keeps_classes_in_separate_tracks", d: "D-035" },
  { by: "qwen2.5vl benchmark", bug: "inferences written as bare strings dropped the whole answer", test: "test_reasoner.py::test_parse_answer_accepts_bare_strings_for_inferences_and_observations", d: "D-053" },
  { by: "qwen2.5vl pipeline run", bug: "the label \"null\" was taken as an object called null", test: "test_reasoner.py::test_parse_answer_reads_a_null_string_label_as_no_label", d: "D-053" },
  { by: "gemma3 benchmark", bug: "a count of \"multiple\" dropped the whole answer", test: "test_reasoner.py::test_parse_answer_keeps_an_observation_whose_count_is_not_a_number", d: "D-055" },
  { by: "gemma3 pipeline run", bug: "an aborted prediction marked Ollama as down, so the next event was skipped", test: "test_vlm_service.py::test_ollama_aborted_prediction_is_a_bad_answer_not_a_down_backend", d: "D-055" },
  { by: "building the dashboard", bug: "live reports did not record the detector device (--device mps was stored as the config default, cpu)", test: "test_live_run.py::test_detector_profile_records_the_device_actually_used", d: "D-057" },
];

function Speed({ perc, live, bench }: { perc: PerceptionRow[]; live: LiveRow[]; bench: BenchRow[] }) {
  const withDev = live.filter((r) => r.device);
  const [old, setOld] = useState(false);
  const rows = old ? live : withDev;
  const cats = [...new Set(rows.map(cfgLabel))].sort((a, b) => Number(!a.startsWith("stub")) - Number(!b.startsWith("stub")) || a.localeCompare(b));
  const devs = [...new Set(rows.map((r) => r.device))];
  const vl = rows.filter((r) => r.local_latencies_ms.length);
  const s = (v: number | null) => (v === null ? null : v / 1000);
  return (
    <div className="grid">
      <div className="card" data-reveal>
        <h2>Detector alone · stepped, every frame processed</h2>
        {perc.length === 0 ? <NM text="no perception report (main.py perceive)" /> : <div className="split">
          <Bars yLabel="ms per 4-image batch (p50, whisker to p99)" unit=" ms"
                categories={perc.map((r) => `${r.device ?? "?"} · ${stamp(r.file)}`)}
                series={[{ name: "p50", color: "var(--series-1)", values: perc.map((r) => r.detect_p50_ms) }]}
                whiskers={[perc.map((r) => r.detect_p99_ms)]} />
          <div className="table-wrap"><table className="t"><thead><tr><th>file</th><th>device</th><th>p50 ms</th><th>p99 ms</th><th>images/s</th></tr></thead>
            <tbody>{perc.map((r) => <tr key={r.file}><td className="mono fs-xs">{r.file}</td><td>{r.device ?? <NM text="not recorded" />}</td>
              <td className="num"><Val v={r.detect_p50_ms} digits={1} /></td><td className="num"><Val v={r.detect_p99_ms} digits={1} /></td>
              <td className="num"><Val v={r.images_per_s} digits={1} /></td></tr>)}</tbody></table>
            <p className="source" style={{ padding: "0 14px" }}>4 cameras × 300 frames at 5 fps, YOLO11n at 640. Real time needs 20 images/s.</p></div>
        </div>}
      </div>

      <div className="card" data-reveal>
        <div className="headline"><h2 className="m-0">Live at 1× · detector and slow loop together</h2>
          <label className="toggle"><input type="checkbox" checked={old} disabled={live.length === withDev.length} onChange={(e) => setOld(e.target.checked)} />
            Include {live.length - withDev.length} older report(s) without a recorded device</label></div>
        {rows.length === 0 ? <NM text="no live report with a recorded device" /> : <>
          <div className="grid g2">
            <div><DroppedBars rows={rows} /></div>
            <div>
              <Legend items={devs.map((d) => ({ label: devLabel(d), color: d ? DEVICE_COLOR[d] ?? NO_DEVICE : NO_DEVICE }))} />
              <Bars yLabel="detector ms per batch (p50, whisker p99)" categories={cats}
                    series={devs.map((d) => ({ name: devLabel(d), color: d ? DEVICE_COLOR[d] ?? NO_DEVICE : NO_DEVICE,
                      values: cats.map((c) => rows.filter((r) => r.device === d && cfgLabel(r) === c).at(-1)?.detect_p50_ms ?? null) }))}
                    whiskers={devs.map((d) => cats.map((c) => rows.filter((r) => r.device === d && cfgLabel(r) === c).at(-1)?.detect_p99_ms ?? null))} />
            </div>
          </div>
          <p className="source">Where a configuration ran more than once, the charts show the newest report; the table lists all.</p>
          <Source summary={<>{rows.length} report(s). On Apple Silicon the MPS detector and the Ollama model share the GPU; on the CPU they do not.</>}>
            <div className="table-wrap"><table className="t"><thead><tr><th>file</th><th>detector</th><th>slow loop</th><th>dropped</th><th>VLM calls</th><th>VLM p50 s</th><th>VLM p99 s</th><th>condition</th></tr></thead>
              <tbody>{rows.map((r) => <tr key={r.file}><td className="mono fs-xs">{r.file}</td><td>{r.device ?? <NM text="not recorded" />}</td>
                <td>{cfgLabel(r)}</td><td className="num"><Val v={r.dropped_total} /></td><td className="num"><Val v={r.vlm_n} /></td>
                <td className="num"><Val v={s(r.vlm_p50_ms)} digits={1} /></td><td className="num"><Val v={s(r.vlm_p99_ms)} digits={1} /></td><td>{r.condition}</td></tr>)}</tbody></table></div>
            <p>A stub slow loop makes no model call, so its model figures are not measured.</p>
          </Source>
        </>}
      </div>

      <div className="grid g2">
        <div className="card" data-reveal>
          <h2>Local model latency · live</h2>
          {vl.length === 0 ? <NM text="no answered local model call in a live report" /> : <>
            <BoxPlot unit=" s" yLabel="seconds per answered call" groups={vl.map((r) => ({
              label: `${r.local_model} · ${r.device ?? "?"} · ${stamp(r.file)}`, color: r.device ? DEVICE_COLOR[r.device] ?? NO_DEVICE : NO_DEVICE,
              values: r.local_latencies_ms.map((x) => x / 1000) }))} />
            <p className="source">Each dot is one answered call during a live run (routing_log). Label: model · detector device · report.</p>
          </>}
        </div>
        <div className="card" data-reveal>
          <h2>vlm-bench · model alone</h2>
          {bench.length === 0 ? <NM text="no vlm-bench report" /> : <div className="table-wrap"><table className="t">
            <thead><tr><th>model</th><th>calls</th><th>answered</th><th>structured</th><th>cold s</th><th>warm p50 s</th><th>RSS MB</th></tr></thead>
            <tbody>{bench.map((r) => <tr key={r.file} title={`${r.file} · ${r.condition}`}><td className="mono">{r.model ?? <NM text="not recorded" />}</td>
              <td className="num"><Val v={r.n_calls} /></td><td className="num"><Val v={r.n_ok} /></td><td className="num"><Val v={r.n_structured} /></td>
              <td className="num"><Val v={s(r.cold_ms)} digits={1} /></td><td className="num"><Val v={s(r.warm_p50_ms)} digits={2} /></td>
              <td className="num"><Val v={r.ollama_rss_mb_peak} /></td></tr>)}</tbody></table></div>}
          <p className="source">Sequential calls with no perception running. Repeated runs of one model differ (D-055); the cause is
            not measured, so no speed ranking is claimed.</p>
        </div>
      </div>
    </div>
  );
}

function Accuracy({ score }: { score: Score | null }) {
  if (!score) return <Empty title="No score report">Run <span className="mono">main.py score</span> on a stepped run.</Empty>;
  return (
    <div className="grid">
      <div className="card" data-reveal>
        <div className="headline"><h2 className="m-0">Per event type · counts</h2>
          <span className="cluster"><Chip kind="mono">{score.file}</Chip>
            {score.detector ? <Chip kind="mono">detector {score.detector}</Chip> : <NM text="detector not recorded" />}
            <Chip kind="warn">stepped</Chip></span></div>
        <div className="table-wrap"><table className="t"><thead><tr><th>type</th><th>answer key</th><th>found / labelled</th><th>precision</th><th>predictions</th><th>not in the answer key</th></tr></thead>
          <tbody>{score.per_type.map((t) => <tr key={t.type}><td>{typeName(t.type)}</td>
            <td>{t.exhaustive ? <Chip kind="ok">exhaustive</Chip> : <Chip>partial</Chip>}</td>
            <td className="num">{t.observations_matched}/{t.observations_labelled}</td>
            <td className="num">{t.exhaustive && t.precision ? `${t.precision[0]}/${t.precision[1]}` : <NM text="not stated (partial key)" />}</td>
            <td className="num">{t.predictions}</td><td className="num">{t.unmatched_predictions}</td></tr>)}</tbody></table></div>
        <p className="source">Recall only on the partially labelled types; precision only on zone_entry, the exhaustive key. A prediction
          the key does not cover is "not in the answer key", not a false positive.</p>
      </div>

      <div className="card" data-reveal>
        <div className="headline"><h2 className="m-0">Cross-camera hand-off · strict rule</h2>
          <Chip kind={score.incident_recall && score.incident_recall[0] === score.incident_recall[1] ? "ok" : "bad"}>
            {score.incident_recall ? `${score.incident_recall[0]}/${score.incident_recall[1]} incidents` : "not measured"}</Chip></div>
        <p className="lede">An incident counts only if every camera's event in it matches the labelled event (tIoU pass). A diagnosed
          0/1 is reported as it is: the breakdown shows which camera failed and why (D-050).</p>
        {score.incidents.map((inc) => (
          <div className="mb-4" key={inc.label_incident_id}>
            <p className="mono">{inc.label_incident_id} · {inc.shared_cameras} cameras</p>
            <div className="table-wrap"><table className="t"><thead><tr><th>camera</th><th>labelled event</th><th>predicted event</th><th>tIoU</th><th>pass</th></tr></thead>
              <tbody>{inc.breakdown.map((b) => <tr key={b.camera_id}><td className="mono">{b.camera_id}</td><td className="mono">{b.label_event_id}</td>
                <td className="mono">{b.pred_event_id ? b.pred_event_id.slice(0, 8) : <NM text="no prediction" />}</td>
                <td className="num"><Val v={b.tiou} digits={3} /></td>
                <td>{b.passed ? <Chip kind="ok">✓ pass</Chip> : <Chip kind="bad">✕ fail</Chip>}</td></tr>)}</tbody></table></div>
          </div>
        ))}
      </div>

      <div className="card" data-reveal>
        <h2>The answer key · {score.answer_key.events.length} labelled events</h2>
        <div className="table-wrap" style={{ maxHeight: 520, overflowY: "auto" }}><table className="t"><thead><tr><th>event</th><th>type</th><th>cameras</th><th>scene s</th><th>notes</th></tr></thead>
          <tbody>{score.answer_key.events.map((e) => <tr key={e.event_id}><td className="mono fs-sm">{e.event_id}</td><td>{typeName(e.type)}</td>
            <td className="mono">{e.camera_ids.join(", ")}</td><td className="num">{e.t_start.toFixed(1)}–{e.t_end.toFixed(1)}</td>
            <td className="muted fs-md">{e.notes ?? ""}</td></tr>)}</tbody></table></div>
        <Source summary={<>{score.file} · {score.condition}</>}>
          <p>Answer key: <span className="mono">{score.answer_key.file}</span>. Scored predictions and settings:</p>
          <pre className="code">{JSON.stringify(score.provenance, null, 2)}</pre>
        </Source>
      </div>
    </div>
  );
}
