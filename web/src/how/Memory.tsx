// Chapter 7 · Memory and Chat: Memory writes every message to SQLite; the chat answers only from those rows. Ask one
// of two questions (or type one) and watch it become filters, SQL, rows and an answer built from the rows. One of the
// two has no matching rows, to show the no-records path: no model is called and nothing is made up.
import { useState } from "react";
import { postJson, useApi, type ChatAnswer, type HowMemory } from "../lib/api";
import { cam } from "../lib/format";
import { useRun } from "../lib/run";
import { HBars } from "../charts/charts";
import { Chip, ErrorPanel, Loading, Thumb } from "../components/ui";

export default function Memory() {
  const { api, run } = useRun();
  const mem = useApi<HowMemory>(api("/how/memory"));
  const cams = run?.cameras ?? [];
  // One camera of the run, and one number past the last camera of the run: the second has no rows by construction.
  const withRows = cams.length ? `What happened on camera ${parseInt(cams[cams.length - 1].replace(/\D/g, ""), 10)}?` : "";
  const without = `What happened on camera ${cams.length + 3}?`;
  const [q, setQ] = useState(withRows);
  const [ans, setAns] = useState<ChatAnswer | null>(null);
  const [err, setErr] = useState<Error | null>(null);
  const [busy, setBusy] = useState(false);
  const ask = async (text: string) => {
    setQ(text); setBusy(true); setErr(null);
    try { setAns(await postJson<ChatAnswer>(api("/chat")!, { question: text, phrase: false })); }
    catch (e) { setErr(e as Error); setAns(null); }
    finally { setBusy(false); }
  };

  return (
    <div className="grid" style={{ gap: 18 }}>
      <div className="split">
        <div className="card" data-reveal>
          <h2>Ask, and watch the answer get built</h2>
          <div className="suggest">
            {[withRows, without].filter(Boolean).map((s) => <button key={s} onClick={() => ask(s)} disabled={busy}>{s}</button>)}
          </div>
          <form className="composer" onSubmit={(e) => { e.preventDefault(); if (q.trim()) ask(q.trim()); }} style={{ marginTop: 12 }}>
            <label className="sr-only" htmlFor="how-q">Question</label>
            <input id="how-q" value={q} onChange={(e) => setQ(e.target.value)} placeholder="Ask about this run" />
            <button className="btn-arcade" disabled={busy || !q.trim()}>{busy ? "…" : "ASK ▶"}</button>
          </form>
          {err && <ErrorPanel error={err} />}
          {ans && <div className="pipeline">
            <div className="flow-step"><div className="step-k">1 · UNDERSTOOD AS</div>
              <ul className="answer-list">{ans.parsed.map((p, i) => <li key={i}>{p}</li>)}</ul></div>
            <div className="flow-step"><div className="step-k">2 · SQL RUN ON THE MEMORY DATABASE</div>
              {ans.sql.map((x, i) => <div key={i}><p className="muted" style={{ margin: "0 0 4px" }}>{x.purpose}</p>
                <pre className="code" style={{ maxHeight: 200 }}>{x.sql}{"\n-- args: "}{JSON.stringify(x.args)}</pre></div>)}</div>
            <div className="flow-step"><div className="step-k">3 · ROWS RETURNED</div>
              {ans.rows.length === 0 ? <Chip kind="warn">NO RECORDS</Chip> :
                <ul className="answer-list">{ans.rows.slice(0, 6).map((r) => (
                  <li key={r.event_id}><span className="mono">{r.t_start.toFixed(1)} s</span> · {r.type.replace(/_/g, " ")} · {r.cameras.map(cam).join(", ")}
                    <span className="muted"> · {r.status}</span></li>))}
                  {ans.rows.length > 6 && <li className="muted">and {ans.rows.length - 6} more{ans.total !== null ? ` (${ans.total} in all)` : ""}</li>}</ul>}</div>
            <div className="flow-step"><div className="step-k">4 · THE ANSWER</div>
              <div className="chips" style={{ marginBottom: 8 }}>
                <Chip kind={ans.model_called ? "warn" : "ok"}>{ans.model_called ? "a model phrased it" : "no model called"}</Chip>
                <Chip kind="mono">source: {ans.source}</Chip>
                <Chip kind="mono">{ans.cited.length} of {ans.retrieved.length} rows cited</Chip></div>
              <pre className="code" style={{ maxHeight: 260 }}>{ans.answer}</pre>
              {ans.evidence.length > 0 && <div className="grid" style={{ gridTemplateColumns: "repeat(4, minmax(0,1fr))", gap: 10, marginTop: 10 }}>
                {ans.evidence.slice(0, 4).map((e) => <Thumb key={`${e.camera_id}-${e.frame_index}`} camera={e.camera_id} frame={e.frame_index}
                                                            have={run?.frames[e.camera_id]} label={`${cam(e.camera_id)} · ${e.t_s.toFixed(1)} s`} />)}</div>}
            </div>
          </div>}
          {!ans && !err && <p className="muted">Pick a question. The answer is built from rows only; the phrasing model is off here.</p>}
          <p className="source">Files: services/chatbot_service.py (parse, SQL, answer), agents/memory_agent.py (writes). The same chat is on the ASK screen.</p>
        </div>
        <div className="card" data-reveal>
          <h2>What Memory wrote for this run</h2>
          {mem.error ? <ErrorPanel error={mem.error} /> : !mem.data ? <Loading /> : <>
            <HBars log items={mem.data.tables.filter((t) => t.rows > 0).map((t) => ({ label: t.table, value: t.rows, color: "#a78bfa" }))} />
            {mem.data.tables.some((t) => !t.rows) && <p className="muted">Tables with no rows for this run: {mem.data.tables.filter((t) => !t.rows).map((t) => t.table).join(", ")}.</p>}
            <p className="source">Row counts per table for this run in {mem.data.db}, log scale. Every other screen reads these rows.</p>
          </>}
        </div>
      </div>
    </div>
  );
}
