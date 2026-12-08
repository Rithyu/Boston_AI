// ASK: the grounded chatbot. Answers come only from stored rows; "How it was answered" shows the parse, the SQL,
// the rows and the evidence frames. A question with no matching rows says so and calls no model.
import { useRef, useState, type FormEvent } from "react";
import { Link } from "react-router";
import { postJson, type ChatAnswer } from "../lib/api";
import { cam, typeName } from "../lib/format";
import { useRun } from "../lib/run";
import { Chip, Drawer, ErrorPanel, Hero, Thumb } from "../components/ui";

const SUGGESTED = ["What happened on camera 2?", "Who entered aisle_lane?", "What happened on camera 7?",
  "Anything between 70 and 80 s?", "What happened after the zone entry on camera 3?"];

interface Turn { q: string; a?: ChatAnswer; error?: Error }

export default function Ask() {
  const { run, api, meta } = useRun();
  const [turns, setTurns] = useState<Turn[]>([]);
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [phrase, setPhrase] = useState(false);
  const [open, setOpen] = useState<ChatAnswer | null>(null);
  const end = useRef<HTMLDivElement>(null);
  if (!run) return null;

  const ask = async (q: string) => {
    const url = api("/chat");
    if (!q.trim() || busy || !url) return;
    setBusy(true); setText("");
    setTurns((t) => [...t, { q }]);
    try {
      const a = await postJson<ChatAnswer>(url, { question: q, phrase });
      setTurns((t) => t.map((x, i) => (i === t.length - 1 ? { q, a } : x)));
    } catch (error) {
      setTurns((t) => t.map((x, i) => (i === t.length - 1 ? { q, error: error as Error } : x)));
    } finally {
      setBusy(false);
      requestAnimationFrame(() => end.current?.scrollIntoView({ behavior: "smooth", block: "end" }));
    }
  };
  const submit = (e: FormEvent) => { e.preventDefault(); void ask(text); };

  return (
    <div>
      <Hero stage="STAGE 3 · ASK" glow="Ask" title="the records">
        Answers are built from the stored events of run {run.run_id}: the question is parsed, turned into SQL, and the
        rows are listed with their evidence frames. If no row matches, it says so and no model is called.
      </Hero>

      <div className="suggest" style={{ marginBottom: 22 }}>
        {SUGGESTED.map((q) => <button key={q} onClick={() => void ask(q)} disabled={busy}>{q}</button>)}
      </div>
      <p className="source" style={{ marginTop: -10, marginBottom: 22 }}>
        Two suggestions are deliberately unanswerable: there is no camera 7, and the clip is 60 s long.</p>

      <div className="chat" aria-live="polite">
        {turns.map((t, i) => (
          <div key={i} className="chat">
            <div className="bubble me">{t.q}</div>
            {t.error ? <ErrorPanel error={t.error} what="the question could not be answered" />
              : !t.a ? <div className="bubble bot"><span className="loading" style={{ padding: 0 }}><span className="cursor" />READING THE RECORDS…</span></div>
              : <div className={`bubble bot ${t.a.no_records ? "none" : ""}`}>
                <div className="chips" style={{ marginBottom: 10 }}>
                  {t.a.no_records ? <Chip kind="bad">NO RECORDS</Chip> : <Chip kind="ok">{t.a.total ?? t.a.rows.length} matching</Chip>}
                  <Chip kind="mono">{t.a.model_called ? `phrased by ${t.a.phraser}` : "no model called"}</Chip>
                  {t.a.fallback_reason && <Chip kind="warn">{t.a.fallback_reason}</Chip>}
                </div>
                <AnswerText text={t.a.answer} />
                <div style={{ marginTop: 12 }}><button className="linkish" onClick={() => setOpen(t.a!)}>How it was answered ▸</button></div>
              </div>}
          </div>
        ))}
        <div ref={end} />
      </div>

      <form className="composer" onSubmit={submit} style={{ marginTop: 22 }}>
        <label className="sr-only" htmlFor="q">Question</label>
        <input id="q" value={text} onChange={(e) => setText(e.target.value)} placeholder="Ask about cameras, times, zones, events…" autoComplete="off" />
        {meta?.cloud_phraser && (
          <label className="toggle" title="Let the cloud model reword the answer from the same rows">
            <input type="checkbox" checked={phrase} onChange={(e) => setPhrase(e.target.checked)} /> Phrase
          </label>
        )}
        <button className="btn-arcade" type="submit" disabled={busy || !text.trim()}>ASK ▸</button>
      </form>

      <Drawer open={!!open} title="HOW IT WAS ANSWERED" onClose={() => setOpen(null)}>
        {open && <AnswerTrace a={open} have={run.frames} />}
      </Drawer>
    </div>
  );
}

/** The answer text as stored, laid out: header lines as text, "- " items as a list (first 6, then expand). */
function AnswerText({ text }: { text: string }) {
  const [all, setAll] = useState(false);
  const head: string[] = [], items: string[][] = [], tail: string[] = [];
  for (const line of text.split("\n")) {
    if (line.startsWith("- ")) items.push([line.slice(2)]);
    else if (line.startsWith("  ") && items.length) items[items.length - 1].push(line.trim());
    else (items.length ? tail : head).push(line);
  }
  const shown = all ? items : items.slice(0, 6);
  return (
    <div>
      {head.filter(Boolean).map((l, i) => <p key={i} className="ans" style={{ margin: "0 0 8px", fontWeight: 600 }}>{l}</p>)}
      {items.length > 0 && <ul className="answer-list">
        {shown.map((it, i) => <li key={i}>{it[0]}{it.slice(1).map((x, k) => <div key={k} className="muted">{x}</div>)}</li>)}
      </ul>}
      {items.length > 6 && <button className="linkish" onClick={() => setAll(!all)}>{all ? "Show fewer ▴" : `Show all ${items.length} ▾`}</button>}
      {tail.filter(Boolean).map((l, i) => <p key={i} className="ans muted" style={{ margin: "8px 0 0" }}>{l}</p>)}
    </div>
  );
}

function AnswerTrace({ a, have }: { a: ChatAnswer; have: Record<string, number> }) {
  return (
    <div className="rows">
      <h3>1 · Parsed</h3>
      <div className="chips">{a.parsed.length ? a.parsed.map((p) => <Chip key={p} kind="mono">{p}</Chip>) : <Chip>nothing parsed</Chip>}</div>
      {a.notes.length > 0 && <ul className="muted">{a.notes.map((n) => <li key={n}>{n}</li>)}</ul>}
      <h3>2 · SQL</h3>
      {a.sql.length === 0 ? <p className="muted">No query ran.</p> : a.sql.map((s, i) => (
        <div key={i}><p className="muted" style={{ margin: "0 0 6px" }}>{s.purpose}</p>
          <pre className="code">{s.sql}{s.args.length ? `\n-- args: ${JSON.stringify(s.args)}` : ""}</pre></div>
      ))}
      <h3>3 · Rows · {a.rows.length}</h3>
      {a.rows.length === 0 ? <p className="muted">No row matched.</p> : (
        <div className="table-wrap"><table className="t"><thead><tr><th>time</th><th>type</th><th>cameras</th><th>status</th></tr></thead>
          <tbody>{a.rows.map((r) => (
            <tr key={r.event_id}><td className="num">{r.t_start.toFixed(1)}–{r.t_end.toFixed(1)} s</td>
              <td><Link className="glow" to={`/events/${r.event_id}`}>{typeName(r.type)}</Link></td>
              <td className="mono">{r.cameras.map(cam).join(", ")}</td><td>{r.status}</td></tr>))}</tbody></table></div>
      )}
      <h3>4 · Evidence frames · {a.evidence.length}</h3>
      <div className="grid g2">{a.evidence.slice(0, 6).map((e, i) => (
        <Thumb key={i} camera={e.camera_id} frame={e.frame_index} have={have[e.camera_id]} label={`${cam(e.camera_id)} · ${e.t_s.toFixed(1)} s`} />
      ))}</div>
      <p className="source">Retrieved {a.retrieved.length} · cited {a.cited.length} · answer source: {a.source}.</p>
    </div>
  );
}
