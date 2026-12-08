// Chapter 1 · Why this design: what happens if every frame goes to a vision-language model. Every output is
// CALCULATED from the inputs; the defaults come from this run (cameras, fps, video length) and from measured model
// latencies (this run's routing log, or a vlm-bench report), each named. The measured column is this run's own rows.
import { useState } from "react";
import type { How } from "../lib/api";
import { fmt } from "../lib/format";
import { HBars } from "../charts/charts";
import { Chip, NM } from "../components/ui";

function Field({ id, label, value, onChange, step = 1, min = 0, hint }: {
  id: string; label: string; value: number | ""; onChange: (v: number | "") => void; step?: number; min?: number; hint?: string;
}) {
  return (
    <label className="field" htmlFor={id}>
      <span>{label}</span>
      <input id={id} type="number" inputMode="decimal" min={min} step={step} value={value}
             onChange={(e) => onChange(e.target.value === "" ? "" : Math.max(min, +e.target.value))} />
      {hint && <small className="faint">{hint}</small>}
    </label>
  );
}

const dur = (s: number) => (s >= 3600 ? `${fmt(s / 3600, 1)} h` : s >= 120 ? `${fmt(s / 60, 1)} min` : `${fmt(s, 1)} s`);

export default function Why({ how }: { how: How }) {
  const b = how.basis, t = how.triage;
  const [cams, setCams] = useState<number | "">(b.cameras ?? "");
  const [fps, setFps] = useState<number | "">(b.fps);
  const [secs, setSecs] = useState<number | "">(b.scene_s ?? "");
  const [opt, setOpt] = useState(0);
  const [call, setCall] = useState<number | "">(b.options[0] ? +(b.options[0].ms / 1000).toFixed(2) : "");
  const [par, setPar] = useState<number | "">(1);

  const ready = cams !== "" && fps !== "" && secs !== "" && call !== "" && par !== "" && call > 0 && par > 0;
  const arrive = ready ? cams * fps : null;               // frames per second
  const answer = ready ? par / call : null;               // frames per second
  const behind = ready ? arrive! - answer! : null;
  const frames = ready ? cams * fps * secs : null;
  const backlog = ready ? Math.max(0, behind! * secs) : null;
  const lastAnswer = ready ? (frames! * call) / par : null; // when the last frame's answer would arrive
  const measuredRate = b.scene_s ? t.candidates / b.scene_s : null;

  return (
    <div className="grid" style={{ gap: 18 }}>
      <div className="split">
        <div className="card" data-reveal>
          <div className="headline"><h2 style={{ margin: 0 }}>If every frame went to the model</h2><Chip kind="warn">CALCULATED</Chip></div>
          {!ready ? <p className="muted">Fill in every input to calculate. {b.options.length === 0 && <>No measured model latency was found for a default: <NM /></>}</p> : <>
            <HBars log unit=" /s" items={[
              { label: "frames arriving", value: arrive, color: "#ff4d6d" },
              { label: "frames the model can answer", value: answer, color: "#22d3ee" },
              { label: "event candidates in this run", value: measuredRate, color: "#34d399", note: "(rows)" },
            ]} />
            <div className="statstrip" style={{ marginTop: 14 }}>
              <div className="stat"><div className="k">falls behind by</div>
                <div className="v">{behind! > 0 ? fmt(behind!, 1) : "0"}<span className="u">frames/s</span></div></div>
              <div className="stat"><div className="k">waiting after {dur(secs as number)}</div>
                <div className="v">{fmt(backlog!, 0)}<span className="u">frames</span></div></div>
              <div className="stat"><div className="k">last frame answered after</div>
                <div className="v">{dur(lastAnswer!)}</div></div>
            </div>
            <p className="muted" style={{ marginBottom: 0 }}>
              {behind! > 0
                ? <>Every second of video adds {fmt(behind!, 1)} frames the model has not reached. For {dur(secs as number)} of video the answer to the last frame
                    would come {dur(lastAnswer!)} after the start, so nothing it said would be current.</>
                : <>With these inputs the model keeps up: it can answer frames as fast as they arrive.</>}
            </p>
          </>}
        </div>

        <div className="card" data-reveal>
          <h2>Inputs</h2>
          <div className="fields">
            <Field id="c-cams" label="cameras" value={cams} onChange={setCams} min={1} hint={b.cameras ? `this run: ${b.cameras}` : undefined} />
            <Field id="c-fps" label="frames per second, each" value={fps} onChange={setFps} step={0.5} hint={`this run: ${b.fps}`} />
            <Field id="c-secs" label="seconds of video" value={secs} onChange={setSecs} step={10} min={1}
                   hint={b.scene_s ? `this run: ${b.scene_s}` : undefined} />
            <Field id="c-call" label="seconds per model call" value={call} onChange={setCall} step={0.1}
                   hint={b.options[opt] ? `measured: ${b.options[opt].label}` : "no measured default"} />
            <Field id="c-par" label="calls at once" value={par} onChange={setPar} min={1} hint="the Reasoner makes one call at a time" />
          </div>
          {b.options.length > 0 && <>
            <div className="section-title" style={{ fontSize: 11, marginTop: 16 }}>MEASURED CALL TIMES</div>
            <div className="rows">
              {b.options.map((o, i) => (
                <button key={o.file + i} className={`row ${opt === i ? "p1" : ""}`} style={{ textAlign: "left", cursor: "pointer" }}
                        onClick={() => { setOpt(i); setCall(+(o.ms / 1000).toFixed(2)); }} aria-pressed={opt === i}>
                  <span className="t mono">{fmt(o.ms / 1000, 1)} s</span>
                  <span className="what">{o.label}<div className="faint mono" style={{ fontSize: 13 }}>{o.file} · {o.condition ?? "condition not recorded"}</div></span>
                </button>
              ))}
            </div>
          </>}
        </div>
      </div>

      <div className="card" data-reveal>
        <div className="headline"><h2 style={{ margin: 0 }}>What this run did instead</h2><Chip kind="ok">MEASURED · stored rows</Chip></div>
        <p style={{ marginTop: 0 }}>
          The fast loop looks at every frame but asks no model. It turns tracks into event candidates with rules, and the Router
          sends a model only the ones worth a call. In this run: <b className="mono">{t.candidates}</b> candidates from {b.scene_s ? dur(b.scene_s) : "an unknown length"} of
          video on {b.cameras ?? "?"} cameras, <b className="mono">{t.sent}</b> sent to a model, <b className="mono">{t.after_send.answered ?? 0}</b> answered,
          <b className="mono"> {t.verified}</b> checked by the Verifier. Chapter 5 shows where the rest went.
        </p>
        <p className="source">Calculated: arrival = cameras × fps; answered per second = calls at once ÷ seconds per call; last answer = frames × seconds per
          call ÷ calls at once. Measured: events, routing_decisions, reasoning_results, verification_results of this run.
          Source files: agents/trigger_agent.py, agents/router_agent.py.</p>
      </div>
    </div>
  );
}
