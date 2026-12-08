// Chapter 3 · Perception: one real frame through the fast loop. Raw frame → the detector's boxes with their
// confidences → tracks with ByteTrack ids → the same ids across a filmstrip → the SceneState as stored. The raw
// detections come from the recorded perception run this run replays (its SceneState files); a run without that
// file shows the stored tracks and says the raw detections are not stored.
import { useState } from "react";
import { useApi, type How, type HowPerception } from "../lib/api";
import { cam } from "../lib/format";
import { useRun } from "../lib/run";
import { Chip, ErrorPanel, Loading, NM, Val } from "../components/ui";
import { FrameBoxes, trackColor } from "./FrameBoxes";

export default function Perception({ how }: { how: How }) {
  const { api, run } = useRun();
  const fps = run?.fps ?? 1;
  const def = how.tour.events.find((e) => e.event_id === how.tour.default);
  const [camera, setCamera] = useState(def?.camera ?? run?.cameras[0] ?? "");
  const [frame, setFrame] = useState(def ? Math.round(def.t_start * fps) : 0);
  const [draft, setDraft] = useState(frame);
  const p = useApi<HowPerception>(camera ? api(`/how/perception?camera=${encodeURIComponent(camera)}&frame=${frame}`) : null);
  if (!run) return null;
  const have = run.frames[camera];
  const max = Math.max(0, (have || 1) - 1);
  const size = run.src_size;
  const d = p.data;

  return (
    <div className="grid" style={{ gap: 18 }}>
      <div className="card" data-reveal>
        <div className="headline">
          <div className="chips">
            <div className="viewtoggle" role="group" aria-label="Camera">
              {run.cameras.map((c) => <button key={c} aria-pressed={c === camera} onClick={() => setCamera(c)}>{cam(c).toUpperCase()}</button>)}
            </div>
          </div>
          <label className="mono" style={{ display: "flex", gap: 12, alignItems: "center", flex: "1 1 360px" }}>
            <span>frame {draft} · {(draft / fps).toFixed(1)} s</span>
            <input className="scrub" type="range" min={0} max={max} value={draft} aria-label="Frame"
                   onChange={(e) => setDraft(+e.target.value)} onPointerUp={() => setFrame(draft)} onKeyUp={() => setFrame(draft)} />
          </label>
        </div>
        {p.error ? <ErrorPanel error={p.error} /> : !d ? <Loading /> : <>
          <div className="grid g3">
            <div><div className="step-k">1 · THE FRAME</div>
              <FrameBoxes camera={camera} frame={frame} have={have} size={size} tag={`${cam(camera)} · frame ${frame}`} /></div>
            <div><div className="step-k">2 · THE DETECTOR'S BOXES</div>
              {d.detections
                ? <FrameBoxes camera={camera} frame={frame} have={have} size={size}
                              boxes={d.detections.map((x) => ({ ...x.bbox, label: `${x.label} ${x.confidence.toFixed(2)}`, color: "#ffb547" }))} />
                : <div className="framebox empty-frame"><NM text="raw detections are not stored for this run" /></div>}
            </div>
            <div><div className="step-k">3 · TRACKS (BYTETRACK IDS)</div>
              <FrameBoxes camera={camera} frame={frame} have={have} size={size}
                          boxes={d.tracks.map((t) => ({ x1: t.bbox[0], y1: t.bbox[1], x2: t.bbox[2], y2: t.bbox[3],
                            label: `#${t.track_id.split(":")[1]} ${t.label}`, color: trackColor(t.track_id), dashed: t.state === "lost" }))} /></div>
          </div>
          <p className="muted">
            {d.detections ? <>The detector found <b className="mono">{d.detections.length}</b> object{d.detections.length === 1 ? "" : "s"} in this frame; </> : null}
            the tracker carries <b className="mono">{d.tracks.length}</b> track{d.tracks.length === 1 ? "" : "s"} here. A track keeps its id from frame to frame by
            matching boxes, not by recognising anyone; a dashed box is a track the tracker has lost for now and is still holding.
          </p>
        </>}
      </div>

      {d && <div className="card" data-reveal>
        <h2>4 · The same ids, one second apart</h2>
        <div className="filmstrip">
          {d.filmstrip.map((f) => (
            <div key={f.frame} className={f.frame === frame ? "now" : ""}>
              <FrameBoxes camera={camera} frame={f.frame} have={have} size={size} tag={`${f.t_s.toFixed(1)} s`}
                          boxes={f.tracks.map((t) => ({ x1: t.bbox[0], y1: t.bbox[1], x2: t.bbox[2], y2: t.bbox[3],
                            label: `#${t.track_id.split(":")[1]}`, color: trackColor(t.track_id), dashed: t.state === "lost" }))} />
            </div>))}
        </div>
        <p className="source">Track boxes from track_observations of this run. Colours follow the track number.</p>
      </div>}

      {d && <div className="split">
        <div className="card" data-reveal>
          <h2>5 · The SceneState it published</h2>
          {d.scene_state
            ? <><p className="muted" style={{ marginTop: 0 }}>As stored in <span className="mono">{d.file}</span>, line {frame + 1}.</p>
                <pre className="code">{JSON.stringify(d.scene_state, null, 2)}</pre></>
            : <><p className="muted" style={{ marginTop: 0 }}>SceneState messages are not stored whole for this run; the tracks it carried are in
                track_observations:</p><pre className="code">{JSON.stringify(d.tracks, null, 2)}</pre></>}
        </div>
        <div className="card" data-reveal>
          <h2>The detector</h2>
          {d.detector ? <>
            <div className="kv"><span>weights</span><b>{d.detector.weights ?? "not recorded"}</b></div>
            <div className="kv"><span>input size</span><b>{d.detector.imgsz ?? "not recorded"}</b></div>
            <div className="kv"><span>confidence floor</span><b>{d.detector.conf ?? "not recorded"}</b></div>
            <div className="kv"><span>device</span><b>{d.detector.device ?? "not recorded"}</b></div>
            <div className="kv"><span>tracker settings</span><b>{d.detector.tracker ?? "not recorded"}</b></div>
            <p className="source">From {d.detector.source}, the recorded perception run.</p>
          </> : <NM text="the detector settings of this run's perception are not stored" />}
          <div className="section-title" style={{ fontSize: 11, marginTop: 18 }}>MEASURED, THAT RUN</div>
          {d.timing ? <>
            <div className="kv"><span>one batch of {run.cameras.length} frames, median</span><b><Val v={d.timing.detect_p50_ms} unit="ms" /></b></div>
            <div className="kv"><span>99th percentile</span><b><Val v={d.timing.detect_p99_ms} unit="ms" /></b></div>
            <div className="chips" style={{ marginTop: 10 }}><Chip kind="mono">{d.timing.file}</Chip>
              <Chip kind={d.timing.condition.startsWith("controlled") ? "ok" : "warn"}>{d.timing.condition}</Chip></div>
          </> : <NM text="no perception report for this run" />}
          <p className="source">Files: agents/perception_agent.py, services/detector.py, services/tracker.py.</p>
        </div>
      </div>}
    </div>
  );
}
