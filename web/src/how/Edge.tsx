// Chapter 9 · Edge vs cloud: the model runs on the same machine as the cameras' detector, or in the cloud. On one
// machine the two compete for the hardware; this chapter shows that contention from the live reports on this machine.
// The cloud and Windows have no reports here, and the screen says so instead of showing a number.
import { useApi, type BenchRow, type LiveRow } from "../lib/api";
import { stamp } from "../lib/format";
import { Chip, ErrorPanel, Loading, NM, Val } from "../components/ui";
import { cfgLabel, DroppedBars, latestPerConfig, WINDOWS } from "../routes/Scoreboard";

export default function Edge() {
  const live = useApi<LiveRow[]>("/api/reports/live");
  const bench = useApi<BenchRow[]>("/api/reports/bench");
  if (live.error || bench.error) return <ErrorPanel error={(live.error ?? bench.error)!} />;
  if (!live.data || !bench.data) return <Loading />;
  const rows = latestPerConfig(live.data.filter((r) => r.device));
  const machines = [...new Set(rows.map((r) => r.machine).filter(Boolean))];
  const conds = [...new Set(rows.map((r) => r.condition))];
  const benchLatest = Object.values(Object.fromEntries(bench.data.filter((b) => b.model).map((b) => [b.model!, b])));

  return (
    <div className="grid" style={{ gap: 18 }}>
      <div className="split">
        <div className="card" data-reveal>
          <div className="headline"><h2 style={{ margin: 0 }}>On the edge: detector and model share one machine</h2>
            <Chip kind="ok">MEASURED · realtime 1×</Chip></div>
          {rows.length ? <DroppedBars rows={rows} /> : <NM text="no live report with a recorded device" />}
          <p className="muted">Real video at 1× with the detector and the slow loop running together. A dropped frame is one the detector had no time
            for. With "stub" there is no model; the other groups run a local vision-language model through Ollama next to the detector.</p>
          <p className="source">Newest live report per configuration on {machines.join(", ") || "this machine"} · {conds.join("; ")} ·
            files: {rows.map((r) => stamp(r.file)).join(", ")} (data/proc/reports/live_*.json).</p>
        </div>
        <div className="card" data-reveal>
          <h2>Per configuration</h2>
          <div className="table-wrap"><table className="t">
            <thead><tr><th>detector</th><th>slow loop</th><th>detector p50</th><th>model call p50</th></tr></thead>
            <tbody>{rows.map((r) => (
              <tr key={r.file}><td><Chip kind="mono">{r.device}</Chip></td><td>{cfgLabel(r)}</td>
                <td className="num"><Val v={r.detect_p50_ms} unit="ms" /></td>
                <td className="num">{r.slow_loop === "stub" ? <Chip>no model</Chip> : <Val v={r.vlm_p50_ms === null ? null : r.vlm_p50_ms / 1000} unit="s" digits={1} />}</td></tr>))}</tbody>
          </table></div>
          <div className="section-title" style={{ fontSize: 11, marginTop: 18 }}>ALONE (NOTHING ELSE RUNNING)</div>
          {benchLatest.length ? benchLatest.map((b) => (
            <div className="kv" key={b.file}><span>{b.model} · warm median</span><b><Val v={b.warm_p50_ms === null ? null : b.warm_p50_ms / 1000} unit="s" digits={1} /></b></div>))
            : <NM text="no vlm-bench report" />}
          <p className="source">vlm-bench reports (data/proc/reports/vlm_bench_*.json), newest per model.</p>
        </div>
      </div>
      <div className="grid g2">
        <div className="card" data-reveal>
          <h2>In the cloud</h2>
          <p style={{ marginTop: 0 }}>A cloud model takes the model's load off this machine, at the price of the network, a per-call cost and a
            dependency on a key. The Router sends a call there only when the cloud is usable and the run's call and cost caps allow it.</p>
          <div className="kv"><span>cloud call latency</span><b><NM text="not measured: no cloud key (D-052)" /></b></div>
          <div className="kv"><span>cloud cost per call</span><b><NM /></b></div>
          <p className="source">Code: services/vlm_service.py (Gemini backend), agents/router_agent.py (when to use it). The demo does not depend on the cloud.</p>
        </div>
        <div className="card" data-reveal>
          <h2>Windows laptop vs this Mac</h2>
          <p style={{ marginTop: 0 }}>The same pipeline was first measured on a Windows 11 laptop (CPU only), where the model and the detector share the CPU.
            On this Mac the model runs on the GPU.</p>
          <div className="kv"><span>Windows 11 figures</span><b><NM text="reports not on this machine" /></b></div>
          <p className="source">{WINDOWS}. Mac numbers never replace Windows numbers; they are compared side by side in docs/DECISIONS.md and, in Step 6,
            docs/EVALUATION.md.</p>
        </div>
      </div>
    </div>
  );
}
