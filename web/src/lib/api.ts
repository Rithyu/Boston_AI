// Typed client for server/app.py. Every number that was not measured arrives as null and stays null here:
// the UI renders null as "not measured", never as 0.
import { useEffect, useState } from "react";

export type Num = number | null;

export interface Meta {
  db: string | null;
  runs: { run_id: string; playback_mode: string; started_wall: Num; ended_wall: Num }[];
  default_run: string | null;
  manifest: Record<string, unknown> | null;
  cloud_phraser: boolean;
  problem?: string;
}

export interface Run {
  run_id: string;
  playback_mode: "stepped" | "realtime" | string;
  finished: boolean;
  interrupted: boolean;      // unfinished, and the process this app started for it has ended
  live: boolean;             // main.py live: the video files decoded at 1x; otherwise recorded SceneStates replayed
  recorded_answers: boolean; // model answers replayed from a recording (D-063): no model was called
  replay: { source_db: string; recorded: number; ambiguous: number; replayed: number; not_recorded: number; speed: number } | null;
  machine: string | null;
  condition: string | null;
  models: string[];
  configured_local_model: string | null;
  source_run: string | null;
  code_version: string | null;
  fps: number;
  t0: number;
  cameras: string[];
  src_size: [number, number];
  frames: Record<string, number>;
  counts: { events: number; sent: number; verdicts: number; incidents: number };
  detector: string | null;   // weights file the run's tracks came from (D-065); null when nothing records it
}

/** PLAY (D-064): only an app started by `main.py demo` can start runs. */
export interface PlayStatus {
  enabled: boolean; running: boolean; mode?: string | null; started_wall?: Num; exit_code?: number | null;
  log?: string; modes?: string[]; why?: string;
}

export interface EventRow {
  event_id: string;
  type: string;
  status: string;
  camera: string;
  t_start: number;
  t_end: number;
  detected: number;
  reason: string;
  priority: number;
  zone: string | null;
  route: string | null;
  reason_code: string | null;
  model: string | null;
  description: string | null;
  verdict: "supported" | "unsupported" | "uncertain" | null;
  tracks: string[];
  incident_id: string | null;
  global_ids?: string[];     // floor-plane global track ids of this event's tracks (D-066), TENTATIVE
}

export interface Evidence { evidence_id: string; camera_id: string; frame_index: number | null; t_s: Num; kind: string }

export interface Claim {
  kind: string; text: string; camera_id: string | null; object_label: string | null; track_id: string | null;
  count: Num; t_s: Num; verdict: string | null; basis: string | null;
}

export interface Reasoning {
  backend: string; model: string; raw_text: string; description: string | null; uncertainty: string;
  latency_ms: Num; error: string | null; verdict: string | null; claims: Claim[]; evidence: Evidence[];
}

export interface Hop { hop: number; agent: string; action: string; message_type: string; ms_since_prev: Num }

export interface EventDetail {
  event: EventRow;
  candidate: Record<string, unknown>;
  trigger_rule: string;
  trigger_confidence: Num;
  evidence: Evidence[];
  routing: { route: string; reason_code: string; reason: string; fallback_from: string | null }[];
  reasoning: Reasoning[];
  hops: Hop[];
}

export interface Incident {
  incident_id: string; identity_status: string; same_object: boolean; cameras: string[]; rationale: string;
  events: EventRow[];
  global_ids?: string[];
}

/** [frame, label, x1, y1, x2, y2, track_id, global id or null (D-066)] */
export type Box = [number, string, number, number, number, number, string, (string | null)?];
export type Overlays = Record<string, Record<string, Box[]>>;

export interface MapData {
  cameras: { camera_id: string; x: number; y: number; heading_deg: number }[];
  region: [number, number][];
  points: { track_id: string; label: string; t_s: number; x: number; y: number }[];
  links: { incident_id: string; path: [number, number][]; rationale: string }[];
  source: string;
  every_n_frames: number;
  global_tracks: GlobalTrack[] | null;  // null: the run stored no floor-plane tracks
  ground_summary: Record<string, number> | null;
  ground_config: Record<string, unknown> | null;  // the gates the stored tracks were built with
}

export interface GlobalTrack {
  gid: string; label: string; cameras: string[]; identity_status: string; path: [number, number, number][];
}

export interface AgentStatus {
  agent: string; loop: string; state: string; detail: string; counters: Record<string, number>;
  metrics: Record<string, Num>;
}
export interface Agents {
  status: AgentStatus[];
  series: { wall_s: number; t: Num; agent: string; state: string; counters: Record<string, number> }[];
  playback_mode: string;
}

export interface RoutingRow {
  event_id: string; type: string; camera: string; t_start: number; route: string; reason_code: string; reason: string;
  fallback_from: string | null; latency_ms: Num; outcome: string | null;
}

export interface ChatAnswer {
  question: string; answer: string; source: string; no_records: boolean; retrieved: string[]; cited: string[];
  model_called: boolean; phraser: string | null; fallback_reason: string | null; notes: string[]; parsed: string[];
  sql: { purpose: string; sql: string; args: unknown[] }[]; total: Num;
  rows: { event_id: string; type: string; cameras: string[]; t_start: number; t_end: number; tracks: string[]; status: string }[];
  evidence: { camera_id: string; frame_index: number; t_s: number }[];
}

interface Common { file: string; machine: string | null; condition: string; suspend_ok: boolean | null }
export interface PerceptionRow extends Common {
  mode: string | null; device: string | null; batches: Num; detect_p50_ms: Num; detect_p99_ms: Num;
  images_per_s: Num; per_camera_fps: Record<string, Num>;
}
export interface LiveRow extends Common {
  slow_loop: string | null; device: string | null; local_model: string | null; detect_p50_ms: Num; detect_p99_ms: Num;
  dropped_total: Num; dropped_per_camera: Record<string, number> | null; decoded_total: Num; vlm_p50_ms: Num; vlm_p99_ms: Num;
  vlm_n: Num; local_latencies_ms: number[];
}
export interface BenchRow extends Common {
  model: string | null; n_calls: Num; n_ok: Num; n_structured: Num; cold_ms: Num; warm_p50_ms: Num;
  warm_min_ms: Num; warm_max_ms: Num; ollama_rss_mb_peak: Num;
}
export interface TriageRun { file: string; mode: string | null; condition: string; table: { priority: number; answered: number; sent: number }[] }
export interface Score {
  file: string; condition: string;
  per_type: { type: string; exhaustive: boolean; observations_labelled: number; observations_matched: number;
              predictions: number; unmatched_predictions: number; precision: [number, number] | null }[];
  incidents: { label_incident_id: string; shared_cameras: number;
               breakdown: { camera_id: string; label_event_id: string; pred_event_id: string | null; tiou: Num; passed: boolean }[] }[];
  incident_recall: [number, number] | null;
  detector: string | null;   // weights file of the scored recording (D-065); null when not traceable
  provenance: Record<string, unknown> | null;
  answer_key: { file: string; events: { event_id: string; type: string; camera_ids: string[]; t_start: number; t_end: number;
                                        object_ids: string[]; zone_id: string | null; notes: string | null }[] };
}

export class ApiError extends Error {
  constructor(public status: number, message: string, public kind = "http") { super(message); }
}

const cache = new Map<string, Promise<unknown>>();

export async function getJson<T>(url: string, fresh = false): Promise<T> {
  if (!fresh && cache.has(url)) return cache.get(url) as Promise<T>;
  const p = fetch(url).then(async (res) => {
    const body = await res.json().catch(() => ({ error: `HTTP ${res.status}`, type: "http" }));
    if (!res.ok) throw new ApiError(res.status, body.error ?? `HTTP ${res.status}`, body.type);
    return body as T;
  });
  cache.set(url, p);
  p.catch(() => cache.delete(url));
  return p;
}

export async function postJson<T>(url: string, body: unknown): Promise<T> {
  const res = await fetch(url, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });
  const data = await res.json().catch(() => ({ error: `HTTP ${res.status}` }));
  if (!res.ok) throw new ApiError(res.status, data.error ?? `HTTP ${res.status}`, data.type);
  return data as T;
}

export function invalidate(prefix: string) {
  for (const k of [...cache.keys()]) if (k.startsWith(prefix)) cache.delete(k);
}

export interface Loaded<T> { data: T | undefined; error: ApiError | Error | undefined; loading: boolean }

/** Fetch once per url (cached); `refreshMs` re-reads while a run is still recording. */
export function useApi<T>(url: string | null, refreshMs?: number): Loaded<T> {
  const [state, setState] = useState<Loaded<T>>({ data: undefined, error: undefined, loading: !!url });
  useEffect(() => {
    if (!url) { setState({ data: undefined, error: undefined, loading: false }); return; }
    let live = true;
    setState((s) => ({ ...s, loading: true }));
    const load = (fresh: boolean) => getJson<T>(url, fresh).then(
      (data) => live && setState({ data, error: undefined, loading: false }),
      (error) => live && setState({ data: undefined, error, loading: false }));
    load(false);
    const timer = refreshMs ? window.setInterval(() => load(true), refreshMs) : undefined;
    return () => { live = false; if (timer) window.clearInterval(timer); };
  }, [url, refreshMs]);
  return state;
}

// ------------------------------------------------------------------ the visualizer (/how, Step 5)
export interface HowChannel {
  name: string; message_type: string; from: string; to: string[]; capacity: number; policy: string; loop: string; note: string;
}
export interface TourChoice {
  event_id: string; type: string; camera: string; t_start: number; t_end: number; zone: string | null;
  verdict: string | null; tracks: string[]; hops: number; answer_key: string[];
}
export interface How {
  basis: {
    cameras: number | null; fps: number; scene_s: Num; candidates: number;
    local: { p50_ms: Num; n: number; models: string[] };
    options: { label: string; ms: number; file: string; condition: string | null }[];
  };
  topology: { agents: { agent: string; file: string }[]; channels: HowChannel[]; left_out: { name: string; why: string }[]; source: string };
  triage: {
    candidates: number; first: Record<string, number>; sent: number; after_send: Record<string, number>; verified: number;
    arrival: { sent: [number, number][]; answered: [number, number][]; dropped: [number, number][]; clock: string };
    priority: { priority: number; sent: number; answered: number }[]; source: string;
  };
  tour: { default: string | null; events: TourChoice[] };
  key_file: string;
}
export interface BusLog {
  channels: string[]; t: number[]; c: number[]; to: string[]; ok: number[]; ev: number[]; events: string[];
  span_s: Num; left_out: Record<string, number>; n: number; clock?: string;
}
export interface TourHop {
  hop: number; agent: string; action: string; message_type: string; message_id: string; ms_since_prev: Num;
  message: unknown; table: string | null; note: string | null;
}
export interface BBox { x1: number; y1: number; x2: number; y2: number }
export interface HowPerception {
  camera: string; frame: number; t_s: number; file: string | null;
  detections: { label: string; confidence: number; bbox: BBox }[] | null;
  tracks: { track_id: string; label: string; confidence: number; bbox: [number, number, number, number]; state: string }[];
  scene_state: Record<string, unknown> | null;
  filmstrip: { frame: number; t_s: number; tracks: { track_id: string; label: string; bbox: [number, number, number, number]; state: string }[] }[];
  detector: { weights: string | null; imgsz: Num; conf: Num; device: string | null; tracker: string | null; tracker_text: string | null; source: string } | null;
  timing: { file: string; device: string | null; detect_p50_ms: Num; detect_p99_ms: Num; machine: string | null; condition: string } | null;
}
export interface HowTrigger {
  config: Record<string, unknown> & { event_window_s: number };
  zones: Record<string, { zone_id: string; name: string | null; polygon: [number, number][] }[]>;
  tracks: { track_id: string; camera: string; label: string; t_first: number; t_last: number; n: number }[];
  zone_paths: Record<string, { camera: string; zone_id: string; points: [number, number, number, boolean][] }>;
  source: string;
}
export interface HowReasoning {
  json_mode: boolean | null; system_prompt: string | null; questions: Record<string, string>;
  image_long_edge_px: Num; max_frames: Num; verified_events: string[];
}
export interface HowMemory { tables: { table: string; rows: number }[]; db: string }
export interface HowCorrelation {
  config: Record<string, number>;
  incidents: { incident_id: string; rationale: string; identity_status: string; gap_s: Num; distance: Num }[];
  source: string;
}
