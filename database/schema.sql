-- Memory store schema, version 2. Applied by EventRepository.apply_schema().
-- v2 (2026-12-07, Review Phase 2 Step 1) is add-only over v1: no v1 column or constraint changed.
-- No v1 database was ever created (D-042), so there is no migration path to maintain.
-- Times: *_unix columns are scene time unless the name says wall.
-- Enum-valued columns use CHECK constraints that mirror models/events.py.

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS schema_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
INSERT OR IGNORE INTO schema_meta(key, value) VALUES ('schema_version', '2');

-- One row per execution. Every metric and track is tied to a run, which
-- gives each reported figure its provenance (rule 8).
CREATE TABLE IF NOT EXISTS runs (
    run_id          TEXT PRIMARY KEY,
    started_wall    REAL NOT NULL,
    ended_wall      REAL,
    clip_set_id     TEXT NOT NULL,
    playback_mode   TEXT NOT NULL CHECK (playback_mode IN ('realtime', 'stepped')),
    config_json     TEXT NOT NULL,   -- Settings.safe_dump(): secrets excluded
    code_version    TEXT             -- git sha if available
);

CREATE TABLE IF NOT EXISTS metrics (
    run_id       TEXT NOT NULL REFERENCES runs(run_id),
    name         TEXT NOT NULL,     -- e.g. perception.latency_ms.p50
    value        REAL NOT NULL,     -- only measured values are inserted; absent row = not measured
    unit         TEXT NOT NULL,
    n_samples    INTEGER NOT NULL CHECK (n_samples >= 1),
    collected_wall REAL NOT NULL,
    PRIMARY KEY (run_id, name)
);

-- ---------------------------------------------------------------- tracks
CREATE TABLE IF NOT EXISTS tracks (
    run_id          TEXT NOT NULL REFERENCES runs(run_id),
    track_id        TEXT NOT NULL,          -- '<camera_id>:<int>'
    camera_id       TEXT NOT NULL,
    label           TEXT NOT NULL,
    first_seen_unix REAL NOT NULL,
    last_seen_unix  REAL NOT NULL,
    max_confidence  REAL NOT NULL CHECK (max_confidence BETWEEN 0 AND 1),
    n_observations  INTEGER NOT NULL CHECK (n_observations >= 1),
    PRIMARY KEY (run_id, track_id),
    CHECK (last_seen_unix >= first_seen_unix),
    CHECK (track_id LIKE camera_id || ':%')
);

CREATE TABLE IF NOT EXISTS track_observations (
    run_id      TEXT NOT NULL,
    track_id    TEXT NOT NULL,
    t_unix      REAL NOT NULL,
    frame_index INTEGER NOT NULL CHECK (frame_index >= 0),
    x1 REAL NOT NULL, y1 REAL NOT NULL, x2 REAL NOT NULL, y2 REAL NOT NULL,
    confidence  REAL NOT NULL CHECK (confidence BETWEEN 0 AND 1),
    state       TEXT NOT NULL CHECK (state IN ('active', 'lost')),
    track_json  TEXT NOT NULL,   -- v2: the full ObjectTrack, so TrackFacts round-trip exactly (label, hits, first_seen)
    PRIMARY KEY (run_id, track_id, frame_index),
    FOREIGN KEY (run_id, track_id) REFERENCES tracks(run_id, track_id),
    CHECK (x2 > x1 AND y2 > y1)
);
CREATE INDEX IF NOT EXISTS ix_obs_time ON track_observations(run_id, t_unix);

-- -------------------------------------------------------------- evidence
CREATE TABLE IF NOT EXISTS evidence (
    evidence_id     TEXT PRIMARY KEY,
    kind            TEXT NOT NULL CHECK (kind IN ('frame', 'clip', 'image_file')),
    camera_id       TEXT NOT NULL,
    uri             TEXT NOT NULL,
    frame_index     INTEGER,
    frame_end_index INTEGER,
    t_start_unix    REAL NOT NULL,
    t_end_unix      REAL NOT NULL,
    derived_from    TEXT REFERENCES evidence(evidence_id), -- IMAGE_FILE persisted from a FRAME
    CHECK (t_end_unix >= t_start_unix),
    CHECK (kind <> 'frame' OR (frame_index IS NOT NULL AND frame_end_index IS NULL)),
    CHECK (kind <> 'clip'  OR (frame_index IS NOT NULL AND frame_end_index > frame_index))
);

-- ---------------------------------------------------------------- events
CREATE TABLE IF NOT EXISTS events (
    event_id           TEXT PRIMARY KEY,   -- = EventCandidate.message_id
    run_id             TEXT NOT NULL REFERENCES runs(run_id),
    event_type         TEXT NOT NULL CHECK (event_type IN (
                          'object_appearance','zone_entry','cross_camera_movement','stationary_object',
                          'zone_exit','object_interaction','visual_change','object_disappearance',
                          'periodic_keyframe')),
    status             TEXT NOT NULL CHECK (status IN (
                          'recorded','routed','skipped','reasoned','verified','failed')),
    primary_camera_id  TEXT NOT NULL,
    t_start_unix       REAL NOT NULL,
    t_end_unix         REAL NOT NULL,
    detected_unix      REAL NOT NULL,      -- candidate timestamp_unix (scene time the rule fired)
    trigger_rule       TEXT NOT NULL,
    trigger_reason     TEXT NOT NULL,
    trigger_confidence REAL NOT NULL CHECK (trigger_confidence BETWEEN 0 AND 1),
    priority           INTEGER NOT NULL CHECK (priority BETWEEN 0 AND 9),
    zone_id            TEXT,
    identity_status    TEXT CHECK (identity_status IN ('tentative', 'validated')),
    validation_ref     TEXT,
    candidate_json     TEXT NOT NULL,      -- full EventCandidate, for lossless reconstruction
    created_wall       REAL NOT NULL,
    CHECK (t_end_unix >= t_start_unix),
    CHECK (event_type NOT IN ('zone_entry','zone_exit') OR zone_id IS NOT NULL),
    CHECK (event_type <> 'cross_camera_movement' OR identity_status IS NOT NULL),
    CHECK (identity_status IS NOT 'validated' OR validation_ref IS NOT NULL)
);
CREATE INDEX IF NOT EXISTS ix_events_time ON events(t_start_unix);
CREATE INDEX IF NOT EXISTS ix_events_type ON events(event_type);

CREATE TABLE IF NOT EXISTS event_cameras (
    event_id  TEXT NOT NULL REFERENCES events(event_id),
    camera_id TEXT NOT NULL,
    PRIMARY KEY (event_id, camera_id)
);

CREATE TABLE IF NOT EXISTS event_objects (
    event_id TEXT NOT NULL REFERENCES events(event_id),
    track_id TEXT NOT NULL,
    PRIMARY KEY (event_id, track_id)
);

CREATE TABLE IF NOT EXISTS event_evidence (
    event_id    TEXT NOT NULL REFERENCES events(event_id),
    evidence_id TEXT NOT NULL REFERENCES evidence(evidence_id),
    PRIMARY KEY (event_id, evidence_id)
);

-- Rule 4: an event must keep at least one evidence reference. The repository
-- inserts event + evidence in one transaction; this trigger stops evidence
-- links from being deleted out from under an event.
CREATE TRIGGER IF NOT EXISTS trg_event_evidence_keep
BEFORE DELETE ON event_evidence
WHEN (SELECT COUNT(*) FROM event_evidence WHERE event_id = OLD.event_id) <= 1
BEGIN
    SELECT RAISE(ABORT, 'an event must keep at least one evidence reference');
END;

-- ------------------------------------------------------- routing/reasoning
CREATE TABLE IF NOT EXISTS routing_decisions (
    decision_id   TEXT PRIMARY KEY,
    event_id      TEXT NOT NULL REFERENCES events(event_id),
    route         TEXT NOT NULL CHECK (route IN ('local','cloud','more_evidence','skip')),
    reason_code   TEXT NOT NULL,
    reason        TEXT NOT NULL,
    inputs_json   TEXT NOT NULL,
    fallback_from TEXT CHECK (fallback_from IN ('local','cloud','more_evidence','skip')),
    decided_wall  REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_routing_event ON routing_decisions(event_id);

CREATE TABLE IF NOT EXISTS reasoning_results (
    result_id     TEXT PRIMARY KEY,
    event_id      TEXT NOT NULL REFERENCES events(event_id),
    request_id    TEXT NOT NULL,
    backend       TEXT NOT NULL CHECK (backend IN ('local','cloud')),
    model         TEXT NOT NULL,
    raw_text      TEXT NOT NULL,          -- verbatim model output
    description   TEXT,
    claims_json   TEXT NOT NULL,
    uncertainty   TEXT NOT NULL CHECK (uncertainty IN ('confident','uncertain','insufficient_evidence')),
    confidence    REAL CHECK (confidence IS NULL OR (confidence >= 0 AND confidence <= 1)),  -- NULL = model gave none
    latency_ms    REAL,                   -- NULL = not measured
    input_tokens  INTEGER,
    output_tokens INTEGER,
    cost_usd      REAL,                   -- NULL = not measured
    error         TEXT,
    created_wall  REAL NOT NULL
);

-- Reasoning is immutable once written (section 5: "never edit the reasoning").
CREATE TRIGGER IF NOT EXISTS trg_reasoning_immutable
BEFORE UPDATE ON reasoning_results
BEGIN
    SELECT RAISE(ABORT, 'reasoning results are immutable');
END;

CREATE TABLE IF NOT EXISTS verification_results (
    verification_id     TEXT PRIMARY KEY,
    reasoning_result_id TEXT NOT NULL REFERENCES reasoning_results(result_id),
    event_id            TEXT NOT NULL REFERENCES events(event_id),
    verdict             TEXT NOT NULL CHECK (verdict IN ('supported','unsupported','uncertain')),
    checks_json         TEXT NOT NULL,
    checked_against_json TEXT NOT NULL,
    created_wall        REAL NOT NULL
);

-- -------------------------------------------------------------- incidents
CREATE TABLE IF NOT EXISTS incidents (
    incident_id     TEXT PRIMARY KEY,
    run_id          TEXT NOT NULL REFERENCES runs(run_id),
    same_object     INTEGER NOT NULL CHECK (same_object IN (0, 1)),
    identity_status TEXT NOT NULL CHECK (identity_status IN ('tentative', 'validated')),
    validation_ref  TEXT,
    rationale       TEXT NOT NULL,
    created_wall    REAL NOT NULL,
    -- Rule 6: validated only with a ground-truth reference.
    CHECK (identity_status = 'tentative' OR validation_ref IS NOT NULL)
);

CREATE TABLE IF NOT EXISTS incident_events (
    incident_id TEXT NOT NULL REFERENCES incidents(incident_id),
    event_id    TEXT NOT NULL REFERENCES events(event_id),
    PRIMARY KEY (incident_id, event_id)
);

-- --------------------------------------------------------- scene summaries
CREATE TABLE IF NOT EXISTS scene_summaries (
    run_id        TEXT NOT NULL REFERENCES runs(run_id),
    camera_id     TEXT NOT NULL,
    window_start_unix REAL NOT NULL,
    window_end_unix   REAL NOT NULL,
    counts_json   TEXT NOT NULL,
    summary_text  TEXT NOT NULL,
    source        TEXT NOT NULL CHECK (source IN ('deterministic', 'vlm')),
    PRIMARY KEY (run_id, camera_id, window_start_unix),
    CHECK (window_end_unix > window_start_unix)
);

-- ===================================================================== v2 additions
-- Chat and dashboard queries filter on camera and time (PHASES Phase 5 step 1).
CREATE INDEX IF NOT EXISTS ix_event_cameras_camera ON event_cameras(camera_id, event_id);
CREATE INDEX IF NOT EXISTS ix_events_run_time ON events(run_id, t_start_unix);
CREATE INDEX IF NOT EXISTS ix_events_camera_time ON events(primary_camera_id, t_start_unix);
CREATE INDEX IF NOT EXISTS ix_tracks_camera ON tracks(run_id, camera_id);
CREATE INDEX IF NOT EXISTS ix_reasoning_event ON reasoning_results(event_id);
CREATE INDEX IF NOT EXISTS ix_verification_event ON verification_results(event_id);
CREATE INDEX IF NOT EXISTS ix_incident_events_event ON incident_events(event_id);

-- The full message behind every routing, reasoning, verification and incident row, as events.candidate_json
-- already does for candidates: the relational columns serve SQL, the JSON reconstructs the exact message.
-- Insert-only, like the rows it mirrors.
CREATE TABLE IF NOT EXISTS message_json (
    message_id   TEXT PRIMARY KEY,
    run_id       TEXT NOT NULL REFERENCES runs(run_id),
    message_type TEXT NOT NULL CHECK (message_type IN (
                    'RoutingDecision','ReasoningResult','VerificationResult','IncidentRecord')),
    event_id     TEXT,             -- NULL for incidents
    json         TEXT NOT NULL,
    created_wall REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_message_json_event ON message_json(event_id, message_type);

CREATE TRIGGER IF NOT EXISTS trg_message_json_immutable
BEFORE UPDATE ON message_json
BEGIN
    SELECT RAISE(ABORT, 'stored messages are immutable');
END;

-- A run made replayable from one database (the "How it works" visualizer, Agent Activity):
-- the bus log, per-event traces and agent heartbeats, written by infrastructure/run_recorder.py.
CREATE TABLE IF NOT EXISTS bus_log (
    run_id          TEXT NOT NULL REFERENCES runs(run_id),
    seq             INTEGER NOT NULL,
    topic           TEXT NOT NULL,
    consumer        TEXT NOT NULL,
    message_id      TEXT NOT NULL,
    message_type    TEXT NOT NULL,
    source_agent    TEXT NOT NULL,
    camera_id       TEXT NOT NULL,
    timestamp_unix  REAL NOT NULL,    -- scene time
    emitted_at_perf REAL NOT NULL,    -- process-local; meaningful only as differences within this run
    published_perf  REAL NOT NULL,
    event_id        TEXT,
    accepted        INTEGER NOT NULL CHECK (accepted IN (0, 1)),
    PRIMARY KEY (run_id, seq)
);

CREATE TABLE IF NOT EXISTS trace_hops (
    run_id        TEXT NOT NULL REFERENCES runs(run_id),
    event_id      TEXT NOT NULL,
    hop_index     INTEGER NOT NULL CHECK (hop_index >= 0),
    agent         TEXT NOT NULL,
    action        TEXT NOT NULL,
    message_id    TEXT NOT NULL,
    message_type  TEXT NOT NULL,
    perf          REAL NOT NULL,
    ms_since_prev REAL,               -- NULL for the first hop
    PRIMARY KEY (run_id, event_id, hop_index)
);

CREATE TABLE IF NOT EXISTS agent_status_log (
    run_id          TEXT NOT NULL REFERENCES runs(run_id),
    seq             INTEGER NOT NULL,
    agent           TEXT NOT NULL,
    loop            TEXT NOT NULL,
    state           TEXT NOT NULL,
    detail          TEXT NOT NULL,
    counters_json   TEXT NOT NULL,
    metrics_json    TEXT NOT NULL,    -- a metric not collected is null, never 0
    emitted_at_unix REAL NOT NULL,    -- wall time
    scene_unix      REAL,             -- scene time when sampled; NULL before the first frame
    PRIMARY KEY (run_id, seq)
);

-- Named JSON documents attached to a run: the routing log, the run report, the run condition and machine.
CREATE TABLE IF NOT EXISTS run_artifacts (
    run_id       TEXT NOT NULL REFERENCES runs(run_id),
    name         TEXT NOT NULL,
    json         TEXT NOT NULL,
    created_wall REAL NOT NULL,
    PRIMARY KEY (run_id, name)
);
