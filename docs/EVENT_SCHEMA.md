# Event and message schema

## 1. Message envelope (`models/messages.py:Message`)

| Field | Meaning |
|---|---|
| `schema_version` | literal 1 |
| `message_id` | 32-hex uuid4, generated if absent |
| `camera_id` | camera the content is about; `"global"` for chat and global status. Multi-camera events: primary camera here, all cameras in `camera_ids` |
| `timestamp_unix` | **scene time**: `t0_unix + frame_index / fps`. Must be ≥ 2000-01-01 (catches media-seconds bugs) |
| `emitted_at_unix` | **wall time** the object was created: a timestamp, not for durations |
| `emitted_at_perf` | `time.perf_counter()` when created, in the creating process. **Every duration is a difference of these** (D-039); only differences within one process are meaningful |
| `source_agent` | producer; each message type restricts which agents may produce it |

All messages are frozen and `extra="forbid"`. Cross-field invariants are validators.

## 2. Messages

| Message | Producer | Key fields and invariants |
|---|---|---|
| ObjectDetection | perception | frame_index, bbox (x2>x1, y2>y1), label, class_id, confidence ∈ [0,1] |
| ObjectTrack | perception | track_id = `"<camera_id>:<int>"`, state active/lost, first_seen ≤ timestamp, hits ≥ 1 |
| FrameObservation | perception | frame_index, size, ingest_wall_unix, detections (same frame and camera), FRAME evidence |
| SceneState | perception | frame + tracks (same camera, unique ids) |
| EventCandidate | trigger | event_type, trigger_rule, reason, [t_start, t_end] ≤ timestamp, camera_ids ∋ camera_id, evidence ≥ 1, zone_id for zone events, identity_status required for cross-camera |
| RoutingDecision | router | route, reason_code, reason, inputs snapshot; retry_after_s iff MORE_EVIDENCE |
| ReasoningRequest | router | backend, 1–8 evidence refs, prompt_id, question, context_facts, deadline (wall) |
| ReasoningResult | reasoner | raw_text verbatim, claims (observation/inference), uncertainty, confidence (0-1, None = the model gave none; Phase 4), evidence sent, latency/cost (None = not measured), error `"<code>: <detail>"` ⇒ no claims. Several per event are allowed (fallback); each is immutable |
| VerificationResult | verifier | reasoning_result_id, verdict, per-claim checks; any unsupported ⇒ unsupported; no checks ⇒ uncertain |
| EventRecord | memory | candidate, routing, reasoning, verification as **separate** fields, cross-linked by id |
| IncidentRecord | correlation | ≥ 2 event_ids, identity_status; `validated` requires `validation_ref` |
| AgentStatus | any agent | state, counters, metrics (`None` = not measured) |
| ChatQuery | dashboard/chatbot | text, EventQuery filters |
| ChatResponse | chatbot | answer_source; cited ⊆ retrieved; NO_RECORDS carries nothing; other sources must cite |

Value objects: BoundingBox, EvidenceRef, Claim, ClaimCheck, RoutingInputs,
RoutingContext, EventQuery, TrackFacts.

**EvidenceRef.** `kind` frame | clip | image_file; `uri` is a repo-relative
path; FRAME needs `frame_index` and t_start = t_end; CLIP needs
`frame_end_index > frame_index`.

## 3. Event types (`models/events.py:EventType`)

`object_appearance`, `zone_entry`, `cross_camera_movement`,
`stationary_object`, `zone_exit`, `object_interaction`, `visual_change`,
`object_disappearance`, `periodic_keyframe` (not labellable, not scored).

`cross_camera_movement` needs two or more cameras. The Trigger is per-camera and
cannot emit it; only the correlation service makes cross-camera claims, as
incident links. The `wh026.json` clip set uses no `cross_camera_movement` events (see TESTING.md).

## 4. Labelled-event file (`data/annotations/schema.json`)

```json
{
  "schema_version": 1,
  "clip_set_id": "wh026_first60s",
  "site": "Warehouse_026",
  "t0_unix": 1767225600.0,
  "duration_s": 60.0,
  "cameras": [{ "camera_id": "Camera_0000", "video": "...", "fps": 10.0,
                "world_xy": [x, y], "heading_deg": 0-360,
                "zones": [{ "zone_id": "...", "name": "...", "polygon": [[x,y], ...≥3] }] }],
  "events":   [{ "event_id": "...", "type": "...", "source": "manual",
                 "camera_ids": [...], "t_start": s, "t_end": s, "object_ids": [...],
                 "zone_id": null | "...", "severity": "low|medium|high",
                 "truncated": false }],
  "incidents": [{ "incident_id": "...", "event_ids": [≥2], "same_object": true,
                  "identity_status": "tentative|validated" }]
}
```

- `identity_status` has the same name and the same two words as the system's `identity_status`
  (`models/events.py:IdentityStatus`). The values are statuses, not a confidence, and one
  vocabulary means a label and a prediction are never compared across different words. `validated` means checked against ground truth with
  globally consistent ids; this scene has none, so labels use `tentative`.
- `truncated` (optional, default false): the clip boundary cuts the event, so its duration is
  unknown. Excluded from duration-accuracy metrics (docs/TESTING.md).

- Times are seconds after `t0_unix` (clip time). `t_end > t_start`, `t_end ≤ duration_s`.
- `t0_unix` is a chosen constant. The source has no wall-clock time, so any fixed value works,
  as long as it is never changed after a run has been scored.
- Zone polygons are image pixels at **1280x720**.
- `world_xy`/`heading_deg`: derive from calibration extrinsics (Phase 1 script). `coordinates`
  and `direction` in calibration.json are empty for this scene.
- `object_ids` are annotator names (`person_A`), not tracker ids.
- The runtime sees only cameras and zones (`SceneConfig`). Events and incidents are for evaluation only.

### Labelling guidance for wh026.json
- Choose events whose object is a COCO class (most reliably `person`). The detector has no
  pallet/forklift class, so a stationary pallet is detectable only through the visual-change rule.
- Make intervals tight and honest: start = first frame the event is visible, end = the frame it is complete.
- Label every event on exactly one camera. A cross-camera hand-off is an incident that links
  per-camera events (`object_disappearance` in one view, `object_appearance` in another, within a
  few seconds), not a multi-camera event.
