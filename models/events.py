"""Shared vocabulary: every enum used in messages, the database and annotations.

These values are persisted to SQLite and written in annotation files, so
renaming a member is a schema change. Add members; do not rename them.
"""

from enum import StrEnum


class AgentName(StrEnum):
    """Who produced a message. The six agents plus the non-agent producers."""

    PERCEPTION = "perception"
    TRIGGER = "trigger"
    ROUTER = "router"
    REASONER = "reasoner"
    MEMORY = "memory"
    VERIFIER = "verifier"
    # Non-agent producers. They are infrastructure or services, not agents.
    VIDEO_MANAGER = "video_manager"
    CORRELATION = "correlation"
    CHATBOT = "chatbot"
    DASHBOARD = "dashboard"
    EVALUATION = "evaluation"


class LoopSide(StrEnum):
    """Which loop a component runs on. See docs/ARCHITECTURE.md section 3."""

    FAST = "fast"  # per-frame, must never await anything slow
    SLOW = "slow"  # event-driven, may await VLMs, disk and network


class EventType(StrEnum):
    """Event types the Trigger can emit and annotators can label.

    The first four are the mechanisms labelled in data/annotations/wh026.json,
    together with OBJECT_DISAPPEARANCE (added D-030). wh026.json uses no
    CROSS_CAMERA_MOVEMENT events: cross-camera identity is labelled as an incident.
    """

    OBJECT_APPEARANCE = "object_appearance"
    ZONE_ENTRY = "zone_entry"
    CROSS_CAMERA_MOVEMENT = "cross_camera_movement"
    STATIONARY_OBJECT = "stationary_object"
    ZONE_EXIT = "zone_exit"
    OBJECT_INTERACTION = "object_interaction"
    VISUAL_CHANGE = "visual_change"
    OBJECT_DISAPPEARANCE = "object_disappearance"
    # Not a claim that anything happened. It is a scheduled look, and the
    # scorer excludes it (docs/TESTING.md).
    PERIODIC_KEYFRAME = "periodic_keyframe"


ZONE_EVENT_TYPES = frozenset({EventType.ZONE_ENTRY, EventType.ZONE_EXIT})


class EvidenceKind(StrEnum):
    FRAME = "frame"            # one frame of a source video, by index
    CLIP = "clip"              # a contiguous frame range of a source video
    IMAGE_FILE = "image_file"  # a materialised still (JPEG) on disk


class TrackState(StrEnum):
    ACTIVE = "active"
    LOST = "lost"


class RouteChoice(StrEnum):
    LOCAL = "local"
    CLOUD = "cloud"
    MORE_EVIDENCE = "more_evidence"  # wait, then decide again with more frames
    SKIP = "skip"                    # record only; no VLM call (budget, staleness)


class BackendKind(StrEnum):
    LOCAL = "local"
    CLOUD = "cloud"


class ClaimKind(StrEnum):
    OBSERVATION = "observation"  # directly visible, so it can be checked
    INFERENCE = "inference"      # interpretation beyond what is visible


class UncertaintyLevel(StrEnum):
    CONFIDENT = "confident"
    UNCERTAIN = "uncertain"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


class VerificationVerdict(StrEnum):
    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"
    UNCERTAIN = "uncertain"


class IdentityStatus(StrEnum):
    """Cross-camera identity. See rule 6.

    VALIDATED is only allowed together with a ground-truth reference that
    has globally consistent object ids. No such ground truth exists for
    Warehouse_026, so the system can only produce TENTATIVE there.
    """

    TENTATIVE = "tentative"
    VALIDATED = "validated"


class EventStatus(StrEnum):
    RECORDED = "recorded"  # stored from the Trigger, no routing yet
    ROUTED = "routed"
    SKIPPED = "skipped"    # router chose not to spend a VLM call
    REASONED = "reasoned"
    VERIFIED = "verified"
    FAILED = "failed"      # reasoning failed on every available backend


class AgentState(StrEnum):
    STARTING = "starting"
    RUNNING = "running"
    DEGRADED = "degraded"  # running, but dropping work or a backend is down
    STOPPED = "stopped"
    ERROR = "error"


class AnswerSource(StrEnum):
    NO_RECORDS = "no_records"      # retrieval found nothing; no model was called
    TEMPLATE = "template"          # deterministic listing of retrieved records
    LLM_GROUNDED = "llm_grounded"  # model wrote prose; citations were checked


class Severity(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
