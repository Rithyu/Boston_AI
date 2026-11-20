"""Ground-truth / scene-configuration models. They mirror data/annotations/schema.json.

JSON Schema validates each field's shape. These models also check the
cross-references JSON Schema cannot express: event camera_ids exist,
zone_ids exist on those cameras, incident event_ids exist, and intervals
lie inside the clip.

Runtime agents may read only `SceneConfig` (cameras and zones). Labelled
events and incidents are read only by evaluation code. The AnnotationSource
interface (infrastructure/annotations.py) enforces that split, so labels
cannot leak into the system under test.

Times in this file are seconds relative to t0_unix (clip time). The scorer
converts predicted unix times with `t_rel = t_unix - t0_unix`.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, model_validator

from models.events import ZONE_EVENT_TYPES, EventType, IdentityStatus, Severity

_Id = Annotated[str, Field(pattern=r"^[A-Za-z0-9_\-]{1,64}$")]
_Point = Annotated[list[Annotated[float, Field(ge=0)]], Field(min_length=2, max_length=2)]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Zone(_Strict):
    zone_id: _Id
    name: str = Field(min_length=1, max_length=128)
    polygon: list[_Point] = Field(min_length=3, description="Image pixels at working resolution, (x, y)")


class CameraSpec(_Strict):
    camera_id: _Id
    video: str = Field(min_length=1, description="Repo-relative path to the working-set video")
    fps: float = Field(gt=0)
    world_xy: Annotated[list[float], Field(min_length=2, max_length=2)]
    heading_deg: float = Field(ge=0, lt=360)
    zones: list[Zone] = Field(default_factory=list)

    @model_validator(mode="after")
    def _unique_zones(self) -> CameraSpec:
        ids = [z.zone_id for z in self.zones]
        if len(ids) != len(set(ids)):
            raise ValueError(f"duplicate zone_id on {self.camera_id}")
        return self


class SceneConfig(_Strict):
    """The part of a clip set that the running system is allowed to see."""

    clip_set_id: _Id
    site: str = Field(min_length=1)
    t0_unix: float = Field(ge=946_684_800)
    duration_s: float = Field(gt=0)
    cameras: list[CameraSpec] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_cameras(self) -> SceneConfig:
        ids = [c.camera_id for c in self.cameras]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate camera_id")
        return self

    def camera(self, camera_id: str) -> CameraSpec:
        for c in self.cameras:
            if c.camera_id == camera_id:
                return c
        raise KeyError(camera_id)


class LabelledEvent(_Strict):
    event_id: _Id
    type: EventType
    source: Literal["manual", "derived_from_ground_truth"]
    camera_ids: list[_Id] = Field(min_length=1)
    t_start: float = Field(ge=0)
    t_end: float = Field(ge=0)
    object_ids: list[_Id] = Field(default_factory=list)
    zone_id: _Id | None = None
    severity: Severity
    notes: str | None = None
    truncated: StrictBool = Field(  # strict: JSON Schema rejects "yes", so the model must too
        default=False,
        description="The clip boundary cuts this event (it starts before the clip or ends after it), so "
                    "its true duration is unknown. Still scored for hits; excluded from duration-accuracy metrics.",
    )

    @model_validator(mode="after")
    def _shape(self) -> LabelledEvent:
        if self.t_end <= self.t_start:
            raise ValueError(f"{self.event_id}: t_end must be > t_start (intervals have positive length)")
        if self.type in ZONE_EVENT_TYPES and self.zone_id is None:
            raise ValueError(f"{self.event_id}: {self.type.value} requires zone_id")
        if self.type is EventType.CROSS_CAMERA_MOVEMENT and len(self.camera_ids) < 2:
            raise ValueError(f"{self.event_id}: cross_camera_movement requires at least two camera_ids")
        if len(set(self.camera_ids)) != len(self.camera_ids):
            raise ValueError(f"{self.event_id}: camera_ids must be unique")
        if self.type is EventType.PERIODIC_KEYFRAME:
            raise ValueError(f"{self.event_id}: periodic_keyframe is not a labellable event")
        return self


class LabelledIncident(_Strict):
    incident_id: _Id
    event_ids: list[_Id] = Field(min_length=2)
    same_object: bool
    # One vocabulary with the system side (models/events.py:IdentityStatus): tentative | validated.
    identity_status: IdentityStatus


class ClipSet(SceneConfig):
    """A full annotation file: scene configuration plus labels."""

    schema_version: Literal[1] = 1
    events: list[LabelledEvent] = Field(default_factory=list)
    incidents: list[LabelledIncident] = Field(default_factory=list)

    @model_validator(mode="after")
    def _references(self) -> ClipSet:
        cams = {c.camera_id: {z.zone_id for z in c.zones} for c in self.cameras}
        event_ids: set[str] = set()
        for e in self.events:
            if e.event_id in event_ids:
                raise ValueError(f"duplicate event_id {e.event_id}")
            event_ids.add(e.event_id)
            for cid in e.camera_ids:
                if cid not in cams:
                    raise ValueError(f"{e.event_id}: unknown camera {cid}")
            if e.zone_id is not None and not any(e.zone_id in cams[c] for c in e.camera_ids):
                raise ValueError(f"{e.event_id}: zone {e.zone_id} not defined on its cameras")
            if e.t_end > self.duration_s:
                raise ValueError(f"{e.event_id}: t_end beyond duration_s")
        seen_inc: set[str] = set()
        for inc in self.incidents:
            if inc.incident_id in seen_inc:
                raise ValueError(f"duplicate incident_id {inc.incident_id}")
            seen_inc.add(inc.incident_id)
            for eid in inc.event_ids:
                if eid not in event_ids:
                    raise ValueError(f"{inc.incident_id}: unknown event {eid}")
        return self

    def scene(self) -> SceneConfig:
        return SceneConfig(
            clip_set_id=self.clip_set_id,
            site=self.site,
            t0_unix=self.t0_unix,
            duration_s=self.duration_s,
            cameras=self.cameras,
        )
