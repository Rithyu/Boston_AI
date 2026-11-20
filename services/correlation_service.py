"""Cross-camera geometry and incident grouping.

Two halves with different loop requirements:

  * `GroundProjector` is pure, cheap and synchronous. It maps a box's
    bottom-centre to the world ground plane using calibration.json
    homographies. The Trigger is per-camera and has no cross-camera rule
    (D-030), so only the correlator needs it.
  * `IncidentCorrelator` groups stored per-camera events into IncidentRecords
    on the slow loop. It is the only component that makes cross-camera claims.

Implementations: `services/correlation.py` (TransitionCorrelator, HomographyGroundProjector, D-037).

Every identity link produced here is IdentityStatus.TENTATIVE (rule 6). No
ground truth with globally consistent ids exists for Warehouse_026, and
the validated path requires a validation_ref, which this code cannot fabricate.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from models.messages import BoundingBox, EventRecord, IncidentRecord


class GroundProjector(ABC):
    @abstractmethod
    def to_world(self, camera_id: str, bbox: BoundingBox) -> tuple[float, float] | None:
        """World-plane (x, y) of the box's ground contact point, or None if
        the camera has no usable homography."""


class IncidentCorrelator(ABC):
    @abstractmethod
    def correlate(self, new_event: EventRecord, recent: Sequence[EventRecord]) -> IncidentRecord | None:
        """Return a TENTATIVE incident linking new_event to recent events, or None."""
