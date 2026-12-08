"""All configuration comes from environment variables with prefix VS_ (rule 9).

A local .env file is read if present, and .env is git-ignored. Secrets are
SecretStr, so repr/str/model_dump show '**********'. `safe_dump()` is the
only form ever logged or written to a report, and it drops secrets entirely.

Paths (D-017). Every path is resolved HERE, once. No other module builds a path.
  * VS_DATA_ROOT must be absolute. Relative paths would resolve against the
    working directory, so pytest, Streamlit and main.py could disagree.
  * Data paths (videos, weights, outputs) are stored relative to data_root
    and resolved with `data_path()`. Annotation JSON and EvidenceRef.uri
    hold data-root-relative POSIX paths (`data_rel()`), never absolute ones.
  * Repo paths (annotations, rule files) are relative to PROJECT_ROOT, the
    directory of this file, never the working directory (`repo_path()`).
"""

from __future__ import annotations

from pathlib import Path, PurePosixPath
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent


class PathOutsideDataRoot(ValueError):
    pass


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="VS_",
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        env_parse_none_str="none",  # VAR=none sets an optional field to None (e.g. escalation off)
        extra="ignore",
        frozen=True,
    )

    # ---- data root and data-relative paths -------------------------------
    data_root: Path = PROJECT_ROOT / "data"
    raw_subdir: str = "raw/MTMC_Tracking_2026/test/Warehouse_026"
    proc_subdir: str = "proc/wh026_60s_5fps"
    weights_subpath: str = "weights/yoloe-11s-wh026.pt"  # D-065; yolo11n.pt stays selectable
    annotated_subdir: str = "proc/annotated"
    scenestates_subdir: str = "proc/scenestates"
    reference_run: str | None = Field(
        default=None, description="Recorded SceneState run (a directory name under scenestates_subdir) that the "
                                  "needs_data integration tests replay. None = the newest stepped_* run. The Windows "
                                  "runs were stepped_20261119-232536; each machine records its own")
    candidates_subdir: str = "proc/candidates"
    reports_subdir: str = "proc/reports"
    db_subpath: str = "proc/memory.db"
    evidence_subdir: str = "proc/evidence"

    # ---- repo-relative paths ---------------------------------------------
    clip_set_file: str = "data/annotations/wh026.json"
    triggers_file: str = "config/triggers.yaml"
    tracker_config: str = "config/bytetrack_wh026.yaml"  # repo path, or an Ultralytics built-in name

    # ---- working set ------------------------------------------------------
    source_width: int = Field(default=1920, gt=0, description="Resolution calibration.json was computed at")
    source_height: int = Field(default=1080, gt=0)
    working_fps: float = Field(default=5.0, gt=0, description="Scoring sampling rate per camera in stepped mode (D-031); not a realtime throughput target")
    working_width: int = Field(default=1280, gt=0)
    working_height: int = Field(default=720, gt=0)
    working_duration_s: float = Field(default=60.0, gt=0)
    calibration_file: str = "calibration.json"  # inside raw dir
    t0_unix: float = Field(
        default=1_767_225_600.0, ge=946_684_800,
        description="Scene time of frame 0 (2026-01-01T00:00:00Z). wh026.json must use the same value.",
    )

    # ---- playback: stepped for all scoring runs, realtime for demos only ---
    playback_mode: Literal["realtime", "stepped"] = "stepped"
    playback_speed: float = Field(default=1.0, gt=0)

    # ---- perception ----------------------------------------------------------
    detector_imgsz: int = Field(default=640, ge=160, le=1280)
    detector_conf: float = Field(default=0.25, ge=0, le=1)
    detector_device: Literal["cpu", "mps", "cuda"] = Field(
        default="cpu", description="cpu everywhere; mps on Apple Silicon; cuda on NVIDIA. An unavailable device fails "
                                   "loudly at detector start, never silently falls back (services/detector.py)")
    detector_torch_threads: int | None = Field(default=None, ge=1, description="None = torch default")

    # ---- local VLM (Ollama-compatible) ---------------------------------------
    vlm_local_base_url: str = "http://127.0.0.1:11434"
    vlm_local_model: str = "moondream:1.8b"  # owner choice 2026-11-20 (D-020, smaller than qwen2.5vl:3b)
    vlm_local_timeout_s: float = Field(default=120.0, gt=0)
    vlm_local_num_thread: int | None = Field(default=None, ge=1, description="Caps Ollama CPU threads to protect the fast loop")
    # moondream:1.8b has a 2048-token context: one 512 px frame is ~730 tokens, four are refused; and it cannot
    # follow the JSON schema. Owner choice 2026-11-20: one frame, plain text (D-041).
    vlm_local_max_images: int = Field(default=1, ge=1, le=8, description="Frames per local call (<= vlm_max_frames_per_event)")
    vlm_local_json: bool = Field(default=False, description="Ask the local model for the JSON schema (False = plain text)")

    # ---- cloud VLM: Gemini Flash-class first (D-021) --------------------------
    vlm_cloud_provider: Literal["none", "gemini"] = "none"
    vlm_cloud_model: str | None = Field(default="gemini-flash-latest", description="The alias, not a pinned version: pinned ids retire (gemini-3.6-flash retired 2026-11-19). Run reports log the modelVersion the API returns (D-043)")
    vlm_cloud_api_key: SecretStr | None = None
    vlm_cloud_timeout_s: float = Field(default=60.0, gt=0)
    vlm_cloud_price_in_per_mtok_usd: float | None = Field(default=None, ge=0)
    vlm_cloud_price_out_per_mtok_usd: float | None = Field(default=None, ge=0)
    vlm_image_long_edge_px: int = Field(default=512, ge=64, le=2048, description="Keyframes are downscaled before sending")
    vlm_max_frames_per_event: int = Field(default=4, ge=1, le=8)
    vlm_frame_strategy: Literal["evidence_plus_uniform", "uniform"] = Field(
        default="evidence_plus_uniform", description="services/frame_selection.py")
    vlm_cloud_retries: int = Field(default=1, ge=0, description="PHASES Phase 4 step 7: retry once, then fall back")

    # ---- routing budget -------------------------------------------------------
    router_max_cloud_calls_per_run: int | None = Field(default=20, ge=0)
    router_max_cost_usd_per_run: float | None = Field(default=1.0, ge=0)
    router_max_candidate_age_s: float = Field(default=30.0, gt=0)

    # ---- triage (D-040; values set by the owner 2026-11-20) -------------------
    router_min_trigger_confidence: float = Field(
        default=0.40, ge=0, le=1, description="Quality gate G: below it a candidate is recorded but gets no VLM call")
    router_coalesce_window_s: float = Field(
        default=10.0, ge=0, description="W: one call per track per window, unless the new candidate is more urgent")
    router_escalate_max_priority: int | None = Field(
        default=1, ge=0, le=9, description="Escalate an uncertain local result to the cloud for candidates at this "
                                           "priority or more urgent (owner: 1 = zone events, 2026-11-20). None = off")

    # ---- orchestration (Phase 3; values set by the owner 2026-11-20, D-038) ----
    status_interval_s: float = Field(default=1.0, gt=0, description="AgentStatus heartbeat period per agent")
    memory_short_term_s: float = Field(default=30.0, gt=0, description="Bounded short-term SceneState history per camera")
    bus_log_capacity: int = Field(default=20_000, ge=1, description="Bounded structured message log (oldest evicted)")

    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    @field_validator("data_root")
    @classmethod
    def _absolute(cls, v: Path) -> Path:
        if not v.is_absolute():
            raise ValueError(f"VS_DATA_ROOT must be an absolute path, got {v!s}")
        return v.resolve()

    # ---- resolution -------------------------------------------------------

    def data_path(self, rel: str | PurePosixPath) -> Path:
        """Absolute path for a data-root-relative path."""
        p = PurePosixPath(str(rel).replace("\\", "/"))
        if p.is_absolute() or (len(str(rel)) > 1 and str(rel)[1] == ":"):
            raise ValueError(f"expected a data-root-relative path, got {rel}")
        return (self.data_root / Path(*p.parts)).resolve()

    def data_rel(self, p: Path) -> str:
        """POSIX path relative to data_root. Raises if p lies outside it."""
        try:
            return Path(p).resolve().relative_to(self.data_root).as_posix()
        except ValueError as e:
            raise PathOutsideDataRoot(f"{p} is not under data root {self.data_root}") from e

    def repo_path(self, rel: str) -> Path:
        return (PROJECT_ROOT / rel).resolve()

    @property
    def raw_dir(self) -> Path:
        return self.data_path(self.raw_subdir)

    @property
    def raw_videos_dir(self) -> Path:
        return self.raw_dir / "videos"

    @property
    def calibration_path(self) -> Path:
        return self.raw_dir / self.calibration_file

    @property
    def proc_dir(self) -> Path:
        return self.data_path(self.proc_subdir)

    @property
    def weights_path(self) -> Path:
        return self.data_path(self.weights_subpath)

    @property
    def annotated_dir(self) -> Path:
        return self.data_path(self.annotated_subdir)

    @property
    def scenestates_dir(self) -> Path:
        return self.data_path(self.scenestates_subdir)

    @property
    def reference_run_dir(self) -> Path | None:
        """The recorded run the integration tests replay, or None if none is recorded on this machine."""
        if self.reference_run:
            return self.scenestates_dir / self.reference_run
        runs = sorted(self.scenestates_dir.glob("stepped_*")) if self.scenestates_dir.is_dir() else []
        runs = [r for r in runs if (r / "meta.json").is_file()]
        return runs[-1] if runs else None

    @property
    def candidates_dir(self) -> Path:
        return self.data_path(self.candidates_subdir)

    @property
    def reports_dir(self) -> Path:
        return self.data_path(self.reports_subdir)

    @property
    def db_path(self) -> Path:
        return self.data_path(self.db_subpath)

    @property
    def evidence_dir(self) -> Path:
        return self.data_path(self.evidence_subdir)

    @property
    def clip_set_path(self) -> Path:
        return self.repo_path(self.clip_set_file)

    @property
    def triggers_path(self) -> Path:
        return self.repo_path(self.triggers_file)

    @property
    def tracker_config_resolved(self) -> str:
        """Repo file if it exists, otherwise the name passes through to Ultralytics' built-ins."""
        p = self.repo_path(self.tracker_config)
        return str(p) if p.is_file() else self.tracker_config

    def video_path(self, camera_id: str) -> Path:
        return self.proc_dir / f"{camera_id}.mp4"

    def safe_dump(self) -> dict[str, object]:
        """JSON-safe config with every secret removed (not masked: removed)."""
        data = self.model_dump(mode="json", exclude={"vlm_cloud_api_key"})
        data["vlm_cloud_api_key_configured"] = self.vlm_cloud_api_key is not None
        return data
