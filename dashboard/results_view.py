"""Video view: the four annotated clips and the answer key's events and incident (not the Phase 7 dashboard).

Click an event or the incident to open its camera(s) at the labelled start. Everything shown is read from
files on disk: the clips, wh026.json, and the report of the run that wrote the clips.

Run: python main.py dashboard
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import Settings  # noqa: E402
from dashboard import sources as src  # noqa: E402

S = Settings()
REPORTS = S.reports_dir

st.set_page_config(page_title="Vision system: video", page_icon=":material/videocam:", layout="wide")


def source_line(*parts: str) -> None:
    st.caption(" · ".join(f"source: `{p}`" if i == 0 else p for i, p in enumerate(parts)))


clip = src.clip_set(S.clip_set_path)
cams = [c["camera_id"] for c in clip["cameras"]]

st.title("Annotated video and the answer key")
st.caption(f"{len(cams)} time-synchronised cameras, NVIDIA PhysicalAI-SmartSpaces `{clip['site']}` (CC BY-4.0)")
videos = src.annotated_videos(S.annotated_dir, cams)
ann_run = src.annotating_run(REPORTS)
events = clip["events"]
incidents = clip.get("incidents", [])


if "seek" not in st.session_state:
    st.session_state.seek = {c: 0.0 for c in cams}
if "detail" not in st.session_state:
    st.session_state.detail = None


def open_event(event_id: str) -> None:
    """Button callback: runs before the rerun draws the players, so they open at the event."""
    e = next(x for x in events if x["event_id"] == event_id)
    for cam in e["camera_ids"]:
        st.session_state.seek[cam] = float(e["t_start"])
    st.session_state.detail = ("event", e["event_id"])


def open_incident(incident_id: str) -> None:
    inc = next(x for x in incidents if x["incident_id"] == incident_id)
    by_id = {e["event_id"]: e for e in events}
    for eid in inc["event_ids"]:
        for cam in by_id[eid]["camera_ids"]:
            st.session_state.seek[cam] = float(by_id[eid]["t_start"])
    st.session_state.detail = ("incident", incident_id)


def reset_players() -> None:
    st.session_state.seek = {c: 0.0 for c in cams}
    st.session_state.detail = None

grid, side = st.columns([3, 2])
with grid:
    for row_cams in (cams[:2], cams[2:4]):
        cols = st.columns(2)
        for col, cam in zip(cols, row_cams):
            with col:
                start = st.session_state.seek.get(cam, 0.0)
                seek_s = math.floor(start)  # st.video seeks in whole seconds; what is sent is what is shown
                st.markdown(f"**{cam}** · " + (f"event starts {start:.1f} s · player opens at {seek_s} s"
                                               if start else "player at 0 s"))
                if cam in videos:
                    st.video(str(videos[cam]), start_time=seek_s, muted=True, alt=f"{cam}, annotated tracks")
                else:
                    st.warning(f"No annotated clip for {cam} in `{S.annotated_dir}`")
    if ann_run is not None:
        source_line(f"{S.annotated_dir.name}/<camera>_annotated.mp4",
                    f"written by `{ann_run.name}` ({ann_run.data['report']['mode']} mode, "
                    f"{ann_run.condition}); H.264, 10 fps, 60 s, so clip time = scene time")
    st.caption("These clips were annotated on 2026-11-19, before the D-035 tracker fixes: the track ids drawn on them "
               "can differ from the ids in the label notes and in later runs.")

with side:
    st.markdown(f"**Labelled events** ({len(events)}): click one to open its camera at the event's start")
    with st.container(height=420):
        for e in sorted(events, key=lambda x: (x["t_start"], x["camera_ids"][0])):
            st.button(f"{e['type'].replace('_', ' ')} · {', '.join(e['object_ids'])} · "
                      f"{', '.join(e['camera_ids'])} · {e['t_start']} s",
                      key=f"ev_{e['event_id']}", on_click=open_event, args=(e["event_id"],), width="stretch")
    st.markdown(f"**Incidents** ({len(incidents)})")
    for inc in incidents:
        st.button(f"{inc['incident_id']} · {len(inc['event_ids'])} events · identity {inc.get('identity_status')}",
                  key=f"inc_{inc['incident_id']}", on_click=open_incident, args=(inc["incident_id"],), width="stretch")
    st.button("Reset players to 0 s", key="reset", on_click=reset_players, icon=":material/restart_alt:")

    d = st.session_state.detail
    if d is not None:
        with st.container(border=True):
            if d[0] == "event":
                e = next(x for x in events if x["event_id"] == d[1])
                st.markdown(f"**{e['type']}** · {', '.join(e['camera_ids'])} · {e['t_start']} to {e['t_end']} s")
                st.markdown(f"Subjects: {', '.join(e['object_ids'])}; zone: {e.get('zone_id') or 'none'}")
                st.caption("Track ids (from the label notes; the key stores subject ids, not tracker ids):")
                st.caption(e.get("notes") or "no notes")
            else:
                inc = next(x for x in incidents if x["incident_id"] == d[1])
                st.markdown(f"**{inc['incident_id']}** · identity {inc.get('identity_status')} · "
                            f"same object: {inc.get('same_object')}")
                by_id = {e["event_id"]: e for e in events}
                for eid in inc["event_ids"]:
                    e = by_id[eid]
                    st.markdown(f"- {', '.join(e['camera_ids'])}: {e['type']}, {e['t_start']} to {e['t_end']} s")
    source_line(f"data/annotations/{S.clip_set_path.name}", "hand-labelled answer key (closed)")
