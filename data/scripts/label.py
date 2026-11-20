#!/usr/bin/env python3
"""
Label temporal events and zone polygons in one camera clip.

Usage:
    python label.py --video <annotated.mp4> --camera Camera_0000 \
                    --clean data/proc/Camera_0000.mp4 \
                    --out data/annotations/wh026.json

Run it once per camera. It appends to the same --out file, so the four
runs build one annotation set.

Keys
    d / a      next / previous frame
    w / s      forward / back 10 frames
    f / r      forward / back 50 frames
    1..4       start an event here, of that type
    e          end the current event here
    x          cancel the current event
    z          start a zone polygon (then left-click points)
    c          close the zone polygon
    u          undo last zone point
    p          print what has been collected so far
    q          save and quit
    ESC        quit WITHOUT saving

Event types
    1 object_appearance
    2 zone_entry
    3 cross_camera_movement
    4 stationary_object
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

EVENT_TYPES = {
    ord("1"): "object_appearance",
    ord("2"): "zone_entry",
    ord("3"): "cross_camera_movement",
    ord("4"): "stationary_object",
}

WIN = "label"


def load_doc(path: Path, site: str, t0_unix: float) -> dict:
    if path.exists():
        doc = json.loads(path.read_text())
        doc.setdefault("cameras", [])
        doc.setdefault("events", [])
        doc.setdefault("incidents", [])
        return doc
    return {
        "clip_set_id": f"{site.lower()}_w000",
        "site": site,
        "source_dataset": "smartspaces/MTMC_Tracking_2026",
        "t0_unix": t0_unix,
        "duration_s": None,
        "cameras": [],
        "events": [],
        "incidents": [],
    }


def camera_entry(doc: dict, camera_id: str) -> dict:
    for cam in doc["cameras"]:
        if cam["camera_id"] == camera_id:
            return cam
    cam = {
        "camera_id": camera_id,
        "video": None,
        "fps": None,
        "world_xy": None,
        "heading_deg": None,
        "zones": [],
    }
    doc["cameras"].append(cam)
    return cam


def next_event_id(doc: dict) -> str:
    return f"ev_{len(doc['events']) + 1:04d}"


def next_zone_id(cam: dict) -> str:
    return f"zone_{len(cam['zones']) + 1:02d}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="clip to watch (use the annotated one)")
    ap.add_argument("--camera", required=True, help="camera id, e.g. Camera_0000")
    ap.add_argument("--clean", default=None, help="path to store in the JSON (the non-annotated clip)")
    ap.add_argument("--out", required=True, help="annotation JSON to create or append to")
    ap.add_argument("--site", default="Warehouse_026")
    ap.add_argument("--t0", type=float, default=0.0, help="t0_unix for the clip set")
    ap.add_argument("--fps", type=float, default=None, help="override fps if the container lies")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"cannot open {args.video}", file=sys.stderr)
        return 2

    fps = args.fps or cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        print("fps unreadable, pass --fps", file=sys.stderr)
        return 2
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"{args.video}: {total} frames, {fps:g} fps, {w}x{h}, {total / fps:.1f} s")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc = load_doc(out, args.site, args.t0)
    doc["duration_s"] = round(total / fps, 2)
    cam = camera_entry(doc, args.camera)
    cam["video"] = args.clean or args.video
    cam["fps"] = float(fps)

    idx = 0
    pending: dict | None = None
    zone_pts: list[list[int]] = []
    drawing_zone = False

    def on_mouse(event, x, y, flags, _param):
        nonlocal zone_pts
        if drawing_zone and event == cv2.EVENT_LBUTTONDOWN:
            zone_pts.append([int(x), int(y)])

    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WIN, on_mouse)

    def read_at(i: int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, fr = cap.read()
        return fr if ok else None

    while True:
        idx = max(0, min(idx, total - 1))
        frame = read_at(idx)
        if frame is None:
            print(f"frame {idx} unreadable")
            break
        view = frame.copy()
        t = idx / fps

        for z in cam["zones"]:
            pts = z["polygon"]
            for a in range(len(pts)):
                cv2.line(view, tuple(pts[a]), tuple(pts[(a + 1) % len(pts)]), (0, 200, 255), 2)
            cv2.putText(view, z["zone_id"], tuple(pts[0]), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 200, 255), 2)
        for i, p in enumerate(zone_pts):
            cv2.circle(view, tuple(p), 4, (0, 0, 255), -1)
            if i:
                cv2.line(view, tuple(zone_pts[i - 1]), tuple(p), (0, 0, 255), 2)

        lines = [f"{args.camera}  frame {idx}/{total - 1}  t={t:7.2f}s"]
        if pending:
            lines.append(f"EVENT OPEN: {pending['type']} from t={pending['t_start']:.2f}s  (e=end x=cancel)")
        if drawing_zone:
            lines.append(f"ZONE: {len(zone_pts)} pts  (click, c=close, u=undo)")
        lines.append(f"events={len(doc['events'])} zones={len(cam['zones'])}")
        for i, line in enumerate(lines):
            y = 28 + i * 26
            cv2.putText(view, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4)
            cv2.putText(view, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)

        cv2.imshow(WIN, view)
        k = cv2.waitKey(0) & 0xFF

        if k == ord("q"):
            break
        if k == 27:
            print("quit without saving")
            cap.release()
            cv2.destroyAllWindows()
            return 0
        elif k == ord("d"):
            idx += 1
        elif k == ord("a"):
            idx -= 1
        elif k == ord("w"):
            idx += 10
        elif k == ord("s"):
            idx -= 10
        elif k == ord("f"):
            idx += 50
        elif k == ord("r"):
            idx -= 50
        elif k in EVENT_TYPES and not pending:
            pending = {"type": EVENT_TYPES[k], "t_start": round(t, 2), "frame_start": idx}
            print(f"open  {pending['type']} at t={t:.2f}s (frame {idx})")
        elif k == ord("e") and pending:
            if round(t, 2) <= pending["t_start"]:
                print("end must be after start")
            else:
                ev = {
                    "event_id": next_event_id(doc),
                    "type": pending["type"],
                    "source": "own:manual",
                    "camera_ids": [args.camera],
                    "t_start": pending["t_start"],
                    "t_end": round(t, 2),
                    "object_ids": [],
                    "zone_id": None,
                    "severity": "medium",
                    "notes": "",
                }
                doc["events"].append(ev)
                print(f"saved {ev['event_id']} {ev['type']} {ev['t_start']}-{ev['t_end']}s")
                pending = None
        elif k == ord("x") and pending:
            print("cancelled")
            pending = None
        elif k == ord("z"):
            drawing_zone = True
            zone_pts = []
            print("zone: click points, c to close")
        elif k == ord("u") and zone_pts:
            zone_pts.pop()
        elif k == ord("c") and drawing_zone:
            if len(zone_pts) < 3:
                print("need at least 3 points")
            else:
                z = {"zone_id": next_zone_id(cam), "polygon": [list(p) for p in zone_pts]}
                cam["zones"].append(z)
                print(f"saved {z['zone_id']} with {len(zone_pts)} points")
                zone_pts = []
                drawing_zone = False
        elif k == ord("p"):
            print(json.dumps({"cameras": doc["cameras"], "events": doc["events"]}, indent=2))

    cap.release()
    cv2.destroyAllWindows()
    out.write_text(json.dumps(doc, indent=2) + "\n")
    print(f"\nwrote {out}")
    print(f"  cameras: {[c['camera_id'] for c in doc['cameras']]}")
    print(f"  events:  {len(doc['events'])}")
    for ev in doc["events"]:
        print(f"    {ev['event_id']}  {ev['type']:24s} {ev['camera_ids'][0]}  "
              f"{ev['t_start']:.2f}-{ev['t_end']:.2f}s")
    print("\nStill to fill in by hand: object_ids, zone_id on zone events, and incidents.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())