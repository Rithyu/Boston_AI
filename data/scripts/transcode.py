"""Build the working set: first N seconds of each camera, scaled, fixed frame rate.

    .venv/bin/python data/scripts/transcode.py              # macOS; uses VS_* config
    .venv\\Scripts\\python data\\scripts\\transcode.py   # Windows; add --force to rebuild

Reads <raw>/videos/Camera_*.mp4 read-only and writes <proc>/Camera_*.mp4
plus manifest.json. Originals are opened only by ffmpeg/ffprobe for
reading. Their size, mtime and SHA-256 are recorded before and after, and
the run fails if any changed.

Frame selection: ffmpeg's `fps` filter (round=near) on a 30 fps source keeps
every (30 / fps)-th source frame. At the default 5 fps (VS_WORKING_FPS, D-031)
working frame n is source frame 6n; at 10 fps it is 3n. Its timestamp is
n / fps s, matching the playback clock.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class TranscodeError(RuntimeError):
    pass


def require_tool(name: str) -> str:
    path = shutil.which(name)
    if path is None:
        raise TranscodeError(f"{name} not found on PATH. Install FFmpeg (see README.md).")
    return path


def build_command(src: Path, dst: Path, *, duration_s: float, width: int, height: int, fps: float,
                  gop: int) -> list[str]:
    return [
        require_tool("ffmpeg"), "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-t", f"{duration_s:g}", "-i", str(src),
        "-an",
        "-vf", f"fps={fps:g},scale={width}:{height}:flags=area",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
        "-g", str(gop), "-keyint_min", str(gop), "-sc_threshold", "0",
        "-movflags", "+faststart",
        str(dst),
    ]


def probe(path: Path) -> dict[str, object]:
    """Exact frame count (decoded, not header), size, rate and duration."""
    out = subprocess.run(
        [require_tool("ffprobe"), "-v", "error", "-select_streams", "v:0", "-count_frames",
         "-show_entries", "stream=codec_name,width,height,r_frame_rate,nb_read_frames,duration",
         "-of", "json", str(path)],
        check=True, capture_output=True, text=True,
    )
    s = json.loads(out.stdout)["streams"][0]
    num, den = (int(x) for x in s["r_frame_rate"].split("/"))
    return {
        "codec": s["codec_name"], "width": int(s["width"]), "height": int(s["height"]),
        "fps": num / den, "frames": int(s["nb_read_frames"]), "duration_s": float(s["duration"]),
    }


def fingerprint(path: Path) -> dict[str, object]:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    st = path.stat()
    return {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": h.hexdigest()}


def verify_output(info: dict[str, object], *, duration_s: float, width: int, height: int, fps: float) -> None:
    expected = round(duration_s * fps)
    problems = []
    if (info["width"], info["height"]) != (width, height):
        problems.append(f"size {info['width']}x{info['height']} != {width}x{height}")
    if abs(float(info["fps"]) - fps) > 1e-6:
        problems.append(f"fps {info['fps']} != {fps}")
    if info["frames"] != expected:
        problems.append(f"frames {info['frames']} != {expected}")
    if problems:
        raise TranscodeError("; ".join(problems))


def transcode_all(src_dir: Path, dst_dir: Path, *, duration_s: float, width: int, height: int, fps: float,
                  gop: int | None = None, force: bool = False, pattern: str = "Camera_*.mp4") -> dict[str, object]:
    sources = sorted(src_dir.glob(pattern))
    if not sources:
        raise TranscodeError(f"no {pattern} in {src_dir}")
    gop = gop or max(1, round(fps))
    dst_dir.mkdir(parents=True, exist_ok=True)
    before = {p.name: fingerprint(p) for p in sources}
    cameras: dict[str, object] = {}
    for src in sources:
        dst = dst_dir / src.name
        src_info = probe(src)
        if src_info["duration_s"] + 1e-6 < duration_s:
            raise TranscodeError(f"{src.name} is {src_info['duration_s']} s, shorter than {duration_s} s")
        if dst.exists() and not force:
            out_info = probe(dst)
            verify_output(out_info, duration_s=duration_s, width=width, height=height, fps=fps)
            action = "kept"
        else:
            tmp = dst.with_suffix(".tmp.mp4")
            t = time.perf_counter()
            subprocess.run(build_command(src, tmp, duration_s=duration_s, width=width, height=height, fps=fps, gop=gop),
                           check=True)
            out_info = probe(tmp)
            verify_output(out_info, duration_s=duration_s, width=width, height=height, fps=fps)
            tmp.replace(dst)
            action = f"written in {time.perf_counter() - t:.1f} s"
        cameras[src.stem] = {"source": src_info, "output": out_info, "output_path": dst.name, "action": action}
        print(f"{src.stem}: {src_info['width']}x{src_info['height']}@{src_info['fps']:g} {src_info['frames']}f -> "
              f"{out_info['width']}x{out_info['height']}@{out_info['fps']:g} {out_info['frames']}f ({action})")
    after = {p.name: fingerprint(p) for p in sources}
    if before != after:
        raise TranscodeError("source files changed during transcode")
    manifest = {
        "created_wall": time.time(), "duration_s": duration_s, "width": width, "height": height, "fps": fps,
        "gop": gop, "frame_mapping": f"working frame n = source frame round(n * source_fps / {fps:g})",
        "originals_unchanged": True, "originals": after, "cameras": cameras,
    }
    (dst_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    from config import Settings

    s = Settings()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=s.raw_videos_dir)
    ap.add_argument("--dst", type=Path, default=s.proc_dir)
    ap.add_argument("--duration", type=float, default=s.working_duration_s)
    ap.add_argument("--fps", type=float, default=s.working_fps)
    ap.add_argument("--width", type=int, default=s.working_width)
    ap.add_argument("--height", type=int, default=s.working_height)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    try:
        transcode_all(a.src, a.dst, duration_s=a.duration, width=a.width, height=a.height, fps=a.fps, force=a.force)
    except (TranscodeError, subprocess.CalledProcessError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"wrote {a.dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
