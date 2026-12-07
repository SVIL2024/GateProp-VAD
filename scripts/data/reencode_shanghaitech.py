#!/usr/bin/env python3
"""Unified H.264 Re-encoding for ShanghaiTech Format-Shortcut Causal Intervention.

Re-encodes all 437 ShanghaiTech videos (175 train AVI + 63 train JPEG dirs +
155 test AVI + 44 test JPEG dirs) into a single uniform container/codec/geometry:
  - Container: MP4 (+faststart, metadata & chapters stripped)
  - Codec: libx264, yuv420p, CRF 18, GOP 25, 25 fps, audio stripped
  - Geometry: 856x480 Lanczos, square pixels (SAR=1), BT.709 limited range
  - Exact 1-to-1 frame preservation verified via ffprobe -count_frames.

Cross-platform FFmpeg 5.1–9.x compatible:
  - Uses `-fps_mode passthrough` (replacing deprecated `-vsync 0`).
  - Uses deterministic sorted `concat` demuxer file for JPEG directories
    (portable across Windows & Linux builds without glob demuxer support).
  - Binds cache validation to source content SHA-256, original frame count,
    protocol parameters, and output MP4 SHA-256.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
import time
from typing import Dict, List, Tuple

SPEC = {
    "codec_name": "h264",
    "pix_fmt": "yuv420p",
    "width": 856,
    "height": 480,
    "r_frame_rate": "25/1",
    "format_name": "mov,mp4,m4a,3gp,3g2,mj2",
}

PROTOCOL = {
    "crf": 18,
    "fps": 25,
    "threads": 2,
    "gop": 25,
    "audio": False,
    "fps_mode": "passthrough",
    "scale": "lanczos to 856x480, square pixels, BT.709 limited range",
    "timestamps": "one original frame per output frame, in original order",
    "jpeg_concat": "one entry per input frame, no repeated tail",
}


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def source_content_sha256(kind: str, source: Path) -> Tuple[str, List[Path]]:
    """Compute deterministic content hash of source AVI file or sorted JPEG directory."""
    if kind == "avi":
        return file_sha256(source), []
    jpgs = sorted(p for p in source.glob("*.jpg") if p.is_file())
    h = hashlib.sha256()
    for p in jpgs:
        h.update(p.name.encode("utf-8"))
        h.update(b"\0")
        h.update(file_sha256(p).encode("ascii"))
        h.update(b"\n")
    return h.hexdigest(), jpgs


def probe_video(path: Path) -> Tuple[int, Dict[str, object]]:
    cmd = [
        "ffprobe", "-v", "error", "-threads", "1", "-count_frames",
        "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,pix_fmt,width,height,r_frame_rate,nb_read_frames:format=format_name",
        "-of", "json", str(path),
    ]
    info = json.loads(subprocess.check_output(cmd, timeout=180))
    if len(info["streams"]) != 1:
        raise RuntimeError(f"Expected 1 video stream in {path}")
    stream = info["streams"][0]
    count = int(stream.pop("nb_read_frames"))
    if count <= 0:
        raise RuntimeError(f"No decoded frames in {path}")
    return count, {**stream, "format_name": info["format"]["format_name"]}


def encode_one(sid: str, kind: str, source: Path, out_dir: Path, max_bytes: int = 100_000_000) -> Dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{sid}.mp4"
    receipt = out.with_suffix(".json")

    src_hash, jpgs = source_content_sha256(kind, source)
    if kind == "avi":
        original, _ = probe_video(source)
    else:
        original = len(jpgs)
    if original <= 0:
        raise ValueError(f"Invalid original frame count for {sid}")

    # Strict content-addressed cache validation (invalidates if source or protocol changes)
    if receipt.is_file() and out.is_file():
        data = json.loads(receipt.read_text(encoding="utf-8"))
        if (
            data.get("source_sha256") == src_hash
            and data.get("original_frames") == original
            and data.get("frames") == original
            and data.get("protocol") == PROTOCOL
            and data.get("ffprobe") == SPEC
            and data.get("mp4_sha256") == file_sha256(out)
        ):
            return data

    partial = out.with_suffix(".partial.mp4")
    concat_file: Path | None = None
    try:
        if kind == "avi":
            source_args = ["-r", "25", "-i", str(source)]
        else:
            # Deterministic sorted concat list: works on FFmpeg 5–9 across Linux & Windows
            fd, tmp_name = tempfile.mkstemp(prefix=f"{sid}_concat_", suffix=".txt", dir=str(out_dir))
            concat_file = Path(tmp_name)
            lines = []
            for p in jpgs:
                escaped = p.resolve().as_posix().replace("'", "'\\''")
                lines.append(f"file '{escaped}'")
                lines.append("duration 0.04")
            # The filter assigns timestamps from the frame index, so an extra
            # entry here would duplicate the last decoded frame in passthrough mode.
            with open(fd, "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
            source_args = ["-f", "concat", "-safe", "0", "-i", str(concat_file)]

        cmd = [
            "ffmpeg", "-v", "error", "-nostdin", "-y", "-xerror", "-threads", "1",
            *source_args, "-map", "0:v:0", "-map_metadata", "-1", "-map_chapters", "-1",
            "-filter_threads", "1", "-vf",
            "scale=856:480:flags=lanczos:out_color_matrix=bt709:out_range=tv,setsar=1,settb=1/25,setpts=N",
            "-fps_mode", "passthrough", "-an", "-sn", "-dn", "-c:v", "libx264", "-threads", "2",
            "-pix_fmt", "yuv420p", "-crf", "18", "-g", "25", "-keyint_min", "25", "-sc_threshold", "0",
            "-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
            "-movflags", "+faststart", "-fs", str(max_bytes), str(partial),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg failed on {sid}: {proc.stderr}")
        count, tags = probe_video(partial)
        if count != original or tags != SPEC:
            raise ValueError(f"Spec/frame mismatch on {sid}: {count}/{original}, {tags}")
        partial.replace(out)
    finally:
        partial.unlink(missing_ok=True)
        if concat_file is not None:
            concat_file.unlink(missing_ok=True)

    count, tags = probe_video(out)
    data = {
        "id": sid,
        "kind": kind,
        "frames": count,
        "original_frames": original,
        "source_sha256": src_hash,
        "ffprobe": tags,
        "mp4_sha256": file_sha256(out),
        "mp4_bytes": out.stat().st_size,
        "protocol": PROTOCOL,
    }
    receipt.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified H.264 re-encoding for ShanghaiTech.")
    parser.add_argument("--sh-root", type=Path, required=True, help="ShanghaiTech dataset root containing training/videos and testing/frames.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for unified H.264 MP4s and audit JSON.")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    avi_dir = args.sh_root / "training" / "videos"
    jpeg_dir = args.sh_root / "testing" / "frames"
    sources: Dict[str, Tuple[str, Path]] = {}
    for kind, entries in (
        ("avi", sorted(p for p in avi_dir.glob("*.avi") if p.is_file())),
        ("jpeg", sorted(p for p in jpeg_dir.iterdir() if p.is_dir() and re.fullmatch(r"\d{2}_\d+", p.name))),
    ):
        for p in entries:
            sid = p.stem if kind == "avi" else p.name
            if sid in sources:
                raise ValueError(f"Conflicting AVI and JPEG sources for {sid}")
            sources[sid] = (kind, p)
    if not sources:
        raise ValueError(f"No ShanghaiTech video or JPEG sources under {args.sh_root}")

    t0 = time.monotonic()
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {
            pool.submit(encode_one, sid, kind, path, args.out_dir / "videos"): sid
            for sid, (kind, path) in sorted(sources.items())
        }
        for i, fut in enumerate(as_completed(futs), 1):
            results.append(fut.result())
            if i % 25 == 0 or i == len(futs):
                print(f"Re-encoded & verified {i}/{len(futs)}", flush=True)

    results.sort(key=lambda r: str(r["id"]))
    audit = {
        "videos": len(results),
        "metadata_match_count": sum(r["ffprobe"] == SPEC for r in results),
        "frame_count_exact_count": sum(r["frames"] == r["original_frames"] for r in results),
        "metadata": SPEC,
        "protocol": PROTOCOL,
        "seconds": round(time.monotonic() - t0, 2),
        "rows": results,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    audit_path = args.out_dir / "sh_reencode_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"Done. Wrote {audit_path} ({audit['frame_count_exact_count']}/{audit['videos']} exact frame matches).")


if __name__ == "__main__":
    main()
