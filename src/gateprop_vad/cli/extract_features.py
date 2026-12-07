#!/usr/bin/env python3
"""Stage I CLI: Resumable frozen MLLM hidden-state extraction with bit-exact Early-Stop.

Manifest JSON format (list of dicts or {"rows": [...]}):
  [{"id": "Abuse028_x264", "video_path": "/path/to/video.mp4", "label": 1}, ...]

Outputs per video:
  <out_dir>/<safe_stem>.npy   shape [T, len(layers), D] float32
  <out_dir>/<safe_stem>.json  metadata receipt with SHA-256 & sampled segment indices
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from gateprop_vad.backbones import FrozenMLLMExtractor, decode_video_segments
from gateprop_vad.config import BACKBONE_REGISTRY, DEFAULT_NEUTRAL_PROMPT


def safe_fname(vid_id: str) -> str:
    h = hashlib.sha1(vid_id.encode("utf-8")).hexdigest()[:12]
    clean = "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in vid_id)[:80]
    return f"{h}__{clean}"


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Extract frozen MLLM hidden states with bit-exact Early-Stop.")
    p.add_argument("--backbone", required=True, choices=sorted(BACKBONE_REGISTRY.keys()))
    p.add_argument("--model-path", default=None, help="Local model directory or HuggingFace repo ID.")
    p.add_argument("--manifest", required=True, type=Path, help="JSON manifest listing video IDs and paths.")
    p.add_argument("--out-dir", required=True, type=Path, help="Output directory for .npy feature caches.")
    p.add_argument("--split", choices=("train", "test"), default="test")
    p.add_argument("--max-train-windows", type=int, default=16, help="Sparse bag size for train split.")
    p.add_argument("--segment-frames", type=int, default=24)
    p.add_argument("--frames-per-segment", type=int, default=8)
    p.add_argument("--layers", type=int, nargs="+", default=None, help="Override extracted decoder layers.")
    p.add_argument("--resize", type=int, nargs=2, metavar=("W", "H"), default=None, help="Optional resize (W H), e.g. 392 224.")
    p.add_argument("--no-early-stop", action="store_true", help="Disable structural/hook Early-Stop.")
    p.add_argument("--no-sdpa", action="store_true", help="Disable SDPA attention patching for InternVL.")
    p.add_argument("--batch-size", type=int, default=1, help="Segment batch size (InternVL backbones).")
    p.add_argument("--prompt", default=DEFAULT_NEUTRAL_PROMPT)
    p.add_argument("--device", default="cuda")
    p.add_argument("--flat-names", action="store_true", help="Save as <id>.npy instead of hashed safe names.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    raw_manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    rows = raw_manifest["rows"] if isinstance(raw_manifest, dict) and "rows" in raw_manifest else raw_manifest
    args.out_dir.mkdir(parents=True, exist_ok=True)

    extractor = FrozenMLLMExtractor(
        backbone_key=args.backbone,
        model_path=args.model_path,
        layers=args.layers,
        early_stop=not args.no_early_stop,
        use_sdpa=not args.no_sdpa,
        image_size=tuple(args.resize) if args.resize is not None else None,
        device=args.device,
        prompt=args.prompt,
    )

    max_win = args.max_train_windows if args.split == "train" else None
    t0 = time.monotonic()
    done, skipped = 0, 0

    for row in rows:
        vid_id = row["id"]
        stem = vid_id if args.flat_names else safe_fname(vid_id)
        fpath = args.out_dir / f"{stem}.npy"
        jpath = args.out_dir / f"{stem}.json"
        if fpath.exists() and jpath.exists():
            try:
                rec = json.loads(jpath.read_text(encoding="utf-8"))
                if rec.get("id") == vid_id and rec.get("layers") == list(extractor.layers):
                    skipped += 1
                    continue
            except Exception:
                pass

        n_fr, n_segs, seg_idxs, clips = decode_video_segments(
            row["video_path"],
            segment_frames=args.segment_frames,
            frames_per_segment=args.frames_per_segment,
            max_windows=max_win,
        )
        feats = extractor.extract_clips(clips, batch_size=args.batch_size)
        if not np.isfinite(feats).all():
            raise ValueError(f"Non-finite features detected on video {vid_id}")

        part = args.out_dir / f"{stem}.npy.part"
        with open(part, "wb") as f:
            np.save(f, feats.astype(np.float32))
        part.replace(fpath)

        receipt = {
            "id": vid_id,
            "backbone": extractor.spec.name,
            "split": args.split,
            "label": int(row.get("label", 0)),
            "frames": n_fr,
            "segments": n_segs,
            "n_extracted": len(seg_idxs),
            "indices": seg_idxs,
            "layers": list(extractor.layers),
            "sha256": file_sha256(fpath),
        }
        jpath.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        done += 1
        if done % 10 == 0 or done == len(rows) - skipped:
            print(f"[{args.backbone} | {args.split}] done={done} skipped={skipped}/{len(rows)} ({time.monotonic()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
