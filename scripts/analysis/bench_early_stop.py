#!/usr/bin/env python3
"""Bit-Exact Early-Stop Verification & Throughput Micro-Benchmark (Table VI).

Verifies:
  1. Full-depth decoder vs. Early-Stop truncated decoder (L24 on 28L, L28 on 32L):
     asserts max_abs_err == 0.0 (bit-exact identity!).
  2. Sustained seg/s throughput speedup and peak VRAM across batch sizes.
"""

from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from gateprop_vad.backbones import FrozenMLLMExtractor, decode_video_segments
from gateprop_vad.config import BACKBONE_REGISTRY


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Verify bit-exact Early-Stop (0.0000 max abs error) and throughput.")
    p.add_argument("--backbone", required=True, choices=sorted(BACKBONE_REGISTRY.keys()))
    p.add_argument("--model-path", default=None, help="Local model directory or HuggingFace repo ID.")
    p.add_argument("--video", required=True, type=Path, help="Sample video file or frame directory (>= 16 segments).")
    p.add_argument("--n-segments", type=int, default=16)
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2, 4])
    p.add_argument("--out-json", type=Path, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    _, _, _, clips = decode_video_segments(args.video)
    segs = clips[: args.n_segments]
    assert len(segs) >= 4, f"Need at least 4 segments in {args.video}, got {len(segs)}"

    # 1. Full-depth reference
    ext_full = FrozenMLLMExtractor(args.backbone, model_path=args.model_path, early_stop=False, use_sdpa=True)
    _ = ext_full.extract_clips(segs[:2], batch_size=1)
    torch.cuda.synchronize()
    t0 = time.monotonic()
    ref_full = ext_full.extract_clips(segs[: min(8, len(segs))], batch_size=1)
    torch.cuda.synchronize()
    sps_full = len(ref_full) / (time.monotonic() - t0)
    del ext_full
    torch.cuda.empty_cache()

    # 2. Bit-exact Early-Stop
    ext_es = FrozenMLLMExtractor(args.backbone, model_path=args.model_path, early_stop=True, use_sdpa=True)
    _ = ext_es.extract_clips(segs[:2], batch_size=1)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.monotonic()
    out_es = ext_es.extract_clips(segs[: len(ref_full)], batch_size=1)
    torch.cuda.synchronize()
    sps_es = len(out_es) / (time.monotonic() - t0)
    es_err = float(np.max(np.abs(ref_full - out_es)))
    peak_b1 = torch.cuda.max_memory_allocated() / 1e9

    print(
        f"[{args.backbone}] Full: {sps_full:.3f} seg/s | Early-Stop @ L{ext_es.early_stop_layer}: {sps_es:.3f} seg/s "
        f"(speedup {sps_es / sps_full:.4f}x) | max_abs_err = {es_err:.8f} | peak_vram = {peak_b1:.2f} GB"
    )
    assert es_err == 0.0, f"Early-Stop NOT bit-exact! max_abs_err={es_err}"

    batch_stats = {}
    for bs in args.batch_sizes:
        if args.backbone == "qwen2.5-vl-7b" and bs > 1:
            continue
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        _ = ext_es.extract_clips(segs[:bs], batch_size=bs)
        torch.cuda.synchronize()
        t0 = time.monotonic()
        ob = ext_es.extract_clips(segs, batch_size=bs)
        torch.cuda.synchronize()
        rate = len(segs) / (time.monotonic() - t0)
        pv = torch.cuda.max_memory_allocated() / 1e9
        batch_stats[str(bs)] = {"seg_per_s": round(rate, 3), "peak_vram_gb": round(pv, 2), "shape": list(ob.shape)}

    res = {
        "backbone": ext_es.spec.name,
        "early_stop_layer": ext_es.early_stop_layer,
        "full_b1_seg_per_s": round(sps_full, 3),
        "early_stop_b1_seg_per_s": round(sps_es, 3),
        "early_stop_speedup": round(sps_es / sps_full, 4),
        "early_stop_max_abs_err": es_err,
        "batch_stats": batch_stats,
    }
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
