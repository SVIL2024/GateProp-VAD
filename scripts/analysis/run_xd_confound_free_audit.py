#!/usr/bin/env python3
"""Run Prevalence-Matched XD-267 vs. XD-533 Audit from Saved Frame Predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import numpy as np

from gateprop_vad.xd_audit import (
    AuditVideo,
    prevalence_invariant_metrics,
    prevalence_matched_ap_audit,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prevalence-matched XD-267 vs. XD-533 audit.")
    parser.add_argument(
        "--input-npz", type=Path, required=True,
        help="NPZ archive with keys: ids, groups, video_labels, y_0..y_{N-1}, full_0..full_{N-1}, ctrl_0..ctrl_{N-1}.",
    )
    parser.add_argument("--unseen-ids", type=Path, required=True, help="Text file listing unseen-prefix video IDs (XD-267).")
    parser.add_argument("--tau99", type=float, default=None, help="Shared fallback train-only 99th-percentile threshold.")
    parser.add_argument("--tau99-full", type=float, default=None, help="Method-specific tau99 threshold for full model.")
    parser.add_argument("--tau99-ctrl", type=float, default=None, help="Method-specific tau99 threshold for control model.")
    parser.add_argument("--target", type=float, default=0.20, help="Matched frame anomaly prevalence target.")
    parser.add_argument("--tolerance", type=float, default=0.005, help="Allowed prevalence deviation.")
    parser.add_argument("--repetitions", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    tau_full = args.tau99_full if args.tau99_full is not None else args.tau99
    tau_ctrl = args.tau99_ctrl if args.tau99_ctrl is not None else args.tau99
    if tau_full is None or tau_ctrl is None:
        parser.error("Provide --tau99 or both --tau99-full and --tau99-ctrl.")

    unseen = {line.strip() for line in args.unseen_ids.read_text(encoding="utf-8").splitlines() if line.strip()}
    data = np.load(args.input_npz, allow_pickle=True)
    vids = list(data["ids"])
    groups = list(data["groups"])
    vlabels = list(data["video_labels"])

    slice_unseen: List[AuditVideo] = []
    slice_shared: List[AuditVideo] = []
    for i, vid in enumerate(vids):
        av = AuditVideo(
            group=str(groups[i]),
            label=np.asarray(data[f"y_{i}"], dtype=np.uint8),
            scores={
                "full": np.asarray(data[f"full_{i}"], dtype=np.float64),
                "control": np.asarray(data[f"ctrl_{i}"], dtype=np.float64),
            },
            video_label=int(vlabels[i]),
        )
        if str(vid) in unseen:
            slice_unseen.append(av)
        else:
            slice_shared.append(av)

    res = {
        "prevalence_matched_ap": prevalence_matched_ap_audit(
            slice_unseen,
            slice_shared,
            full="full",
            control="control",
            target=args.target,
            tolerance=args.tolerance,
            repetitions=args.repetitions,
            seed=args.seed,
        ),
        "tau99_full": float(tau_full),
        "tau99_ctrl": float(tau_ctrl),
        "invariant_unseen_full": prevalence_invariant_metrics(slice_unseen, "full", float(tau_full)),
        "invariant_unseen_control": prevalence_invariant_metrics(slice_unseen, "control", float(tau_ctrl)),
        "invariant_shared_full": prevalence_invariant_metrics(slice_shared, "full", float(tau_full)),
        "invariant_shared_control": prevalence_invariant_metrics(slice_shared, "control", float(tau_ctrl)),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
