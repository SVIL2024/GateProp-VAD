"""Recompute the historical gated S2 and Full results on original-format SH-199."""
import hashlib
import json
import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


from gateprop_vad.artifacts import artifact_root

RESULTS = artifact_root(Path(__file__).resolve().parents[2]) / "results"
SUFFIX = {"S2": "v3_SPFTAP_GLASP_GateOnly", "Full": "v4_HybMIL_GLASP_GateOnly"}


def format_pairs(source, truth, scores):
    jpeg, avi = source == "frames", source == "avi"
    if not (jpeg | avi).all() or truth[avi].any():
        raise ValueError("Unexpected source type or positive AVI frame in SH-199")
    positive = truth.astype(bool)
    share = avi.sum() / (~positive).sum()
    cross = avi | positive
    auc_cross = roc_auc_score(truth[cross], scores[cross])
    auc_jpeg = roc_auc_score(truth[jpeg], scores[jpeg])
    overall = roc_auc_score(truth, scores)
    np.testing.assert_allclose(share * auc_cross + (1 - share) * auc_jpeg, overall, atol=1e-12)
    return {
        "cross_format_pair_share_pct": 100 * share,
        "cross_format_auc": 100 * auc_cross,
        "jpeg_only_auc": 100 * auc_jpeg,
        "pooled_auc": 100 * overall,
        "pooled_ap": 100 * average_precision_score(truth, scores),
        "source_only_auc": 100 * roc_auc_score(truth, jpeg),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--format-output", type=Path, help="Write the InternVL3 L24 frame-pair decomposition")
    args = parser.parse_args()
    root = RESULTS / "benchmark_forensics"
    path = root / "sh199_historical_refit.npz"
    checksum, filename = path.with_suffix(".sha256").read_text().split()
    if filename != path.name or hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
        raise ValueError("SH-199 prediction archive checksum mismatch")
    archive = json.loads((RESULTS / "unified_v4_converged_xd267_results.json").read_bytes())
    checks = 0
    with np.load(path, allow_pickle=False) as data:
        frames, clips = data["frame_counts"], data["clip_counts"]
        truth = data["frame_labels"]
        ids = data["ids"].tolist()
        if len(set(ids)) != len(ids) or len(ids) != 199 or len(truth) != sum(frames):
            raise ValueError("Invalid SH-199 video/frame axis")
        np.testing.assert_array_equal((frames + 23) // 24, clips)
        masks = np.split(truth, np.cumsum(frames)[:-1])
        mixed = [i for i, mask in enumerate(masks) if mask.min() != mask.max()]
        source_file = root / "sh199_source_types.json"
        source = json.loads(source_file.read_bytes())["source_type"]
        if set(source) != set(ids) or sum(v == "frames" for v in source.values()) != 44:
            raise ValueError("SH-199 source metadata disagree with the video roster")
        frame_sources = np.repeat([source[v] for v in ids], frames)
        for key in sorted(k for k in data.files if "__" in k):
            backbone, tap, arm = key.split("__")
            values = data[key]
            if values.dtype != np.float64 or len(values) != sum(clips) or not np.isfinite(values).all():
                raise ValueError(f"Invalid scores for {key}")
            curves = np.split(values, np.cumsum(clips)[:-1])
            dense = [np.repeat(curve, 24)[:n] for curve, n in zip(curves, frames)]
            scores = np.concatenate(dense)
            measured = 100 * np.array([
                roc_auc_score(truth, scores), average_precision_score(truth, scores),
                np.mean([roc_auc_score(masks[i], dense[i]) for i in mixed]),
            ])
            name = f"{tap}_{SUFFIX[arm]}"
            panel = archive["backbones"][backbone]["in_domain"]["sh"]
            expected = [panel["scores_pct"][name]["roc_auc"], panel["scores_pct"][name]["ap"],
                        panel["decompositions"][name]["within_macro_auc"]]
            np.testing.assert_array_equal(np.round(measured, 2), expected, err_msg=key)
            if key == "InternVL3-8B__L24__Full":
                pair_result = format_pairs(frame_sources, truth, scores)
                pair_result.update({
                    "model": key, "videos": len(ids), "frames": len(truth), "mixed_videos": len(mixed),
                    "within_auc": float(measured[2]),
                    "source_only_within_auc": 100 * np.mean([
                        roc_auc_score(masks[i], np.full(len(masks[i]), source[ids[i]] == "frames"))
                        for i in mixed]),
                    "predictions_sha256": checksum,
                    "source_types_sha256": hashlib.sha256(source_file.read_bytes()).hexdigest(),
                })
            print(f"{key}: AUC {measured[0]:.4f}  AP {measured[1]:.4f}  Within {measured[2]:.4f}")
            checks += len(expected)
    if checks != 54 or len(mixed) != 43:
        raise ValueError("Incomplete SH-199 replay")
    print(f"{checks}/{checks} matched at two decimals on {len(ids)} videos, "
          f"{len(truth):,} frames and {len(mixed)} mixed videos.")
    print(json.dumps(pair_result, indent=2))
    if args.format_output:
        args.format_output.write_text(json.dumps(pair_result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
