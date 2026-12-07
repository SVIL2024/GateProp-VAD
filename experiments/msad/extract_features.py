#!/usr/bin/env python3
"""Stage 3 Step 1: MSAD Label-Free Protocol Sealer & Streaming Frozen-MLLM Feature Extractor.

Strictly enforces zero test annotations inside the media directory prior to sealing.
"""
import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from gateprop_vad.backbones import FrozenMLLMExtractor, decode_video_segments


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def check_no_annotations(media_root: Path):
    ann_hits = [p for p in media_root.rglob("*") if "annotation" in p.name.lower()]
    if ann_hits:
        raise RuntimeError(f"PROSPECTIVE SEAL VIOLATION: annotation file already present: {ann_hits}")


def build_canonical_lists(media_root: Path):
    """Build deterministic manifests directly from the official MSAD train/test lists."""
    check_no_annotations(media_root)
    train_lines = [l.strip() for l in (media_root / "MSAD_I3D_WS_Train.list").read_text().splitlines() if l.strip()]
    test_lines = [l.strip() for l in (media_root / "MSAD_I3D_WS_Test.list").read_text().splitlines() if l.strip()]
    assert len(train_lines) == 480 and len(test_lines) == 240

    def parse_entry(line: str, is_train: bool):
        bn = Path(line).name
        stem = bn[:-8] if bn.endswith("_i3d.npy") else Path(bn).stem
        if stem.startswith("MSAD_normal_testing_"):
            vid = stem
            group = "normal_test"
            label = 0
        elif stem.startswith("MSAD_normal_"):
            vid = stem[len("MSAD_normal_"):]
            group = "".join(ch for ch in vid if not ch.isdigit()).rstrip("_-")
            label = 0
        else:
            vid = stem
            group = stem.rsplit("_", 1)[0]
            label = 1
        rec = {"id": vid, "list_stem": stem, "group": group}
        if is_train:
            rec["label"] = label
        return rec

    train_rows = [parse_entry(l, True) for l in train_lines]
    test_rows = [parse_entry(l, False) for l in test_lines]

    train_sorted = sorted(train_rows, key=lambda r: (r["label"], r["group"], r["id"]))
    fold_map = {r["id"]: idx % 5 for idx, r in enumerate(train_sorted)}
    for r in train_rows:
        r["fold"] = fold_map[r["id"]]

    return train_rows, test_rows


def index_downloaded_mp4s(media_root: Path):
    by_stem, by_lower = {}, {}
    for p in media_root.rglob("*.mp4"):
        by_stem[p.stem] = p
        by_lower[p.stem.lower()] = p
        if "perdestrian" in p.stem.lower():
            fixed = p.stem.replace("perdestrian", "pedestrian").replace("Perdestrian", "Pedestrian")
            by_stem[fixed] = p
            by_lower[fixed.lower()] = p
    return by_stem, by_lower


def seal_protocol(msad_root: Path, media_root: Path, backbones, train_rows, test_rows):
    check_no_annotations(media_root)
    lock_path = msad_root / "msad_protocol_lock.json"
    if lock_path.exists():
        print("Existing msad_protocol_lock.json:", sha256_file(lock_path), flush=True)
        return
    (msad_root / "msad_train_manifest.json").write_text(json.dumps({"rows": train_rows}, indent=2) + "\n")
    (msad_root / "msad_test_manifest.json").write_text(json.dumps({"rows": test_rows}, indent=2) + "\n")
    protocol = {
        "study": "GateProp-VAD Prospective Untouched MSAD Confirmation (Protocol ii Weakly-Supervised)",
        "sealed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "test_annotations_present_at_seal": False,
        "dataset_repo": "Liyun1009/MSAD",
        "n_train": len(train_rows),
        "n_train_normal": sum(r["label"] == 0 for r in train_rows),
        "n_train_abnormal": sum(r["label"] == 1 for r in train_rows),
        "n_test": len(test_rows),
        "train_list_sha256": sha256_file(media_root / "MSAD_I3D_WS_Train.list"),
        "test_list_sha256": sha256_file(media_root / "MSAD_I3D_WS_Test.list"),
        "train_manifest_sha256": sha256_file(msad_root / "msad_train_manifest.json"),
        "test_manifest_sha256": sha256_file(msad_root / "msad_test_manifest.json"),
        "primary_prompt_bank": "BankD_Single_1x1 (strictly generic, zero UCF-Crime categories)",
        "secondary_prompt_banks": ["BankB_Minimal_4x4", "BankG16_Generic_16x16", "BankA_Orig_16x16"],
        "hyperparameters": {
            "segment_frames": 24, "frames_per_segment": 8, "max_train_windows": 16,
            "sigma_t": 3.0, "sigma_f": 0.45, "gamma": 1.5, "eta": 0.25, "tau": 2.0,
            "lam": 0.05, "clip_val": 10.0, "denoise_kernel": "k9 (sigma=0.4)",
            "solver": "pure FP64 deterministic L-BFGS-B / Newton-CG",
        },
        "selection_rule": "5-fold stratified training-only CV maximizing pooled OOF top-quartile video ROC-AUC over tied (layer, mode) using BankD_Single_1x1",
        "primary_endpoint": "video-equal Within-Video ROC-AUC over mixed-label test videos",
        "secondary_endpoints": ["Pooled Frame ROC-AUC", "Pooled Step AP", "tau99 Normal-Video FAR", "tau99 Anomalous-Frame Recall"],
        "bootstrap": {"draws": 1000, "seed": 20261204, "unit": "whole video"},
        "backbones": {bb: {"registry": key, "layers": layers} for bb, key, _, layers in backbones},
    }
    lock_path.write_text(json.dumps(protocol, indent=2) + "\n")
    print("SEALED msad_protocol_lock.json:", sha256_file(lock_path), flush=True)


def extract_backbone_streaming(msad_root: Path, media_root: Path, bb, bb_key, model_path, layers, train_rows, test_rows, device="cuda"):
    bb_dir = msad_root / "features" / bb
    (bb_dir / "train").mkdir(parents=True, exist_ok=True)
    (bb_dir / "test").mkdir(parents=True, exist_ok=True)

    def remaining():
        rem = []
        for sp, rows, mw in (("test", test_rows, None), ("train", train_rows, 16)):
            for r in rows:
                vid = r["id"]
                if not ((bb_dir / sp / f"{vid}.npy").exists() and (bb_dir / sp / f"{vid}.json").exists()):
                    rem.append((sp, r, mw))
        return rem

    if not remaining():
        print(f"[{bb}] All 720 videos already extracted!", flush=True)
        return

    print(f"\n=== Streaming MSAD extraction: {bb} ({bb_key}, layers={layers}) | remaining={len(remaining())} ===", flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    ext = FrozenMLLMExtractor(
        backbone_key=bb_key, model_path=model_path, layers=layers,
        early_stop=True, use_sdpa=True, device=device,
    )
    t0 = time.monotonic()
    total_new = 0
    while True:
        check_no_annotations(media_root)
        rem = remaining()
        if not rem:
            break
        by_stem, by_lower = index_downloaded_mp4s(media_root)
        ready = []
        for sp, r, mw in rem:
            p = by_stem.get(r["id"]) or by_lower.get(r["id"].lower()) or by_stem.get(r["list_stem"]) or by_lower.get(r["list_stem"].lower())
            if p is not None and p.exists():
                ready.append((sp, r, mw, p))
        if not ready:
            if (msad_root / "msad_download_receipt.json").exists():
                missing_ids = [r["id"] for _, r, _ in rem[:10]]
                raise FileNotFoundError(f"Download finished but {len(rem)} MSAD videos unmapped: {missing_ids}")
            print(f"  [{bb}] Waiting 20s for remaining {len(rem)} downloads ...", flush=True)
            time.sleep(20)
            continue

        for sp, r, mw, vpath in ready:
            vid = r["id"]
            out_sub = bb_dir / sp
            fpath = out_sub / f"{vid}.npy"
            jpath = out_sub / f"{vid}.json"
            n_fr, n_segs, seg_idxs, clips = decode_video_segments(
                vpath, segment_frames=24, frames_per_segment=8, max_windows=mw
            )
            feats = ext.extract_clips(clips, batch_size=1)
            if not np.isfinite(feats).all():
                raise ValueError(f"Non-finite features on {bb}/{sp}/{vid}")
            part = out_sub / f"{vid}.npy.part"
            with open(part, "wb") as f:
                np.save(f, feats.astype(np.float32))
            part.replace(fpath)
            rec = {
                "id": vid, "backbone": ext.spec.name, "split": sp,
                "frames": n_fr, "segments": n_segs, "n_extracted": len(seg_idxs),
                "indices": seg_idxs, "layers": layers, "sha256": sha256_file(fpath),
            }
            if sp == "train":
                rec["label"] = int(r["label"])
            jpath.write_text(json.dumps(rec, indent=2) + "\n")
            total_new += 1
            if total_new % 25 == 0:
                print(f"  [{bb}] extracted {720 - len(remaining())}/720 (new={total_new}, {time.monotonic()-t0:.1f}s)", flush=True)

    print(f"  [{bb}] DONE 720/720 in {time.monotonic()-t0:.1f}s!", flush=True)
    del ext
    gc.collect()
    torch.cuda.empty_cache()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--msad-dir", required=True, type=Path, help="MSAD working root containing media/ and features/.")
    p.add_argument("--qwen-model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    p.add_argument("--internvl3-model", default="OpenGVLab/InternVL3-8B")
    p.add_argument("--internvl25-model", default="OpenGVLab/InternVL2_5-8B")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main():
    args = parse_args()
    media_root = args.msad_dir / "media"
    backbones = [
        ("qwen", "qwen2.5-vl-7b", args.qwen_model, [3, 10, 17, 24]),
        ("internvl3", "internvl3-8b", args.internvl3_model, [3, 10, 17, 24]),
        ("internvl25", "internvl2.5-8b", args.internvl25_model, [3, 11, 16, 18, 20, 24, 27, 28]),
    ]
    tr, te = build_canonical_lists(media_root)
    seal_protocol(args.msad_dir, media_root, backbones, tr, te)
    for bb, bb_key, model_path, layers in backbones:
        extract_backbone_streaming(args.msad_dir, media_root, bb, bb_key, model_path, layers, tr, te, device=args.device)
    print("\nALL 3 BACKBONES MSAD STREAMING EXTRACTION COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
