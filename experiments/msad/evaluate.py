#!/usr/bin/env python3
"""
Stage 3 Step 3: Strict Post-Seal Unseal & Evaluation on MSAD (3 Backbones).

ZERO-LEAKAGE PROTOCOL:
1. Asserts msad_protocol_lock.json, msad_selection_lock.json, and msad_prediction_lock.json
   exist and recomputes SHA-256 of every locked prediction .npz file.
2. Uses official Liyun1009/MSAD anomaly_annotation.csv (unsealed strictly AFTER prediction lock).
   CSV schema: name,scenario,total frames,starting frame of anomaly,ending frame of anomaly
   1-based inclusive [start, end] -> 0-based slice [max(0, start-1) : min(n_frames, end)].
3. Computes exact frame-level Within-Video AUC (primary), Pooled Frame ROC-AUC, Pooled Step AP,
   Normal-Video Separation AUC, and tau99 Normal-Video FAR & Recall.
"""
import argparse
import csv
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

HF_TOKEN_PATH = Path.home() / ".cache" / "huggingface" / "token"
ANNOT_URL = "https://huggingface.co/datasets/Liyun1009/MSAD/resolve/main/anomaly_annotation.csv"
CLIP_LEN = 24
BOOT_SEED = 20261204
N_BOOT = 1000
ARM_NAMES = (
    "HiProbe_LN", "S1", "S2", "Visual",
    "Full_BankD", "ConstGate_BankD", "Ungated_BankD",
    "Full_BankB", "Full_BankG16", "Full_BankA",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def expand_clip_scores_to_frames(clip_scores: np.ndarray, n_frames: int) -> np.ndarray:
    arr = np.asarray(clip_scores, dtype=np.float64).reshape(-1)
    if arr.size == n_frames:
        return arr
    rep = np.repeat(arr, CLIP_LEN)
    if rep.size >= n_frames:
        return rep[:n_frames]
    pad = np.full(n_frames - rep.size, arr[-1], dtype=np.float64)
    return np.concatenate([rep, pad])


def clip_pos_neg_counts(y_frames: np.ndarray, n_clips: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact count of positive and negative frames assigned to each clip score."""
    n = y_frames.size
    pos = np.zeros(n_clips, dtype=np.int64)
    neg = np.zeros(n_clips, dtype=np.int64)
    for c in range(n_clips):
        lo = c * CLIP_LEN
        hi = n if c == n_clips - 1 else min(n, (c + 1) * CLIP_LEN)
        if lo >= n:
            break
        seg = y_frames[lo:hi]
        p = int(seg.sum())
        pos[c] = p
        neg[c] = (hi - lo) - p
    return pos, neg


def exact_weighted_roc_ap(scores: np.ndarray, pos_w: np.ndarray, neg_w: np.ndarray) -> tuple[float, float]:
    """Exact tie-aware ROC-AUC and sklearn-exact step AP from grouped (score, pos_w, neg_w)."""
    order = np.argsort(-scores, kind="mergesort")
    s = scores[order]
    p = pos_w[order].astype(np.float64)
    n = neg_w[order].astype(np.float64)
    change = np.empty(s.size, dtype=bool)
    change[0] = True
    change[1:] = s[1:] != s[:-1]
    idx = np.flatnonzero(change)
    p_u = np.add.reduceat(p, idx)
    n_u = np.add.reduceat(n, idx)

    tp = np.cumsum(p_u)
    fp = np.cumsum(n_u)
    total_p = tp[-1]
    total_n = fp[-1]
    if total_p <= 0 or total_n <= 0:
        return float("nan"), float("nan")

    tp0 = np.concatenate(([0.0], tp))
    fp0 = np.concatenate(([0.0], fp))
    auc = 100.0 * float(np.sum((fp0[1:] - fp0[:-1]) * (tp0[1:] + tp0[:-1]) * 0.5) / (total_p * total_n))

    recall = tp / total_p
    recall_prev = np.concatenate(([0.0], recall[:-1]))
    denom = tp + fp
    prec = np.divide(tp, denom, out=np.zeros_like(tp), where=denom > 0)
    ap = 100.0 * float(np.sum((recall - recall_prev) * prec))
    return auc, ap


def parse_msad_annotations(csv_path: Path, video_ids: list, frame_counts: list, train_ids: set):
    raw_text = csv_path.read_text(encoding="utf-8-sig", errors="replace")
    rows = list(csv.reader(l for l in raw_text.splitlines() if l.strip()))
    header = [h.strip().lower() for h in rows[0]]
    assert header[:5] == [
        "name", "scenario", "total frames",
        "starting frame of anomaly", "ending frame of anomaly",
    ], f"Unexpected CSV header: {header}"

    test_by_key = {vid: vid for vid in video_ids}
    test_by_key.update({vid.lower(): vid for vid in video_ids})
    test_nf = {vid: int(nf) for vid, nf in zip(video_ids, frame_counts)}
    train_lower = {t.lower() for t in train_ids}

    intervals_by_id = {vid: [] for vid in video_ids}
    scenario_by_id = {}
    train_matched = 0
    unknown_rows = []
    frame_mismatches = []

    for row in rows[1:]:
        name = row[0].strip()
        scenario = row[1].strip()
        csv_total = int(row[2].strip())
        tail = [c.strip() for c in row[3:] if c.strip() != ""]
        pairs = []
        for i in range(0, len(tail) - 1, 2):
            s, e = int(tail[i]), int(tail[i + 1])
            if s >= 0 and e >= 0:
                if e < s:
                    s, e = e, s
                pairs.append((s, e))

        vid = test_by_key.get(name) or test_by_key.get(name.lower())
        if vid is not None:
            if csv_total != test_nf[vid]:
                frame_mismatches.append((vid, csv_total, test_nf[vid]))
            intervals_by_id[vid].extend(pairs)
            scenario_by_id[vid] = scenario
        elif name in train_ids or name.lower() in train_lower:
            train_matched += 1
        else:
            unknown_rows.append(row)

    assert len(unknown_rows) == 0, f"Unknown CSV rows: {unknown_rows[:5]}"
    print(
        f"CSV audit: test_abnormal={sum(bool(v) for v in intervals_by_id.values())}, "
        f"train_abnormal={train_matched}, unknown={len(unknown_rows)}, frame_mismatches={len(frame_mismatches)}"
    )
    if frame_mismatches:
        print("  Frame diffs (vid, csv, decoded):", frame_mismatches[:10])

    gt_masks = {}
    meta = {
        "total_videos": len(video_ids),
        "abnormal_videos": 0,
        "normal_videos": 0,
        "mixed_videos": 0,
        "all_pos_videos": 0,
        "total_frames": 0,
        "anomalous_frames": 0,
        "train_abnormal_csv_rows": train_matched,
        "unknown_csv_rows": len(unknown_rows),
        "frame_count_mismatches": len(frame_mismatches),
        "frame_count_mismatch_details": frame_mismatches,
        "indexing_convention": "1-based inclusive [start, end] -> 0-based [max(0, start-1) : min(n_frames, end)]",
    }
    for vid, nf in zip(video_ids, frame_counts):
        n_frames = int(nf)
        y = np.zeros(n_frames, dtype=np.uint8)
        for s, e in intervals_by_id[vid]:
            lo = max(0, min(s - 1, n_frames))
            hi = max(lo, min(e, n_frames))
            y[lo:hi] = 1
        gt_masks[vid] = y
        pos = int(y.sum())
        meta["total_frames"] += n_frames
        meta["anomalous_frames"] += pos
        if pos == 0:
            meta["normal_videos"] += 1
        else:
            meta["abnormal_videos"] += 1
            if pos < n_frames:
                meta["mixed_videos"] += 1
            else:
                meta["all_pos_videos"] += 1
    meta["prevalence_pct"] = 100.0 * meta["anomalous_frames"] / max(1, meta["total_frames"])
    return gt_masks, meta, scenario_by_id


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--msad-dir", required=True, type=Path, help="MSAD root containing protocol/manifests/annotation CSV.")
    p.add_argument("--run-dir", type=Path, default=None, help="Directory holding selection/prediction locks & predictions/ (defaults to --msad-dir).")
    p.add_argument("--annotation-csv", type=Path, default=None, help="Path to official anomaly_annotation.csv.")
    p.add_argument("--out-json", type=Path, default=None, help="Output evaluation JSON path (defaults to <run-dir>/msad_evaluation.json).")
    p.add_argument("--replay", action="store_true", help="Skip mtime >= sealed_at_utc check when replaying against an existing annotation CSV.")
    return p.parse_args()


def main():
    args = parse_args()
    t0 = time.monotonic()
    msad_dir = args.msad_dir
    run_dir = args.run_dir or msad_dir
    preds_dir = run_dir / "predictions"
    annot_path = args.annotation_csv or (msad_dir / "anomaly_annotation.csv")

    proto_path = msad_dir / "msad_protocol_lock.json"
    sel_path = run_dir / "msad_selection_lock.json"
    pred_path = run_dir / "msad_prediction_lock.json"
    train_manifest_path = msad_dir / "msad_train_manifest.json"

    for p in (proto_path, sel_path, pred_path, train_manifest_path):
        if not p.is_file():
            raise FileNotFoundError(f"SEAL VIOLATION / MISSING LOCK FILE: {p}")

    proto_lock = json.loads(proto_path.read_text())
    sel_lock = json.loads(sel_path.read_text())
    pred_lock = json.loads(pred_path.read_text())
    train_ids = {r["id"] for r in json.loads(train_manifest_path.read_text())["rows"]}

    assert pred_lock.get("test_annotations_still_absent", False) is True
    verified_pred_hashes = {}
    loaded_npzs = {}
    for bb in ("qwen", "internvl3", "internvl25"):
        entry = pred_lock["panels"][bb]
        npz_path = preds_dir / entry["prediction_file"]
        actual_sha = sha256_file(npz_path)
        assert actual_sha == entry["prediction_sha256"], f"SHA-256 MISMATCH for {bb}"
        verified_pred_hashes[bb] = actual_sha
        loaded_npzs[bb] = np.load(npz_path, allow_pickle=False)
        print(f"[VERIFIED SEAL] {bb}: {npz_path.name} sha256={actual_sha[:16]}...")

    video_ids = [str(x) for x in loaded_npzs["qwen"]["ids"].tolist()]
    frame_counts = [int(x) for x in loaded_npzs["qwen"]["frames"].tolist()]
    clip_counts = [int(x) for x in loaded_npzs["qwen"]["clip_counts"].tolist()]
    for bb in ("internvl3", "internvl25"):
        assert [str(x) for x in loaded_npzs[bb]["ids"].tolist()] == video_ids
        assert [int(x) for x in loaded_npzs[bb]["frames"].tolist()] == frame_counts
        assert [int(x) for x in loaded_npzs[bb]["clip_counts"].tolist()] == clip_counts

    if not annot_path.is_file():
        import requests
        token = HF_TOKEN_PATH.read_text().strip()
        r = requests.get(ANNOT_URL, headers={"Authorization": f"Bearer {token}"}, timeout=(15, 30))
        r.raise_for_status()
        annot_path.write_bytes(r.content)
    annot_unsealed_utc = datetime.fromtimestamp(annot_path.stat().st_mtime, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    annot_sha = sha256_file(annot_path)
    if not args.replay:
        assert annot_unsealed_utc >= pred_lock["sealed_at_utc"]
    print(f"[UNSEALED VERIFIED] anomaly_annotation.csv mtime={annot_unsealed_utc}, sha256={annot_sha[:16]}...")

    gt_masks, gt_meta, _ = parse_msad_annotations(annot_path, video_ids, frame_counts, train_ids)
    print("GT summary:", json.dumps(gt_meta, indent=2))

    n_vids = len(video_ids)
    gt_list = [gt_masks[vid] for vid in video_ids]
    y_all_frames = np.concatenate(gt_list)

    pos_clips_all, neg_clips_all, vid_clip_slice = [], [], []
    is_mixed = np.zeros(n_vids, dtype=bool)
    offset = 0
    for i, (vid, nc) in enumerate(zip(video_ids, clip_counts)):
        p_c, n_c = clip_pos_neg_counts(gt_list[i], nc)
        assert int(p_c.sum() + n_c.sum()) == gt_list[i].size
        pos_clips_all.append(p_c)
        neg_clips_all.append(n_c)
        vid_clip_slice.append((offset, offset + nc))
        offset += nc
        if gt_list[i].any() and not gt_list[i].all():
            is_mixed[i] = True
    pos_clips_flat = np.concatenate(pos_clips_all)
    neg_clips_flat = np.concatenate(neg_clips_all)

    rng = np.random.default_rng(BOOT_SEED)
    boot_idx = rng.integers(0, n_vids, size=(N_BOOT, n_vids))
    boot_mult = np.zeros((N_BOOT, n_vids), dtype=np.int64)
    for b in range(N_BOOT):
        boot_mult[b] = np.bincount(boot_idx[b], minlength=n_vids)
    clip_vid_id = np.repeat(np.arange(n_vids), clip_counts)

    eval_out = {
        "protocol_lock_sha256": sha256_file(proto_path),
        "protocol_sealed_at_utc": proto_lock.get("sealed_at_utc"),
        "selection_lock_sha256": sha256_file(sel_path),
        "selection_sealed_at_utc": sel_lock.get("sealed_at_utc"),
        "prediction_lock_sha256": sha256_file(pred_path),
        "prediction_sealed_at_utc": pred_lock.get("sealed_at_utc"),
        "verified_prediction_npz_sha256": verified_pred_hashes,
        "annotation_unsealed_at_utc": annot_unsealed_utc,
        "annotation_csv_sha256": annot_sha,
        "bootstrap_seed": BOOT_SEED,
        "bootstrap_draws": N_BOOT,
        "ground_truth_summary": gt_meta,
        "backbones": {},
    }

    comparisons = [
        ("Full_BankD", "HiProbe_LN"),
        ("Full_BankD", "S1"),
        ("Full_BankD", "S2"),
        ("Full_BankD", "Visual"),
        ("Full_BankD", "ConstGate_BankD"),
        ("Full_BankD", "Ungated_BankD"),
        ("Full_BankB", "Visual"),
        ("Full_BankG16", "Visual"),
        ("Full_BankA", "Visual"),
        ("Full_BankA", "Full_BankD"),
    ]

    for bb in ("qwen", "internvl3", "internvl25"):
        entry = pred_lock["panels"][bb]
        tau99 = float(entry["tau99"])
        npz = loaded_npzs[bb]
        print(f"\n=== Evaluating MSAD: {bb} (L{entry['layer']}, mode={entry['mode']}, tau99={tau99:.4f}) ===")

        arm_metrics = {}
        arm_op = {}
        boot_curves = {}
        for arm in ARM_NAMES:
            clip_flat = np.asarray(npz[arm], dtype=np.float64)
            assert clip_flat.size == pos_clips_flat.size

            w_per_vid = np.full(n_vids, np.nan, dtype=np.float64)
            fscores = []
            pos_frame_scores, norm_vid_frame_scores = [], []
            norm_alerts = norm_total = abn_hit = abn_total = 0

            for i, (lo, hi) in enumerate(vid_clip_slice):
                cs = clip_flat[lo:hi]
                fs = expand_clip_scores_to_frames(cs, frame_counts[i])
                fscores.append(fs)
                y = gt_list[i]
                if not y.any():
                    norm_total += 1
                    if float(np.max(cs)) >= tau99:
                        norm_alerts += 1
                    norm_vid_frame_scores.append(fs)
                else:
                    pos_mask = y == 1
                    abn_total += int(pos_mask.sum())
                    abn_hit += int((fs[pos_mask] >= tau99).sum())
                    pos_frame_scores.append(fs[pos_mask])
                    if is_mixed[i]:
                        w_per_vid[i] = 100.0 * roc_auc_score(y, fs)

            s_all_frames = np.concatenate(fscores)
            sk_auc = 100.0 * roc_auc_score(y_all_frames, s_all_frames)
            sk_ap = 100.0 * average_precision_score(y_all_frames, s_all_frames)
            fast_auc, fast_ap = exact_weighted_roc_ap(clip_flat, pos_clips_flat, neg_clips_flat)
            assert abs(sk_auc - fast_auc) < 1e-10, f"AUC mismatch: {sk_auc} vs {fast_auc}"
            assert abs(sk_ap - fast_ap) < 1e-10, f"AP mismatch: {sk_ap} vs {fast_ap}"

            pos_cat = np.concatenate(pos_frame_scores)
            nv_cat = np.concatenate(norm_vid_frame_scores)
            nv_auc = 100.0 * roc_auc_score(
                np.concatenate([np.ones(pos_cat.size, dtype=np.uint8), np.zeros(nv_cat.size, dtype=np.uint8)]),
                np.concatenate([pos_cat, nv_cat]),
            )

            arm_metrics[arm] = {
                "within": float(np.nanmean(w_per_vid)),
                "auc": float(sk_auc),
                "ap": float(sk_ap),
                "nv_auc": float(nv_auc),
            }
            arm_op[arm] = {
                "tau99": tau99,
                "normal_video_far_pct": 100.0 * norm_alerts / max(1, norm_total),
                "anomalous_frame_recall_pct": 100.0 * abn_hit / max(1, abn_total),
                "normal_alerts": norm_alerts,
                "normal_videos": norm_total,
            }

            order = np.argsort(-clip_flat, kind="mergesort")
            s_ord = clip_flat[order]
            change = np.empty(s_ord.size, dtype=bool)
            change[0] = True
            change[1:] = s_ord[1:] != s_ord[:-1]
            tie_idx = np.flatnonzero(change)
            p_ord = pos_clips_flat[order].astype(np.float64)
            n_ord = neg_clips_flat[order].astype(np.float64)
            vid_ord = clip_vid_id[order]

            b_within = np.empty(N_BOOT, dtype=np.float64)
            b_auc = np.empty(N_BOOT, dtype=np.float64)
            b_ap = np.empty(N_BOOT, dtype=np.float64)
            for b in range(N_BOOT):
                m_v = boot_mult[b]
                mw = m_v[is_mixed]
                b_within[b] = float(np.sum(w_per_vid[is_mixed] * mw) / np.sum(mw)) if mw.sum() > 0 else np.nan
                c_mult = m_v[vid_ord]
                p_u = np.add.reduceat(p_ord * c_mult, tie_idx)
                n_u = np.add.reduceat(n_ord * c_mult, tie_idx)
                tp = np.cumsum(p_u)
                fp = np.cumsum(n_u)
                tot_p, tot_n = tp[-1], fp[-1]
                if tot_p > 0 and tot_n > 0:
                    tp0 = np.concatenate(([0.0], tp))
                    fp0 = np.concatenate(([0.0], fp))
                    b_auc[b] = 100.0 * float(np.sum((fp0[1:] - fp0[:-1]) * (tp0[1:] + tp0[:-1]) * 0.5) / (tot_p * tot_n))
                    rec = tp / tot_p
                    rec_prev = np.concatenate(([0.0], rec[:-1]))
                    den = tp + fp
                    prec = np.divide(tp, den, out=np.zeros_like(tp), where=den > 0)
                    b_ap[b] = 100.0 * float(np.sum((rec - rec_prev) * prec))
                else:
                    b_auc[b] = np.nan
                    b_ap[b] = np.nan

            boot_curves[arm] = {"within": b_within, "auc": b_auc, "ap": b_ap}
            m = arm_metrics[arm]
            op = arm_op[arm]
            print(f"  {arm:16s} | Within={m['within']:6.2f} AUC={m['auc']:6.2f} AP={m['ap']:6.2f} NV={m['nv_auc']:6.2f} | FAR={op['normal_video_far_pct']:5.1f}% Rec={op['anomalous_frame_recall_pct']:5.1f}%")

        paired = {}
        for a, b in comparisons:
            comp = {}
            for k in ("within", "auc", "ap"):
                diffs = boot_curves[a][k] - boot_curves[b][k]
                diffs = diffs[~np.isnan(diffs)]
                lo, hi = np.percentile(diffs, [2.5, 97.5])
                comp[k] = {
                    "delta": float(arm_metrics[a][k] - arm_metrics[b][k]),
                    "ci95": [float(lo), float(hi)],
                }
            paired[f"{a}_minus_{b}"] = comp
            w, au, ap = comp["within"], comp["auc"], comp["ap"]
            print(f"    {a:13s}-{b:15s}: Within={w['delta']:+.2f}[{w['ci95'][0]:+.2f},{w['ci95'][1]:+.2f}] | AUC={au['delta']:+.2f}[{au['ci95'][0]:+.2f},{au['ci95'][1]:+.2f}] | AP={ap['delta']:+.2f}[{ap['ci95'][0]:+.2f},{ap['ci95'][1]:+.2f}]")

        eval_out["backbones"][bb] = {
            "layer": entry["layer"],
            "mode": entry["mode"],
            "tau99": tau99,
            "const_gate_weight": entry["const_gate_weight"],
            "selection_detail": sel_lock["decisions"][bb],
            "scores": arm_metrics,
            "operating_point_tau99": arm_op,
            "paired": paired,
        }

    out_path = args.out_json or (run_dir / "msad_evaluation.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(eval_out, indent=2) + "\n")
    print(f"\nDONE in {time.monotonic() - t0:.1f}s! SAVED {out_path} (sha256={sha256_file(out_path)[:16]}...)")


if __name__ == "__main__":
    main()
