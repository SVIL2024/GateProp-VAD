"""Score sealed predictions and standardize XD frame prevalence to an identical value."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from gateprop_vad.metrics import ranked_counts

HERE = Path(__file__).resolve().parent
PROTOCOL = json.loads((HERE / "protocol.json").read_bytes())
ARMS = ("Full", "S1", "S2", "Visual")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cluster_weights(count, seed):
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(count, np.full(count, 1 / count), size=PROTOCOL["bootstrap_draws"])
    return np.vstack((np.ones(count, dtype=int), draws))


def ranking(ranks, weights, reference=None):
    """Compute exact tie-aware AUC and step AP with weighted positive and negative counts."""
    starts, positive, negative, groups = ranks
    mult = weights[groups]
    hit = np.add.reduceat(positive * mult, starts)
    miss = np.add.reduceat(negative * mult, starts)
    tp, fp = np.cumsum(hit), np.cumsum(miss)
    pos, neg = tp[-1], fp[-1]
    if not pos or not neg:
        raise ValueError("Bootstrap draw contains only one frame class")
    auc = np.sum(miss * (tp - 0.5 * hit)) / (float(pos) * neg)
    if reference is None:
        pred_pos = tp + fp
    else:
        # Multiplying all positive weights by a common constant leaves recall unchanged.
        pred_pos = tp + fp * ((1 - reference) * pos / (reference * neg))
    precision = np.divide(tp, pred_pos, out=np.zeros(len(tp)), where=pred_pos > 0)
    return 100 * auc, 100 * np.sum(hit * precision) / pos


def interval(values):
    return {"delta": float(values[0]), "ci95": np.quantile(values[1:], [0.025, 0.975]).tolist()}


def evaluate_slice(data, axis, ids, seed, standardized=False, point_only=False):
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate ID")
    levels, video_groups = np.unique([axis[v]["group"] for v in ids], return_inverse=True)
    labels, npos, nneg, spans = [], [], [], []
    for v in ids:
        row = axis[v]
        y = np.zeros(row["frames"], dtype=np.uint8)
        for start, stop in row["intervals"]:
            if not 0 <= start < stop <= len(y):
                raise ValueError(f"Invalid frame interval in {v}")
            y[start:stop] = 1
        span = np.minimum(24, len(y) - np.arange(0, len(y), 24))
        pos = np.add.reduceat(y, np.arange(0, len(y), 24), dtype=np.int64)
        labels.append(y)
        npos.append(pos)
        nneg.append(span - pos)
        spans.append(span)
    lens = [len(x) for x in npos]
    counts = np.column_stack((np.concatenate(npos), np.concatenate(nneg)))
    groups = np.repeat(video_groups, lens)
    frames = np.concatenate(labels)
    reference = PROTOCOL["xd_reference_prevalence"] if standardized else None
    W = cluster_weights(len(levels), seed)
    if point_only:
        W = W[:1]
    out = {"videos": len(ids), "groups": len(levels), "frames": len(frames), "positive_frames": int(frames.sum()),
           "mixed_videos": sum(bool(y.min() != y.max()) for y in labels), "prevalence": float(frames.mean()),
           "reference_prevalence": reference, "scores": {}, "paired": {}}
    estimates = {}
    for arm in ARMS:
        curves = [data[arm][v] for v in ids]
        if [len(x) for x in curves] != lens:
            raise ValueError(f"Prediction and frame axes disagree for {arm}")
        v_scores = np.concatenate(curves)
        ranks = ranked_counts(v_scores, counts[:, 0], counts[:, 1], groups)
        values = np.array([ranking(ranks, w, reference) for w in W])
        expanded = np.concatenate([np.repeat(x, s) for x, s in zip(curves, spans)])
        ref_weights = None if reference is None else np.where(
            frames, reference / int(frames.sum()), (1 - reference) / int((frames == 0).sum()))
        expected = [roc_auc_score(frames, expanded), average_precision_score(frames, expanded, sample_weight=ref_weights)]
        np.testing.assert_allclose(values[0], 100 * np.asarray(expected), rtol=0, atol=2e-8)
        within = []
        group_ids = []
        for y, c, s, g in zip(labels, curves, spans, video_groups):
            if y.min() != y.max():
                within.append(100 * roc_auc_score(y, np.repeat(c, s)))
                group_ids.append(g)
        group_sum = np.bincount(group_ids, weights=within, minlength=len(levels))
        group_n = np.bincount(group_ids, minlength=len(levels))
        within_scores = (W @ group_sum) / (W @ group_n)
        estimates[arm] = np.column_stack((values, within_scores))
        out["scores"][arm] = dict(zip(("auc", "ap", "within"), estimates[arm][0].tolist()))
    if not point_only:
        for other in ("S1", "S2", "Visual"):
            diff = estimates["Full"] - estimates[other]
            out["paired"][other] = {k: interval(diff[:, i]) for i, k in enumerate(("auc", "ap", "within"))}
    return out, estimates


def score_panel(tag, file, ds, axis, unseen):
    with np.load(file, allow_pickle=False) as f:
        ids = f["ids"].tolist()
        boundaries = np.cumsum(f["clip_counts"])[:-1]
        data = {arm: dict(zip(ids, np.split(f[arm], boundaries))) for arm in ARMS}
    if set(ids) != set(axis) or len(ids) != len(axis):
        raise ValueError(f"Evaluation coverage mismatch in {tag}")
    seed = PROTOCOL["bootstrap_seed"]
    result = {}
    if not tag.startswith("historical"):
        result["official"], _ = evaluate_slice(data, axis, ids, seed)
    if ds == "xd":
        paired = []
        slices = [[vid for vid in ids if (vid in unseen) == flag] for flag in (True, False)]
        if set(axis[v]["group"] for v in slices[0]) & set(axis[v]["group"] for v in slices[1]):
            raise ValueError("A prefix crosses XD slices")
        for i, (name, members) in enumerate(zip(("267", "533"), slices)):
            if len(members) != int(name):
                raise ValueError("Invalid XD slice membership")
            raw, _ = evaluate_slice(data, axis, members, seed + i + 1, point_only=True)
            adjusted, est = evaluate_slice(data, axis, members, seed + i + 1, standardized=True)
            result[name] = {"observed": raw, "at_20pct": adjusted}
            paired.append({k: est["Full"][:, 1] - est[k][:, 1] for k in ("S1", "S2")})
        result["gain_533_minus_267"] = {k: interval(paired[1][k] - paired[0][k]) for k in ("S1", "S2")}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--axis", default=HERE / "evaluation_axis.json.gz", type=Path)
    args = p.parse_args()
    lockfile = args.run / "prediction_lock.json"
    lock = json.loads(lockfile.read_bytes())
    selection_file = args.run / "selection_lock.json"
    selection = json.loads(selection_file.read_bytes())
    if lock["selection_sha256"] != sha(selection_file) or selection["protocol_sha256"] != sha(HERE / "protocol.json"):
        raise ValueError("Selection or protocol hash mismatch")
    expected = set(selection["decisions"]) | {
        "historical__qwen__L24", "historical__internvl3__L24",
        "historical__internvl25__L16", "historical__internvl25__Sem4_16_18_20_24"}
    if set(lock["panels"]) != expected:
        raise ValueError("Incomplete predictions")
    for tag, record in lock["panels"].items():
        if record["file_sha256"] != sha(args.run / "predictions" / f"{tag}.npz"):
            raise ValueError(f"Prediction hash mismatch in {tag}")
    axis = json.loads(gzip.decompress(args.axis.read_bytes()))
    unseen = set((HERE.parents[1] / "splits/xd267_source_disjoint_ids.txt").read_text(encoding="utf-8").splitlines())
    results = {}
    for tag in sorted(expected):
        ds = "xd" if tag.startswith("historical") else tag.split("__")[1]
        results[tag] = score_panel(tag, args.run / "predictions" / f"{tag}.npz", ds, axis[ds], unseen)
        print(f"Verified metrics for {tag}", flush=True)
    out = {"protocol_sha256": selection["protocol_sha256"], "selection_sha256": sha(selection_file),
           "predictions_sha256": sha(lockfile), "evaluation_axis_sha256": sha(args.axis), "panels": results}
    (args.run / "evaluation.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
