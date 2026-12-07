"""Frozen Qwen L24 controls, operating points, and the UCF normal lexicon baseline."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
import torch

from gateprop_vad.artifacts import checkpoints_root
from gateprop_vad.backbones import FrozenMLLMExtractor
from gateprop_vad.gated_lasp import PriorCalibrator, compute_text_cosine_1d
from gateprop_vad.logit_lens import ZeroGenLogitLens
from gateprop_vad.metrics import bootstrap_and_verify
from gateprop_vad.prompts import BANK_D_SINGLE_ANOM, BANK_D_SINGLE_NORM
from gateprop_vad.sp_ftap import DiagonalWhitener, apply_sp_ftap, light_denoise, smooth_1d
from gateprop_vad.cli.train import _load_feature_file, _prepare_eval_ground_truth


PACKAGE = Path(__file__).resolve().parents[2]
CHECKPOINTS = checkpoints_root(PACKAGE)
CASES = {"Explosion010_x264", "Robbery137_x264", "RoadAccidents016_x264", "Shooting015_x264"}
MODELS = ("Visual", "UngatedA", "ConstantA", "GateD", "GateA")
EXPECTED = {
    "ucf": "029dfba82f703564c0e3a4439ba2bdcc75441064c4e15e57b376450347a6a6e9",
    "xd": "398273ba0ba2c90e59a016e118ed12fe8e02bab1e0c286f726f8fcd1366bc5ac",
    "prior": "7a2d2dadfd135b42894987d3c75c1abb1e8c51ff96bd7a7b6236aa2e07893263",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_locked(domain):
    path = CHECKPOINTS / "probes" / f"Qwen2.5-VL-7B_{domain}_L24_v4_HybridMIL_fp64.pt"
    prior = CHECKPOINTS / "priors" / "qwen_lang_priors.pt"
    if digest(path) != EXPECTED[domain] or digest(prior) != EXPECTED["prior"]:
        raise ValueError("Frozen checkpoint or prior hash differs from protocol.")
    return (torch.load(path, map_location="cpu", weights_only=False),
            torch.load(prior, map_location="cpu", weights_only=False))


def visual_features(arr, ck, device):
    whitener = DiagonalWhitener(np.asarray(ck["mus"]), np.asarray(ck["stds"]), ck["clip"])
    zw = whitener.transform(arr, ck["lidxs"])
    feats, nbr, weights = apply_sp_ftap(zw, ck["st_pre"], ck["sf"], device=device)
    return feats.astype(np.float64), nbr, weights


def fit_training_controls(rows, folder, domain, ck, direction, lens, output, device):
    gates, normal_gates, generic_cos, normal_h = [], [], [], []
    ids = []
    skipped = []
    for row in rows:
        try:
            x = _load_feature_file(folder, row["id"])
        except FileNotFoundError:
            bad = (PACKAGE / "splits/xd_corrupted_train_skipped.txt").read_text(encoding="utf-8")
            if domain != "xd" or row["id"] not in bad:
                raise
            skipped.append(row["id"])
            continue
        ids.append(row["id"])
        xf, _, _ = visual_features(x, ck, device)
        p = expit(xf @ ck["w_v4"] + ck["b_v4"])
        gates.append(p)
        generic_cos.append(compute_text_cosine_1d(x, direction, 3))
        if int(row["label"]) == 0:
            normal_gates.append(p)
            if domain == "ucf":
                normal_h.append(x[:, 3, :].copy())
    if len(ids) != {"ucf": 1316, "xd": 3953}[domain] or len(ids) != len(set(ids)):
        raise ValueError("Unexpected training split")
    if domain == "ucf":
        if len(normal_h) != 637:
            raise ValueError("Unexpected UCF normal training count")
        np.save(output / "qwen_ucf_normal_lexicon.npy", lens.fit_normal_baseline(normal_h))
    d = np.concatenate(generic_cos)
    return {
        "videos": len(ids), "normal_videos": len(normal_gates), "clips": sum(map(len, gates)),
        "normal_clips": sum(map(len, normal_gates)), "skipped": skipped,
        "id_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
        "constant": float(np.concatenate(gates).mean()),
        "tau99": float(np.quantile(np.concatenate(normal_gates), 0.99)),
        "generic_mean": float(d.mean()), "generic_std": float(d.std()),
    }


def normal_video_alerts_by_length(rows, curves, threshold):
    """Summarize fixed-threshold alerts within thirds of each dataset's normal test videos."""
    normal = sorted(
        (index for index, row in enumerate(rows) if int(row["label"]) == 0),
        key=lambda i: (int(rows[i]["frames"]), rows[i]["id"]),
    )
    records = []
    for i in normal:
        alerts = {key: bool(np.max(curves[key][i]) >= threshold) for key in ("Visual", "UngatedA", "GateA")}
        records.append({"id": rows[i]["id"], "frames": int(rows[i]["frames"]), "alert": alerts})

    strata = []
    for name, indices in zip(("short", "middle", "long"), np.array_split(np.arange(len(records)), 3)):
        videos = [records[i] for i in indices]
        strata.append({
            "length_group": name, "videos": len(videos),
            "frame_range": [videos[0]["frames"], videos[-1]["frames"]],
            "alerts": {key: sum(v["alert"][key] for v in videos) for key in ("Visual", "UngatedA", "GateA")},
        })
    return {"tau99": threshold, "strata": strata, "videos": records}


def run_domain(root, domain, generic, output, device):
    q = root / "qwen_bag_scale_20261121"
    bench = root / "rank2_paper_benchmark_20261119"
    if domain == "ucf":
        tr = read(q / "full_pool_manifest.json")["rows"]
        te = read(bench / "ucf_test_axis.json")["rows"]
        tr_dir, te_dir = q / "features", root / "rank2_endpoint_coverage_20261120/official/features"
    else:
        xd = q / "sci_q1_xd_violence"
        manifest = read(xd / "xd_full_manifest.json")
        tr, te = manifest["train"], manifest["test"]
        tr_dir, te_dir = xd / "features_train", xd / "features_test"
    ck, pr = load_locked(domain)
    a = pr["d_text"][3].numpy()
    lens = ZeroGenLogitLens(pr["rms_weight"].numpy(), pr["rms_eps"], pr["U_concept"].numpy(),
                            pr["pos_words"], pr["neg_words"])
    train = fit_training_controls(tr, tr_dir, domain, ck, generic, lens, output, device)
    save(output / f"{domain}_training.json", train)
    print(domain, "training controls ready", flush=True)
    labels = read(bench / f"{domain}_label_lock.json")
    truth = _prepare_eval_ground_truth(te, labels)
    curves = {k: [] for k in MODELS}
    examples = {}
    for row in te:
        x = _load_feature_file(te_dir, row["id"])
        xf, nbr, w = visual_features(x, ck, device)
        lv = xf @ ck["w_v4"] + ck["b_v4"]
        pv = expit(lv)
        za = smooth_1d(PriorCalibrator(ck["zmu"], ck["zstd"]).transform(compute_text_cosine_1d(x, a, 3)), nbr, w)
        zd = smooth_1d(PriorCalibrator(train["generic_mean"], train["generic_std"]).transform(
            compute_text_cosine_1d(x, generic, 3)), nbr, w)
        gains = (0, za, train["constant"] * za, pv * zd, pv * za)
        for key, gain in zip(MODELS, gains):
            curves[key].append(light_denoise(expit(lv + ck["gamma"] * gain)))
        if row["id"] in CASES:
            gate = curves["GateA"][-1]
            peak = int(np.argmax(gate))
            toks = lens.attribute_segment(lens.delta_logits(x[peak:peak + 1, 3])[0],
                                          top_k=3, collapse_variants=False)
            examples[row["id"]] = {"frames": row["frames"], "intervals": labels["intervals"][row["id"]],
                                   "Visual": curves["Visual"][-1].tolist(), "GateA": gate.tolist(),
                                   "peak": peak, "top_tokens": toks}
    pairs = [("GateA", b) for b in ("GateD", "ConstantA", "UngatedA", "Visual")]
    metrics = bootstrap_and_verify(*truth, curves, pairs=pairs, verify_keys=list(MODELS))
    official = metrics["scores_pct"]["GateA"]
    if (domain == "ucf" and abs(official["roc_auc"] - 86.58) > 0.011
            or domain == "xd" and abs(official["ap"] - 84.67) > 0.011):
        raise ValueError(f"Official benchmark replay mismatch: {official}")
    save(output / f"{domain}_controls.json", {"train": train, **metrics})
    save(output / f"{domain}_normal_video_alerts.json", normal_video_alerts_by_length(te, curves, train["tau99"]))
    if examples:
        save(output / "ucf_examples.json", examples)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive-root", type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = FrozenMLLMExtractor("qwen2.5-vl-7b", args.model, layers=[24], device=args.device)
    d = model.extract_text_priors(BANK_D_SINGLE_ANOM, BANK_D_SINGLE_NORM)["d_text"][0].numpy()
    del model
    torch.cuda.empty_cache()
    np.save(args.output / "qwen_L24_generic_direction.npy", d)
    for domain in ("ucf", "xd"):
        run_domain(args.archive_root, domain, d, args.output, args.device)


if __name__ == "__main__":
    main()
