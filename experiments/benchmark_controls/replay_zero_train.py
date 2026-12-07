"""Replay Table I from the nine frozen test caches without opening training features."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
import torch

from gateprop_vad.gated_lasp import zero_train_ftap
from gateprop_vad.cli.train import _load_feature_file
from experiments.benchmark_controls.evaluate import read, save


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    archive = args.archive_root
    q = archive / "qwen_bag_scale_20261121"
    tip = q / "sci_q1_tip_upgrades"
    bench = archive / "rank2_paper_benchmark_20261119"
    iv = tip / "internvl25"
    xd = q / "sci_q1_xd_violence"
    setups = {
        "qwen2.5-vl-7b": (q / "sci_q1_innovations/qwen_lang_priors.pt",
                          [archive / "rank2_endpoint_coverage_20261120/official/features",
                           xd / "features_test", q / "sci_q1_shanghaitech/features"]),
        "internvl2.5-8b": (iv / "internvl25_lang_priors.pt",
                           [iv / "ucf/features", iv / "xd/features_test", iv / "sh/features"]),
        "internvl3-8b": (q / "sci_q1_internvl_sh/internvl_lang_priors.pt",
                         [tip / "internvl_ucf/features", tip / "internvl_xd/features_test",
                          q / "sci_q1_internvl_sh/features"]),
    }
    rows = (read(bench / "ucf_test_axis.json")["rows"], read(xd / "xd_full_manifest.json")["test"],
            read(iv / "sh/internvl25_sh_manifest.json")["test"])
    locks = [read(bench / f"{d}_label_lock.json")["intervals"] for d in ("ucf", "xd")]
    output = {}
    torch.set_num_threads(2)
    for model, (prior, folders) in setups.items():
        priors = torch.load(prior, map_location="cpu", weights_only=False)
        output[model] = {}
        for i, (dataset, video_rows, folder) in enumerate(zip(("ucf", "xd", "sh"), rows, folders)):
            truths, scores = [], []
            for row in video_rows:
                sid = row["id"]
                feats = _load_feature_file(folder, sid, prefix="test_")
                if i < 2:
                    truth = np.zeros(row["frames"], dtype=np.uint8)
                    for start, end in locks[i][sid]:
                        truth[start:end] = 1
                else:
                    frames = read(folder / f"test_{sid}.json")["frames"]
                    truth = np.load(row["mask_path"]) if row["label"] else np.zeros(frames, dtype=np.uint8)
                    if len(truth) != frames:
                        raise ValueError(sid)
                clip = zero_train_ftap(feats, priors, model, args.device)
                if len(clip) != (len(truth) + 23) // 24:
                    raise ValueError(sid)
                truths.append(truth)
                scores.append(np.repeat(clip, 24)[:len(truth)])
            y, s = np.concatenate(truths), np.concatenate(scores)
            output[model][dataset] = {
                "videos": len(scores), "frames": len(y), "positive": int(y.sum()),
                "auc": float(100 * roc_auc_score(y, s)), "ap": float(100 * average_precision_score(y, s)),
            }
            print(model, dataset, output[model][dataset], flush=True)
            save(args.output, output)


if __name__ == "__main__":
    main()
