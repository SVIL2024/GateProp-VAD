"""Score a single canonical cached video under the Table I zero-training protocol."""

import argparse
import json
from pathlib import Path

import torch

from gateprop_vad.config import BACKBONE_REGISTRY
from gateprop_vad.gated_lasp import zero_train_ftap
from gateprop_vad.layers import load_feature_cache


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--feat-npy", type=Path, required=True)
    p.add_argument("--priors", type=Path, required=True)
    p.add_argument("--backbone", choices=sorted(BACKBONE_REGISTRY), required=True)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = p.parse_args()
    feats, layers = load_feature_cache(args.feat_npy, BACKBONE_REGISTRY[args.backbone])
    priors = torch.load(args.priors, map_location="cpu", weights_only=False)
    values = zero_train_ftap(feats, priors, args.backbone, args.device, feature_layers=layers)
    print(json.dumps({"protocol": "ZeroTrain_FTAP", "segment_scores": values.tolist()}, indent=2))


if __name__ == "__main__":
    main()
