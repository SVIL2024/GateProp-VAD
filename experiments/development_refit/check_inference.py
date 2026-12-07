"""Replay three fixed videos per panel through the released inference entry point."""
import argparse
import json
from pathlib import Path

import numpy as np

from experiments.development_refit.development import CHECKPOINTS, PATHS, PROTOCOL, digest, feature_path, load_array
from gateprop_vad.config import BACKBONE_REGISTRY
from gateprop_vad.cli.infer import infer_from_features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--features", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--feature-paths", type=Path, help="Cache path map for an existing installation.")
    parser.add_argument("--out-json", type=Path, help="Write the receipt to a separate file.")
    args = parser.parse_args()
    paths = PATHS if args.feature_paths is None else json.loads(args.feature_paths.read_bytes())
    lock = json.loads((args.run / "prediction_lock.json").read_bytes())
    selections = json.loads((args.run / "selection_lock.json").read_bytes())["decisions"]
    checks = []
    for panel, decision in selections.items():
        bb, ds = panel.split("__")
        model = PROTOCOL["backbones"][bb]
        spec = BACKBONE_REGISTRY[model["registry"]]
        ck = args.run / "checkpoints" / (panel + ".pt")
        pred = args.run / "predictions" / (panel + ".npz")
        if (digest(ck) != lock["panels"][panel]["checkpoint_sha256"]
                or digest(pred) != lock["panels"][panel]["file_sha256"]):
            raise ValueError(f"Checkpoint or prediction file changed for {panel}")
        with np.load(pred, allow_pickle=False) as saved:
            ids = saved["ids"].tolist()
            sections = np.split(saved["Full"], np.cumsum(saved["clip_counts"])[:-1])
            for i in (0, len(ids) // 2, len(ids) - 1):
                array, order = load_array(feature_path(args.features, bb, ds, "test", ids[i], paths=paths), spec)
                output = infer_from_features(array, ck, CHECKPOINTS / "priors" / model["prior"],
                                             device=args.device, top_k_concepts=0, feature_layers=order)
                if output["mode"] != decision["selection"]["mode"]:
                    raise ValueError(f"Inference did not use the locked fusion rule for {panel}")
                error = float(np.max(np.abs(np.asarray(output["segment_scores"]) - sections[i])))
                # The public JSON inference interface reports six decimal places.
                np.testing.assert_allclose(output["segment_scores"], sections[i], atol=5.01e-7, rtol=0)
                checks.append({"panel": panel, "video": ids[i], "clips": len(sections[i]),
                               "maximum_absolute_error": error})
    receipt = {"prediction_lock_sha256": digest(args.run / "prediction_lock.json"), "checks": checks}
    output = args.out_json or args.run / "inference_parity.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {len(checks)} trajectories and {sum(row['clips'] for row in checks)} clip scores.")


if __name__ == "__main__":
    main()
