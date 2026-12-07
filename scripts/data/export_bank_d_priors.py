#!/usr/bin/env python3
"""Extract the Bank D sentence pair, or export its exact sealed directions."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from gateprop_vad.config import BACKBONE_REGISTRY
from gateprop_vad.prompts import BANK_D_GENERIC_PAIR


BANK = "BankD_Generic_1x1"
VERSION = "v1"
BACKBONES = {
    "qwen": ("qwen2.5-vl-7b", (3, 10, 17, 24)),
    "internvl3": ("internvl3-8b", (3, 10, 17, 24)),
    "internvl25": ("internvl2.5-8b", (3, 11, 16, 18, 20, 24, 27, 28)),
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_sealed_direction(source: Path, receipt: Path, backbone: str, layers: tuple[int, ...]):
    meta = json.loads(receipt.read_text(encoding="utf-8"))
    source_sha = sha256(source)
    if meta["sha256"] != source_sha:
        raise ValueError("Sealed prior SHA-256 differs from its receipt.")
    if meta["backbone"] != backbone or meta["layers"] != list(layers):
        raise ValueError("Sealed receipt declares a different backbone or layer order.")
    if meta["sentences"]["D"] != list(BANK_D_GENERIC_PAIR):
        raise ValueError("Sealed directions were built from a different sentence pair.")
    bundle = torch.load(source, map_location="cpu", weights_only=True)
    if bundle["layers"] != list(layers) or list(bundle["D"].shape) != meta["D_shape"]:
        raise ValueError("Sealed directions differ from the receipt's layer order or shape.")
    return bundle["D"].contiguous(), meta["source_model_config_sha256"], source_sha


def extract_direction(model_dir: Path, backbone: str, layers: tuple[int, ...]):
    config_sha = sha256(model_dir / "config.json")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(42)

    from gateprop_vad.backbones import FrozenMLLMExtractor

    encoder = FrozenMLLMExtractor(backbone, model_path=str(model_dir), layers=layers, early_stop=True)
    anomaly, normal = BANK_D_GENERIC_PAIR
    raw = encoder.extract_text_priors([anomaly], [normal])
    shape = (raw["hidden_dim"],)
    anomalous = F.layer_norm(raw["P_anom_raw"], shape)
    ordinary = F.layer_norm(raw["P_norm_raw"], shape)
    return F.normalize(anomalous[0] - ordinary[0], dim=-1).contiguous(), config_sha


def assert_exact(reference: torch.Tensor, released: torch.Tensor) -> dict[str, float]:
    old = reference.numpy()
    new = released.numpy()
    if old.dtype != new.dtype or old.shape != new.shape or old.tobytes() != new.tobytes():
        raise ValueError("Reloaded Bank D differs in shape, dtype or bytes.")
    differences = {"max_abs_diff": float(np.max(np.abs(old - new)))}
    # Reproduce the two sealed readers: Stage 1 uses an FP64 norm, MSAD uses an FP32 norm.
    for endpoint, dtype in (("stage1", np.float64), ("msad", np.float32)):
        a = np.stack([row.astype(np.float64) / max(float(np.linalg.norm(row.astype(dtype))), 1e-12) for row in old])
        b = np.stack([row.astype(np.float64) / max(float(np.linalg.norm(row.astype(dtype))), 1e-12) for row in new])
        if a.tobytes() != b.tobytes():
            raise ValueError(f"Reloaded Bank D changes {endpoint} normalized directions.")
        differences[f"{endpoint}_max_abs_diff"] = float(np.max(np.abs(a - b)))
    return differences


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backbone", choices=BACKBONES)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--sealed-source", type=Path, help="Verified frozen source tensor bundle.")
    source.add_argument("--model-dir", type=Path, help="Local frozen checkpoint for text extraction on CUDA.")
    parser.add_argument("--source-receipt", type=Path, help="Required provenance receipt for --sealed-source.")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if bool(args.sealed_source) != bool(args.source_receipt):
        parser.error("--sealed-source and --source-receipt must be supplied together")
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")

    backbone, layers = BACKBONES[args.backbone]
    source_sha = None
    if args.sealed_source:
        direction, config_sha, source_sha = read_sealed_direction(args.sealed_source, args.source_receipt, backbone, layers)
    else:
        direction, config_sha = extract_direction(args.model_dir, backbone, layers)
    expected_shape = (len(layers), BACKBONE_REGISTRY[backbone].hidden_dim)
    if direction.shape != expected_shape or direction.dtype != torch.float32 or not torch.isfinite(direction).all():
        raise ValueError(f"Expected finite float32 Bank D directions of shape {expected_shape}.")

    meta = {
        "bank": BANK, "version": VERSION, "backbone": backbone, "layers": list(layers),
        "sentences": list(BANK_D_GENERIC_PAIR), "model_config_sha256": config_sha,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_suffix(".partial.pt")
    torch.save({**meta, "d_text": direction.clone()}, partial)
    released = torch.load(partial, map_location="cpu", weights_only=True)
    if set(released) != {*meta, "d_text"} or any(released[key] != value for key, value in meta.items()):
        raise ValueError("Reloaded Bank D metadata differs from its export schema.")
    differences = assert_exact(direction, released["d_text"])
    partial.rename(args.output)
    print(json.dumps({
        **meta, "source_sha256": source_sha, "output": args.output.name, "sha256": sha256(args.output),
        "direction_sha256": hashlib.sha256(direction.numpy().tobytes()).hexdigest(),
        "shape": list(direction.shape), "dtype": "float32", "torch_version": str(torch.__version__),
        "comparison": "sealed directions" if source_sha else "freshly extracted directions",
        **differences,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
