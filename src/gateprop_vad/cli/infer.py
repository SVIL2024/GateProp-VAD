#!/usr/bin/env python3
"""Out-of-the-box single-video (or cached .npy feature) inference with released FP64 probes.

Supports:
  1. Direct video file (.mp4/.avi) or frame folder (Stage I frozen MLLM + Stages II-IV)
  2. Cached feature array (--feat-npy, runs Stages II-IV from frozen clip states)
  3. Optional Stage IV Zero-Gen Logit-Lens Top-K concept attribution at predicted peak
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch

from gateprop_vad.config import BACKBONE_REGISTRY, BackboneSpec, UnifiedHyperParams
from gateprop_vad.gated_lasp import PriorCalibrator, compute_text_cosine_1d, fuse_gated_lasp
from gateprop_vad.layers import (
    cache_layer_numbers, layer_positions, load_feature_cache, probe_visual_layers, text_prior_directions,
)
from gateprop_vad.logit_lens import ZeroGenLogitLens
from gateprop_vad.sp_ftap import DiagonalWhitener, apply_sp_ftap


def load_probe_checkpoint(ckpt_path: Path) -> dict:
    """Load either official released server probe checkpoints or train_and_eval.py checkpoints."""
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    means = raw["mus"] if "mus" in raw else raw["means"]
    stds = raw["stds"]
    clip_val = float(raw["clip"] if "clip" in raw else raw.get("clip_val", 10.0))
    prior_mean = float(raw["zmu"] if "zmu" in raw else raw["prior_mean"])
    prior_std = float(raw["zstd"] if "zstd" in raw else raw["prior_std"])
    return {
        "backbone": raw.get("backbone", ""),
        "spec": raw.get("spec", ""),
        "lidxs": tuple(int(i) for i in raw.get("lidxs", ())),
        "visual_layers": tuple(int(layer) for layer in raw.get("visual_layers", ())),
        "text_layer": raw.get("text_layer"),
        "mode": raw.get("mode", "gate_only"),
        "whitener": DiagonalWhitener(means=np.asarray(means, dtype=np.float32), stds=np.asarray(stds, dtype=np.float32), clip_val=clip_val),
        "calibrator": PriorCalibrator(mean=prior_mean, std=prior_std),
        "w_v4": np.asarray(raw["w_v4"], dtype=np.float64),
        "b_v4": float(raw["b_v4"]),
        "sigma_t": float(raw.get("st_pre", 3.0)),
        "sigma_f": float(raw.get("sf", 0.45)),
        "gamma": float(raw.get("gamma", 1.5)),
    }


def _resolve_backbone(ck: dict, backbone_key: Optional[str]) -> BackboneSpec:
    ck_key = ck["backbone"].lower()
    key = (backbone_key or ck_key).lower()
    if key not in BACKBONE_REGISTRY:
        raise ValueError(f"Unknown backbone {key!r}. Specify a supported backbone.")
    if ck_key and ck_key != key:
        raise ValueError(f"Checkpoint backbone {ck['backbone']} does not match {key}.")
    return BACKBONE_REGISTRY[key]


def infer_from_features(
    feats: np.ndarray,
    ckpt_path: Path,
    priors_path: Path,
    mode: Optional[str] = None,
    device: str = "auto",
    top_k_concepts: int = 3,
    backbone_key: Optional[str] = None,
    lexicon_baseline: Optional[Path] = None,
    *,
    feature_layers: Optional[Sequence[int]] = None,
) -> dict:
    """Run Single-Pass SP-FTAP + FP64 linear probe + Gated-LASP + optional Zero-Gen Logit-Lens."""
    ck = load_probe_checkpoint(ckpt_path)
    spec = _resolve_backbone(ck, backbone_key)
    return _score_features(feats, ck, spec, priors_path, mode, device, top_k_concepts, lexicon_baseline, feature_layers)


def _score_features(
    feats: np.ndarray, ck: dict, spec: BackboneSpec, priors_path: Path, mode: Optional[str],
    device: str, top_k_concepts: int, lexicon_baseline: Optional[Path],
    feature_layers: Optional[Sequence[int]],
) -> dict:
    if feats.ndim != 3 or len(feats) == 0:
        raise ValueError("Expected a nonempty [clip, layer, feature] array.")
    hp = UnifiedHyperParams()
    priors = torch.load(priors_path, map_location="cpu", weights_only=False)
    layers = cache_layer_numbers(spec, feats.shape[1], feature_layers)
    lidxs = layer_positions(layers, probe_visual_layers(ck, spec, layers))
    text_layer = (spec.peak_semantic_layer if ck.get("text_layer") is None else ck["text_layer"],)
    mode = ck["mode"] if mode is None else mode
    zs_li, = layer_positions(layers, text_layer)
    d_vec = text_prior_directions(priors, spec, text_layer)[0]

    zw = ck["whitener"].transform(feats, lidxs)
    xf_sp, nbr, w_sp = apply_sp_ftap(zw, sigma_t=ck["sigma_t"], sigma_f=ck["sigma_f"], device=device)
    vis_logits = xf_sp.astype(np.float64) @ ck["w_v4"] + ck["b_v4"]
    raw_cos = compute_text_cosine_1d(feats, d_vec, layer_idx=zs_li)

    scores = fuse_gated_lasp(
        vis_logits=vis_logits,
        raw_text_cos=raw_cos,
        nbr=nbr,
        weights=w_sp,
        calibrator=None if mode == "online_unsup" else ck["calibrator"],
        mode=mode,
        gamma=ck["gamma"],
        apply_denoise=True,
        denoise_kernel_size=hp.denoise_kernel_size,
        denoise_sigma=hp.denoise_sigma,
    )

    peak_seg = int(np.argmax(scores))
    result = {
        "backbone": ck["backbone"],
        "spec": ck["spec"],
        "mode": mode,
        "num_segments": int(len(scores)),
        "video_max_score": round(float(scores[peak_seg]), 6),
        "video_mean_score": round(float(scores.mean()), 6),
        "peak_segment": peak_seg,
        "segment_scores": [round(float(v), 6) for v in scores],
    }

    # Optional Stage IV Zero-Gen Logit-Lens attribution (when priors bundle contains U_concept & rms_weight)
    if lexicon_baseline is None and spec.name == "Qwen2.5-VL-7B" and top_k_concepts > 0 and spec.peak_semantic_layer in layers:
        if hashlib.sha256(priors_path.read_bytes()).hexdigest() == "7a2d2dadfd135b42894987d3c75c1abb1e8c51ff96bd7a7b6236aa2e07893263":
            baseline_path = priors_path.with_name("qwen_ucf_normal_lexicon.npy")
            if baseline_path.is_file():
                lexicon_baseline = baseline_path
    if top_k_concepts > 0 and lexicon_baseline is not None:
        baseline = np.load(lexicon_baseline, allow_pickle=False)
        if baseline.shape != (len(priors["U_concept"]),) or not np.isfinite(baseline).all():
            raise ValueError("The normal-training baseline must contain one finite mean per lexicon entry.")
        lens = ZeroGenLogitLens(
            rms_weight=priors["rms_weight"].numpy(),
            rms_eps=float(priors["rms_eps"]),
            u_concept=priors["U_concept"].numpy(),
            pos_words=list(priors["pos_words"]),
            neg_words=list(priors["neg_words"]),
            norm_baseline=baseline,
        )
        attribution_layer = spec.peak_semantic_layer if lexicon_baseline.name == "qwen_ucf_normal_lexicon.npy" else text_layer[0]
        lens_index, = layer_positions(layers, (attribution_layer,))
        delta = lens.delta_logits(feats[:, lens_index, :])
        top_concepts = lens.attribute_segment(delta[peak_seg], top_k=top_k_concepts, collapse_variants=False)
        result["lexicon_baseline"] = lexicon_baseline.name
        result["lexicon_ranking"] = "baseline-subtracted token entries, including case variants and yes/no"
        result["peak_logit_lens_top_concepts"] = [
            {"concept": c, "score": round(float(v), 4)} for c, v in top_concepts
        ]
    return result


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Single-video or cached-feature inference with GateProp-VAD probes.")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", type=Path, help="Input video file (.mp4/.avi) or frame directory.")
    src.add_argument("--feat-npy", type=Path, help="Pre-extracted [T, L, D] .npy feature file.")
    p.add_argument("--ckpt", required=True, type=Path, help="Released FP64 probe checkpoint (.pt).")
    p.add_argument("--priors", required=True, type=Path, help="Released frozen language prior bundle (.pt).")
    p.add_argument("--backbone", default=None, choices=sorted(BACKBONE_REGISTRY.keys()), help="Required when using --video.")
    p.add_argument("--model-path", default=None, help="Optional local MLLM directory or HF repo ID (when using --video).")
    p.add_argument("--mode", choices=("gate_only", "floor25", "centered", "online_unsup"),
                   help="Override the checkpoint's fusion rule. Historical checkpoints use gate_only.")
    p.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    p.add_argument("--top-k", type=int, default=3, help="Top-K Zero-Gen Logit-Lens concepts at predicted peak.")
    p.add_argument("--lexicon-baseline", type=Path, help="Normal-training mean for this lexicon and layer. The released Qwen prior defaults to the UCF L24 mean.")
    p.add_argument("--out-json", type=Path, default=None, help="Optional path to save JSON output.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    ck = load_probe_checkpoint(args.ckpt)
    spec = _resolve_backbone(ck, args.backbone)
    if args.feat_npy is not None:
        feats, layers = load_feature_cache(args.feat_npy, spec)
    else:
        if args.backbone is None:
            raise ValueError("--backbone is required when running directly from --video.")
        from gateprop_vad.backbones import FrozenMLLMExtractor, decode_video_segments

        ck["visual_layers"] = probe_visual_layers(ck, spec)
        text_layer = spec.peak_semantic_layer if ck["text_layer"] is None else ck["text_layer"]
        taps = {*ck["visual_layers"], text_layer}
        if args.top_k > 0 and spec.name == "Qwen2.5-VL-7B" and (
            args.lexicon_baseline is None or args.lexicon_baseline.name == "qwen_ucf_normal_lexicon.npy"
        ):
            taps.add(spec.peak_semantic_layer)
        layers = tuple(sorted(taps))
        _, _, _, clips = decode_video_segments(args.video)
        extractor = FrozenMLLMExtractor(
            backbone_key=args.backbone,
            model_path=args.model_path,
            layers=layers,
            early_stop=True,
            use_sdpa=True,
            device=("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device,
        )
        feats = extractor.extract_clips(clips)

    res = _score_features(
        feats, ck, spec, args.priors, args.mode, args.device, args.top_k, args.lexicon_baseline, layers,
    )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    summary = {k: v for k, v in res.items() if k != "segment_scores"}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
