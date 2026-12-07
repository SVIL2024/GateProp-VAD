"""Locked unified hyperparameters and frozen MLLM backbone specifications."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple


DEFAULT_NEUTRAL_PROMPT = "Describe the video and answer: is there any anomaly?"


@dataclass(frozen=True)
class UnifiedHyperParams:
    """Single locked hyperparameter set shared across all 3 backbones x 3 datasets x 6 transfers."""

    # Stage I: dense segment sampling
    segment_frames: int = 24
    frames_per_segment: int = 8
    max_train_windows: int = 16

    # Stage II: Single-Pass SP-FTAP + Whitening
    clip_val: float = 10.0
    sigma_t: float = 3.0
    sigma_t_post_ref: float = 4.0
    sigma_f: float = 0.45

    # Stage III-A: Normalized Hybrid Bag-LSE MIL (pure IEEE-754 float64)
    eta: float = 0.25
    tau: float = 2.0
    lam: float = 0.05
    grad_tol: float = 1e-5
    lbfgs_maxiter: int = 600
    newton_maxiter: int = 100

    # Stage III-B: Training-free Gated-LASP + light 9-tap denoising
    gamma: float = 1.5
    denoise_kernel_size: int = 9
    denoise_sigma: float = 0.4

    # Bootstrap auditing
    bootstrap_draws: int = 1000
    bootstrap_seed: int = 2026111934


@dataclass(frozen=True)
class BackboneSpec:
    """Architecture metadata, Early-Stop tap, and canonical probing layer sets."""

    name: str
    hf_repo: str
    llm_family: str
    num_llm_layers: int
    hidden_dim: int
    extract_layers: Tuple[int, ...]
    early_stop_layer: int
    peak_semantic_layer: int
    peak_semantic_index: int
    image_size: Tuple[int, int]
    layer_specs: Dict[str, Tuple[int, ...]] = field(default_factory=dict)
    legacy_extract_layers: Tuple[int, ...] = ()
    zero_train_layers: Tuple[int, ...] = ()


BACKBONE_REGISTRY: Dict[str, BackboneSpec] = {
    "qwen2.5-vl-7b": BackboneSpec(
        name="Qwen2.5-VL-7B",
        hf_repo="Qwen/Qwen2.5-VL-7B-Instruct",
        llm_family="Qwen2.5-7B",
        num_llm_layers=28,
        hidden_dim=3584,
        extract_layers=(3, 10, 17, 24),
        early_stop_layer=24,
        peak_semantic_layer=24,
        peak_semantic_index=3,
        image_size=(392, 224),
        layer_specs={
            "L24": (3,),
            "R5_17_24": (2, 3),
            "Canon4_3_10_17_24": (0, 1, 2, 3),
        },
        legacy_extract_layers=(3, 10, 14, 17, 21, 24),
        zero_train_layers=(17, 24),
    ),
    "internvl3-8b": BackboneSpec(
        name="InternVL3-8B",
        hf_repo="OpenGVLab/InternVL3-8B",
        llm_family="Qwen2.5-7B",
        num_llm_layers=28,
        hidden_dim=3584,
        extract_layers=(3, 10, 14, 17, 21, 24),
        early_stop_layer=24,
        peak_semantic_layer=24,
        peak_semantic_index=5,
        image_size=(448, 448),
        layer_specs={
            "L24": (5,),
            "R5_17_24": (3, 5),
            "Canon4_3_10_17_24": (0, 1, 3, 5),
        },
        legacy_extract_layers=(3, 10, 17, 24),
        zero_train_layers=(17, 24),
    ),
    "internvl2.5-8b": BackboneSpec(
        name="InternVL2.5-8B",
        hf_repo="OpenGVLab/InternVL2_5-8B",
        llm_family="InternLM2.5-7B",
        num_llm_layers=32,
        hidden_dim=4096,
        extract_layers=(3, 11, 16, 18, 20, 24, 27, 28),
        early_stop_layer=28,
        peak_semantic_layer=16,
        peak_semantic_index=2,
        image_size=(448, 448),
        layer_specs={
            "Sem4_16_18_20_24": (2, 3, 4, 5),
            "L16": (2,),
            "Canon4_3_11_20_27": (0, 1, 4, 6),
        },
        zero_train_layers=(16,),
    ),
}
