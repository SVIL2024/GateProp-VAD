"""GateProp-VAD for weakly supervised video anomaly detection with frozen MLLMs."""

from gateprop_vad.config import (
    BACKBONE_REGISTRY,
    BackboneSpec,
    UnifiedHyperParams,
)
from gateprop_vad.gated_lasp import (
    PriorCalibrator,
    compute_text_cosine_1d,
    fuse_gated_lasp,
    zero_shot_score,
)
from gateprop_vad.logit_lens import (
    ZeroGenLogitLens,
    project_lexicon,
)
from gateprop_vad.metrics import (
    METRICS,
    bootstrap_and_verify,
    error_decomposition,
    metric_values,
    partition_xd_source_disjoint,
    ranked_counts,
    segment_frame_counts,
)
from gateprop_vad.solvers import (
    ProbeFitResult,
    build_bag_buckets,
    fit_convex_ridge_c1_fp64,
    fit_convex_ridge_newton_fp64,
    fit_hybrid_mil_fp64,
)
from gateprop_vad.sp_ftap import (
    DiagonalWhitener,
    apply_sp_ftap,
    build_ftap_kernel,
    gaussian_kernel,
    light_denoise,
    smooth_1d,
    to_sphere,
    unit_flat,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "BACKBONE_REGISTRY",
    "BackboneSpec",
    "UnifiedHyperParams",
    "DiagonalWhitener",
    "to_sphere",
    "unit_flat",
    "build_ftap_kernel",
    "apply_sp_ftap",
    "smooth_1d",
    "gaussian_kernel",
    "light_denoise",
    "ProbeFitResult",
    "build_bag_buckets",
    "fit_hybrid_mil_fp64",
    "fit_convex_ridge_newton_fp64",
    "fit_convex_ridge_c1_fp64",
    "PriorCalibrator",
    "compute_text_cosine_1d",
    "fuse_gated_lasp",
    "zero_shot_score",
    "ZeroGenLogitLens",
    "project_lexicon",
    "METRICS",
    "segment_frame_counts",
    "ranked_counts",
    "metric_values",
    "error_decomposition",
    "bootstrap_and_verify",
    "partition_xd_source_disjoint",
]
