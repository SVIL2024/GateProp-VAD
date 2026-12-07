"""Resolve decoder layer numbers for feature caches and frozen text directions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np

from gated_lasp_vad.config import BackboneSpec


def cache_layer_numbers(
    spec: BackboneSpec, count: int, declared: Sequence[int] | None = None,
) -> tuple[int, ...]:
    """Use exported layer metadata or the known layout of older, unlabelled caches."""
    if declared is None:
        for order in (spec.extract_layers, spec.legacy_extract_layers):
            if order and len(order) == count:
                return order
        raise ValueError(f"No unlabelled {spec.name} cache layout with {count} layers. Provide its layer order.")

    layers = tuple(int(layer) for layer in declared)
    if (
        not layers or len(layers) != count or len(set(layers)) != count
        or min(layers) < 0 or max(layers) >= spec.num_llm_layers
    ):
        raise ValueError(f"Invalid {spec.name} layer order {layers} for a tensor with {count} layer rows.")
    return layers


def layer_positions(layers: Sequence[int], required: Sequence[int]) -> tuple[int, ...]:
    """Return array positions in the order expected by the consumer."""
    missing = [layer for layer in required if layer not in layers]
    if missing:
        raise ValueError(f"Missing decoder layers {missing} in layer order {tuple(layers)}.")
    return tuple(layers.index(layer) for layer in required)


def read_feature_layers(feature_path: Path, spec: BackboneSpec) -> Sequence[int] | None:
    """Read the optional JSON sidecar emitted by extract_features.py."""
    sidecar = feature_path.with_suffix(".json")
    if not sidecar.is_file():
        return None
    metadata = json.loads(sidecar.read_text(encoding="utf-8"))
    if metadata.get("backbone", spec.name).lower() != spec.name.lower():
        raise ValueError(f"Feature metadata in {sidecar} does not match {spec.name}.")
    return metadata.get("layers")


def load_feature_cache(path: Path, spec: BackboneSpec) -> tuple[np.ndarray, tuple[int, ...]]:
    features = np.load(path, allow_pickle=False)
    if features.ndim != 3 or len(features) == 0:
        raise ValueError(f"Expected a nonempty [clip, layer, feature] array in {path}.")
    return features, cache_layer_numbers(spec, features.shape[1], read_feature_layers(path, spec))


def probe_visual_layers(
    ck: dict, spec: BackboneSpec, cached_layers: Sequence[int] | None = None,
) -> tuple[int, ...]:
    if ck.get("visual_layers") is not None and len(ck["visual_layers"]):
        return tuple(int(layer) for layer in ck["visual_layers"])

    indices = tuple(int(i) for i in ck["lidxs"])
    named_indices = spec.layer_specs.get(ck.get("spec", ""))
    if named_indices is not None:
        named_layers = tuple(spec.extract_layers[i] for i in named_indices)
        # Some released probes use positions in the four-layer cache instead of the six-layer cache.
        for order in (spec.extract_layers, spec.legacy_extract_layers):
            if all(-len(order) <= i < len(order) for i in indices):
                if tuple(order[i] for i in indices) == named_layers:
                    return named_layers

    order = cached_layers if cached_layers is not None else spec.extract_layers
    if not indices or any(not -len(order) <= i < len(order) for i in indices):
        raise ValueError(f"Legacy checkpoint layer indices {indices} do not match layer order {tuple(order)}.")
    return tuple(order[i] for i in indices)


def text_prior_layout(priors: dict, spec: BackboneSpec) -> tuple[tuple[int, ...], np.ndarray]:
    """Read the direction matrix and the decoder layer number for each row."""
    if priors.get("backbone", spec.name).lower() != spec.name.lower():
        raise ValueError(f"Text prior backbone {priors['backbone']} does not match {spec.name}.")

    declared = priors.get("layers")
    directions = np.asarray(priors["d_text"]) if "d_text" in priors else None
    if directions is None or declared is None or (directions.ndim == 2 and len(declared) != len(directions)):
        # Legacy InternVL bundles keep the full matrix under a separate key.
        full_order = max((spec.extract_layers, spec.legacy_extract_layers), key=len)
        full_key = f"d_text_{len(full_order)}l"
        if full_key in priors:
            directions = np.asarray(priors[full_key])
            if declared is None:
                declared = full_order

    if directions is None or directions.ndim != 2:
        raise ValueError("Expected a two-dimensional text direction matrix.")
    return cache_layer_numbers(spec, len(directions), declared), directions


def text_prior_directions(priors: dict, spec: BackboneSpec, required: Sequence[int]) -> np.ndarray:
    """Select text directions by the same decoder layer numbers as the video states."""
    layers, directions = text_prior_layout(priors, spec)
    return directions[list(layer_positions(layers, required))].astype(np.float64)
