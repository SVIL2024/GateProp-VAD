#!/usr/bin/env python3
"""Offline extraction of frozen pure-text language priors d_text^(l) and optional
250-word Zero-Generation Logit-Lens projection bank W_C (~15 seconds on 1 GPU).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import torch

from gateprop_vad.backbones import FrozenMLLMExtractor
from gateprop_vad.config import BACKBONE_REGISTRY, DEFAULT_NEUTRAL_PROMPT
from gateprop_vad.prompts import PROMPT_BANKS


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Extract frozen MLLM language priors and Logit-Lens lexicon.")
    p.add_argument("--backbone", required=True, choices=sorted(BACKBONE_REGISTRY.keys()))
    p.add_argument("--model-path", default=None, help="Local model path or HuggingFace repo ID.")
    p.add_argument("--out", required=True, type=Path, help="Output .pt bundle path.")
    p.add_argument("--bank", default="BankA_Orig_16x16", choices=sorted(PROMPT_BANKS.keys()))
    p.add_argument("--include-logit-lens", action="store_true", help="Also extract RMSNorm & lm_head concept matrix W_C.")
    p.add_argument("--prompt", default=DEFAULT_NEUTRAL_PROMPT)
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.monotonic()
    anom_texts, norm_texts = PROMPT_BANKS[args.bank]

    extractor = FrozenMLLMExtractor(
        backbone_key=args.backbone,
        model_path=args.model_path,
        early_stop=not args.include_logit_lens,
        use_sdpa=True,
        device=args.device,
        prompt=args.prompt,
    )
    bundle = extractor.extract_text_priors(
        anomaly_texts=anom_texts,
        normal_texts=norm_texts,
        include_logit_lens=args.include_logit_lens,
    )
    bundle["bank_name"] = args.bank
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, args.out)
    print(
        f"Saved {args.backbone} language priors ({args.bank}, d_text={tuple(bundle['d_text'].shape)}) "
        f"to {args.out} in {time.monotonic() - t0:.1f}s.",
        flush=True,
    )


if __name__ == "__main__":
    main()
