"""Write and hash source-only predictions without reading target annotations."""

import argparse
import hashlib
from pathlib import Path
import re

import numpy as np
from PIL import Image
from scipy.special import expit
import torch

from gateprop_vad.backbones import FrozenMLLMExtractor
from gateprop_vad.gated_lasp import PriorCalibrator, compute_text_cosine_1d, fuse_gated_lasp
from gateprop_vad.sp_ftap import light_denoise
from experiments.benchmark_controls.evaluate import EXPECTED, digest, load_locked, save, visual_features


def sample_frames(files):
    clips = []
    for start in range(0, len(files), 24):
        stop = min(start + 24, len(files))
        if stop - start < 8:
            indexes = list(range(start, stop)) + [stop - 1] * (8 - (stop - start))
        else:
            indexes = np.linspace(start, stop - 1, 8, dtype=int)
        frames = []
        for i in indexes:
            with Image.open(files[i]) as img:
                frames.append(np.asarray(img.convert("RGB")))
        clips.append(np.stack(frames))
    return clips


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True, help="Directory containing UCSDped1 and UCSDped2")
    p.add_argument("--model", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Prediction lock already exists: {args.output}")
    ck, priors = load_locked("ucf")
    cal = PriorCalibrator(float(ck["zmu"]), float(ck["zstd"]))
    direction = priors["d_text"][3].numpy()
    torch.backends.cuda.matmul.allow_tf32 = False
    extractor = FrozenMLLMExtractor("qwen2.5-vl-7b", args.model)
    videos = {}
    for scene, expected_n in (("UCSDped1", 36), ("UCSDped2", 12)):
        dirs = sorted(f for f in (args.data / scene / "Test").glob("Test*") if re.fullmatch(r"Test\d{3}", f.name))
        if len(dirs) != expected_n:
            raise ValueError(f"Incomplete {scene} split: {len(dirs)} test videos")
        for folder in dirs:
            files = sorted(f for f in folder.glob("*.tif") if f.stem.isdigit())
            if [int(f.stem) for f in files] != list(range(1, len(files) + 1)) or not files:
                raise ValueError(f"Invalid frame sequence in {folder}")
            raw = extractor.extract_clips(sample_frames(files))
            xf, nbr, w = visual_features(raw, ck, "cuda")
            raw_cos = compute_text_cosine_1d(raw, direction, 3)
            v4 = xf @ ck["w_v4"] + ck["b_v4"]
            v3 = xf @ ck["w_v3"] + ck["b_v3"]
            clip_scores = {
                "Visual": light_denoise(expit(v4)),
                "Full": fuse_gated_lasp(v4, raw_cos, nbr, w, cal, gamma=ck["gamma"]),
                "S2": fuse_gated_lasp(v3, raw_cos, nbr, w, cal, gamma=ck["gamma"]),
            }
            raw_hash = hashlib.sha256()
            for f in files:
                raw_hash.update(f.read_bytes())
            videos[f"{scene}/{folder.name}"] = {
                "frames": len(files), "frames_sha256": raw_hash.hexdigest(),
                "clips": {k: v.tolist() for k, v in clip_scores.items()},
            }
        print(scene, "predicted", expected_n, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save(args.output, {"protocol_sha256": digest(Path(__file__).with_name("protocol.md")),
                       "source_checkpoint": EXPECTED["ucf"], "prior": EXPECTED["prior"],
                       "torch": str(torch.__version__), "videos": videos})
    fingerprint = digest(args.output)
    args.output.with_suffix(".sha256").write_text(f"{fingerprint}  {args.output.name}\n", encoding="ascii")
    print("predictions sha256", fingerprint, flush=True)


if __name__ == "__main__":
    main()
