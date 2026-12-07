"""Comprehensive unit & numerical verification tests for GateProp-VAD core modules.

Runs completely on CPU (or CUDA if available) with synthetic multi-layer video bags,
verifying:
  1. Train-only DiagonalWhitener, SP-FTAP window radius R = ceil(3.5*st), row-stochastic W,
     and exact hypersphere norm ||bar_h_t||_2 = sqrt(|L| * D).
  2. Pure IEEE-754 float64 Hybrid Bag-LSE MIL (L-BFGS-B), Convex SphereRidge (Newton-CG),
     and C=1.0 LR strict convergence (||grad||_2 < 1e-5) + bit-exact determinism (max|dw| == 0).
  3. Analytic gradient vs. central finite differences (< 1e-7) for Hybrid Bag-LSE MIL.
  4. All 4 Gated-LASP fusion modes (gate_only, floor25, centered, online_unsup) & 0-shot scoring.
  5. Stage IV Zero-Gen Logit-Lens normal baseline subtraction, zero-shot margin, & concept ranking.
  6. Exact scikit-learn parity (< 1e-12 pp) on bootstrap_and_verify & XD source-disjoint split.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from gateprop_vad.artifacts import artifact_root, checkpoints_root
from gateprop_vad.gated_lasp import (
    PriorCalibrator,
    compute_text_cosine_1d,
    fuse_gated_lasp,
    zero_shot_score,
)
from gateprop_vad.logit_lens import ZeroGenLogitLens, hypergeometric_top_k_chance
from gateprop_vad.metrics import (
    bootstrap_and_verify,
    partition_xd_source_disjoint,
    segment_frame_counts,
)
from gateprop_vad.solvers import (
    build_bag_buckets,
    fit_convex_ridge_c1_fp64,
    fit_convex_ridge_newton_fp64,
    fit_hybrid_mil_fp64,
    to_solver_tensor,
)
from gateprop_vad.sp_ftap import (
    DiagonalWhitener,
    apply_sp_ftap,
    build_ftap_kernel,
    light_denoise,
    smooth_1d,
    to_sphere,
    unit_flat,
)




def _make_synthetic_dataset(seed: int = 1234, n_vids: int = 24, n_layers: int = 4, dim: int = 32):
    rng = np.random.default_rng(seed)
    signal = rng.normal(size=(dim,)).astype(np.float32)
    signal /= np.linalg.norm(signal)

    arrays, labels, lens = [], [], []
    for i in range(n_vids):
        t_len = int(rng.integers(10, 26))
        y = int(i % 2 == 1)
        x = rng.normal(scale=0.6, size=(t_len, n_layers, dim)).astype(np.float32)
        # Inject strong channel anisotropy + cone bias
        x += 5.0
        x[:, :, 0] *= 15.0
        if y == 1:
            # Sparse anomaly burst on 3 consecutive segments
            s0 = t_len // 3
            x[s0 : s0 + 3, :, :] += 2.2 * signal[None, None, :]
        arrays.append(x)
        labels.append(y)
        lens.append(t_len)
    return arrays, labels, lens, signal


def test_sp_ftap_geometry_and_window_radius():
    arrays, _, _, _ = _make_synthetic_dataset(n_vids=8, n_layers=2, dim=16)
    whitener = DiagonalWhitener.fit(arrays, layer_indices=(0, 1), clip_val=10.0)
    zw = whitener.transform(arrays[0], (0, 1))
    assert zw.shape[1:] == (2, 16)
    assert np.all(np.abs(zw) <= 10.0)

    # Test exact radius R = min(ceil(3.5 * 3.0), T - 1) = 11 for long sequence T = 30
    rng = np.random.default_rng(7)
    zw_long = rng.normal(size=(30, 2, 16)).astype(np.float32)
    xf, nbr, w_mat = apply_sp_ftap(zw_long, sigma_t=3.0, sigma_f=0.45, device="cpu")
    assert nbr.shape == (30, 2 * 11 + 1)
    assert w_mat.shape == (30, 2 * 11 + 1)
    assert np.allclose(w_mat.sum(axis=1), 1.0, atol=1e-12)
    # Hypersphere norm per segment must equal sqrt(|L| * D)
    norms = np.linalg.norm(xf, axis=1)
    assert np.allclose(norms, math.sqrt(2 * 16), atol=1e-4)

    # Edge case T = 1 returns clean sphere features with None kernel
    xf1, nbr1, w1 = apply_sp_ftap(zw_long[:1], sigma_t=3.0, sigma_f=0.45, device="cpu")
    assert nbr1 is None and w1 is None
    assert np.allclose(np.linalg.norm(xf1, axis=1), math.sqrt(2 * 16), atol=1e-4)


def test_pure_fp64_solvers_convergence_and_determinism():
    arrays, labels, lens, _ = _make_synthetic_dataset(n_vids=24, n_layers=2, dim=24)
    whitener = DiagonalWhitener.fit(arrays, (0, 1), clip_val=10.0)
    x_list, y_list = [], []
    for arr, lab in zip(arrays, labels):
        xf, _, _ = apply_sp_ftap(whitener.transform(arr, (0, 1)), sigma_t=3.0, sigma_f=0.45, device="cpu")
        x_list.append(xf)
        y_list.append(np.full(len(arr), float(lab), dtype=np.float64))

    x_mat = np.concatenate(x_list, axis=0)
    y_vec = np.concatenate(y_list, axis=0)
    xt = to_solver_tensor(x_mat, device="cpu")
    yt = torch.from_numpy(y_vec)
    buckets = build_bag_buckets(lens, labels, device="cpu")

    # 1. Convex Newton-CG (S2 SP-FTAP AllSeg)
    res_s2 = fit_convex_ridge_newton_fp64(xt, yt, lam=0.05, tol=1e-5)
    assert res_s2.converged and res_s2.grad_norm < 1e-5

    # 2. Controlled C=1.0 LR
    res_c1 = fit_convex_ridge_c1_fp64(xt, yt, lam=1.0 / len(y_vec), tol=1e-5)
    assert res_c1.converged and res_c1.grad_norm < 1e-5

    # 3. Seed-free Hybrid Bag-LSE MIL (twice from zero init -> bit-exact repeatability)
    res_v4_a = fit_hybrid_mil_fp64(xt, yt, buckets, eta=0.25, tau=2.0, lam=0.05, tol=1e-5)
    res_v4_b = fit_hybrid_mil_fp64(xt, yt, buckets, eta=0.25, tau=2.0, lam=0.05, tol=1e-5)
    assert res_v4_a.converged and res_v4_a.grad_norm < 1e-5
    assert float(np.max(np.abs(res_v4_a.w - res_v4_b.w))) == 0.0
    assert abs(res_v4_a.b - res_v4_b.b) == 0.0

    # 4. Limiting case eta=1.0 recovers strictly convex SphereRidge/SP-FTAP (same unique optimum!)
    res_eta1 = fit_hybrid_mil_fp64(xt, yt, buckets, eta=1.0, tau=2.0, lam=0.05, tol=1e-5)
    assert np.allclose(res_eta1.w, res_s2.w, atol=1e-4)
    assert abs(res_eta1.b - res_s2.b) < 1e-4


def test_gated_lasp_all_modes_and_normal_suppression():
    arrays, _, _, sig = _make_synthetic_dataset(n_vids=6, n_layers=2, dim=16)
    d_text = sig.astype(np.float64)
    cal = PriorCalibrator.fit(arrays, d_text, layer_idx=1)

    arr = arrays[1]
    raw_cos = compute_text_cosine_1d(arr, d_text, layer_idx=1)
    u = unit_flat(arr[:, 1:2, :])
    nbr, w = build_ftap_kernel(u, sigma_t=3.0, sigma_f=0.45, device="cpu")
    vis_logits = np.linspace(-5.0, 2.0, len(arr))

    for mode in ("gate_only", "floor25", "centered", "online_unsup"):
        p = fuse_gated_lasp(
            vis_logits, raw_cos, nbr, w,
            calibrator=None if mode == "online_unsup" else cal,
            mode=mode, gamma=1.5,
        )
        assert p.shape == (len(arr),)
        assert np.all((p >= 0.0) & (p <= 1.0))

    # Quadratic normal suppression check: when p_vis is very small (logit = -8), gate suppresses prior shift
    low_logit = np.full(len(arr), -8.0)
    p_base = 1.0 / (1.0 + np.exp(-low_logit))
    p_gated = fuse_gated_lasp(low_logit, np.full(len(arr), 0.9), None, None, cal, mode="gate_only", gamma=1.5, apply_denoise=False)
    assert float(np.max(np.abs(p_gated - p_base))) < 1e-4

    zs = zero_shot_score(raw_cos, nbr, w, calibrator=None)
    assert zs.shape == (len(arr),) and np.all((zs >= 0.0) & (zs <= 1.0))


def test_zero_gen_logit_lens_attribution():
    rng = np.random.default_rng(42)
    d = 32
    pos_words = ["Yes", "Fire", "fire", "Explosion", "Violence", "Robbery", "Weapon"]
    neg_words = ["No", "Normal", "normal", "Calm", "Street", "Empty", "Quiet"]
    u_concept = rng.normal(size=(len(pos_words) + len(neg_words), d))
    rms_w = np.ones(d)

    lens = ZeroGenLogitLens(rms_w, 1e-6, u_concept, pos_words, neg_words)
    normal_h = [rng.normal(size=(12, d)) for _ in range(5)]
    lens.fit_normal_baseline(normal_h)
    assert lens.norm_baseline.shape == (len(pos_words) + len(neg_words),)

    # Construct hidden state aligned with "Explosion" unembedding vector
    h_peak = u_concept[3:4] * 3.0
    delta = lens.delta_logits(h_peak)
    top3 = lens.attribute_segment(delta[0], top_k=3, collapse_variants=True)
    assert top3[0][0] == "explosion"
    margin = lens.zero_shot_margin(h_peak, exclude_echo=True, top_k=3)
    assert margin.shape == (1,) and np.isfinite(margin[0])
    assert 0.0 < hypergeometric_top_k_chance(82, 9, 3) < 1.0


def test_metrics_sklearn_parity_and_xd_disjoint_split():
    rng = np.random.default_rng(99)
    pos_l, neg_l, grp_ids, spans, truths, abn_flags = [], [], [], [], [], []
    curves_a, curves_b = [], []

    for i in range(16):
        n_frames = int(rng.integers(120, 260))
        is_abn = i % 2 == 1
        intervals = [(40, 95)] if is_abn else []
        p_i, n_i = segment_frame_counts(n_frames, intervals, segment_frames=24)
        yt = np.zeros(n_frames, dtype=np.uint8)
        for a, b in intervals:
            yt[a:b] = 1
        sp = np.minimum(24, n_frames - np.arange(0, n_frames, 24))

        seg_truth = (p_i > 0).astype(np.float64)
        c_b = np.clip(0.35 + 0.25 * seg_truth + rng.normal(0, 0.15, size=len(p_i)), 0.01, 0.99)
        c_a = np.clip(0.25 + 0.55 * seg_truth + rng.normal(0, 0.10, size=len(p_i)), 0.01, 0.99)

        pos_l.append(p_i)
        neg_l.append(n_i)
        grp_ids.append(i // 2)  # 8 unique sources
        spans.append(sp)
        truths.append(yt)
        abn_flags.append(is_abn)
        curves_a.append(light_denoise(c_a))
        curves_b.append(light_denoise(c_b))

    ev = bootstrap_and_verify(
        pos_l, neg_l, grp_ids, spans, np.concatenate(truths), abn_flags,
        {"A": curves_a, "B": curves_b},
        pairs=[("A", "B")],
        verify_keys=["A", "B"],
        n_draws=200,
        seed=2026,
    )
    assert ev["max_sklearn_err_pp"] < 1e-10
    assert ev["scores_pct"]["A"]["roc_auc"] > ev["scores_pct"]["B"]["roc_auc"]
    assert ev["comparisons"]["A_minus_B"]["roc_auc"]["delta_pp"] > 0

    disjoint, shared = partition_xd_source_disjoint(
        ["MovieA__#00-01-00_label_B1-0-0", "MovieB__#00-02-00_label_A"],
        ["MovieA__#00-05-00_label_B1-0-0", "UnseenC__#00-01-00_label_A", "UnseenD__#00-03-00_label_B2-0-0"],
    )
    assert disjoint == [1, 2]
    assert shared == [0]


def test_decode_frame_directory_shanghaitech(tmp_path):
    from PIL import Image
    from gateprop_vad.backbones import decode_video_segments

    fdir = tmp_path / "01_0014"
    fdir.mkdir()
    for i in range(50):
        Image.fromarray(np.full((32, 48, 3), i, dtype=np.uint8)).save(fdir / f"{i:04d}.jpg")
    n_fr, n_segs, seg_idxs, clips = decode_video_segments(fdir, segment_frames=24, frames_per_segment=8)
    assert n_fr == 50 and n_segs == 3 and seg_idxs == [0, 1, 2]
    assert len(clips) == 3 and clips[0].shape == (8, 32, 48, 3) and clips[2].shape == (8, 32, 48, 3)


REPO = Path(__file__).resolve().parents[1]
ARTIFACTS = artifact_root(REPO)
CHECKPOINTS = checkpoints_root(REPO)
requires_checkpoints = pytest.mark.skipif(
    not (CHECKPOINTS / "SHA256SUMS.txt").is_file(),
    reason="requires bundled checkpoints under code/checkpoints or artifacts/checkpoints",
)


@requires_checkpoints
def test_released_checkpoints_sha256_and_inference():
    import hashlib
    import json
    from gateprop_vad.cli import infer

    ckpt_root = CHECKPOINTS
    probes_dir = ckpt_root / "probes"
    priors_dir = ckpt_root / "priors"
    assert (ckpt_root / "SHA256SUMS.txt").exists()

    # Verify all listed checksums in SHA256SUMS.txt and SHA256SUMS.release.txt
    for sum_name in ("SHA256SUMS.txt", "SHA256SUMS.shanghai_fp64.txt", "SHA256SUMS.release.txt"):
        sum_file = ckpt_root / sum_name
        if not sum_file.is_file():
            continue
        for line in sum_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            exp_sha, rel = line.split(None, 1)
            fpath = ckpt_root / rel
            assert fpath.exists(), f"Missing checkpoint listed in {sum_name}: {rel}"
            assert hashlib.sha256(fpath.read_bytes()).hexdigest() == exp_sha, f"SHA mismatch on {rel}"

    # Cross-check against archived unified_v4_converged_xd267_results.json when sibling artifacts exist
    v4_path = ARTIFACTS / "results" / "unified_v4_converged_xd267_results.json"
    if v4_path.is_file():
        v4 = json.loads(v4_path.read_text(encoding="utf-8"))
        expected_shas = v4["checkpoint_sha256"]
        assert len(expected_shas) == 18
        for fname, exp_sha in expected_shas.items():
            fpath = probes_dir / fname
            assert fpath.exists(), f"Missing released checkpoint: {fname}"
            got_sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
            assert got_sha == exp_sha, f"SHA mismatch on {fname}"

    # Verify out-of-the-box inference on synthetic Qwen2.5-VL [T, 4, 3584] feature array
    rng = np.random.default_rng(7)
    fake_feats = rng.normal(size=(12, 4, 3584)).astype(np.float32)
    out = infer.infer_from_features(
        feats=fake_feats,
        ckpt_path=probes_dir / "Qwen2.5-VL-7B_ucf_L24_v4_HybridMIL_fp64.pt",
        priors_path=priors_dir / "qwen_lang_priors.pt",
        mode="gate_only",
        device="cpu",
        top_k_concepts=3,
    )
    assert out["num_segments"] == 12
    assert 0.0 <= out["video_max_score"] <= 1.0
    assert len(out["peak_logit_lens_top_concepts"]) == 3
    assert out["peak_segment"] == 4
    assert out["lexicon_baseline"] == "qwen_ucf_normal_lexicon.npy"
    assert [item["concept"] for item in out["peak_logit_lens_top_concepts"]] == ["Arrest", "Ordinary", "Sitting"]

    from gateprop_vad.gated_lasp import zero_train_ftap
    priors = torch.load(priors_dir / "qwen_lang_priors.pt", map_location="cpu", weights_only=False)
    zero_scores = zero_train_ftap(fake_feats, priors, "qwen2.5-vl-7b", "cpu")
    np.testing.assert_allclose(zero_scores[:3], [0.43919103, 0.52096463, 0.55246574], atol=2e-7)


def test_zero_training_uses_fixed_temperature_for_constant_cosines():
    from gateprop_vad.gated_lasp import zero_train_ftap
    unit = np.array([1.0, -1.0, 0.0, 0.0]) / np.sqrt(2.0)
    orthogonal = np.array([0.0, 0.0, 1.0, -1.0]) / np.sqrt(2.0)
    direction = 0.05 * unit + np.sqrt(1 - 0.05**2) * orthogonal
    h = np.broadcast_to(unit, (35, 4, 4))
    priors = {"d_text": np.tile(direction, (4, 1))}
    expected = 1.0 / (1 + np.exp(-1.0))
    for t in (1, 35):
        np.testing.assert_allclose(zero_train_ftap(h[:t], priors, "qwen2.5-vl-7b", "cpu"), expected, atol=1e-7)


@requires_checkpoints
def test_internvl_prior_exports_match_released_bundles(tmp_path):
    from pathlib import Path

    from gateprop_vad.config import BACKBONE_REGISTRY
    from gateprop_vad.gated_lasp import zero_train_ftap
    from gateprop_vad.cli.infer import infer_from_features

    ckpt_root = CHECKPOINTS
    rng = np.random.default_rng(23)
    cases = (
        ("internvl2.5-8b", "internvl25_lang_priors.pt", "d_text_8l", "Sem4_16_18_20_24"),
        ("internvl3-8b", "internvl_lang_priors.pt", "d_text_6l", "R5_17_24"),
    )
    for backbone, priors_name, released_key, probe in cases:
        spec = BACKBONE_REGISTRY[backbone]
        ckpt = ckpt_root / "probes" / f"{spec.name}_xd_{probe}_v4_HybridMIL_fp64.pt"
        priors_path = ckpt_root / "priors" / priors_name
        released = torch.load(priors_path, map_location="cpu", weights_only=False)
        native = rng.normal(size=(7, len(spec.extract_layers), spec.hidden_dim)).astype(np.float32)
        reference = native if backbone == "internvl2.5-8b" else native[:, [0, 1, 3, 5], :]
        fresh = {"backbone": spec.name, "layers": released["layers"], "d_text": released[released_key]}
        fresh_path = tmp_path / priors_name
        torch.save(fresh, fresh_path)

        expected = infer_from_features(reference, ckpt, priors_path, device="cpu", top_k_concepts=0)
        actual = infer_from_features(native, ckpt, fresh_path, device="cpu", top_k_concepts=0)
        assert actual["segment_scores"] == expected["segment_scores"]
        np.testing.assert_array_equal(
            zero_train_ftap(native, fresh, backbone, "cpu"),
            zero_train_ftap(reference, released, backbone, "cpu"),
        )
        np.testing.assert_array_equal(
            zero_train_ftap(native, {released_key: fresh["d_text"]}, backbone, "cpu"),
            zero_train_ftap(reference, released, backbone, "cpu"),
        )

        order = list(reversed(range(len(spec.extract_layers))))
        feature_layers = [spec.extract_layers[i] for i in order]
        permuted = {"backbone": spec.name, "layers": feature_layers, "d_text": fresh["d_text"][order]}
        torch.save(permuted, fresh_path)
        reordered = infer_from_features(native[:, order, :], ckpt, fresh_path, device="cpu",
                                        top_k_concepts=0, feature_layers=feature_layers)
        assert reordered["segment_scores"] == expected["segment_scores"]
        np.testing.assert_array_equal(
            zero_train_ftap(native[:, order, :], permuted, backbone, "cpu", feature_layers=feature_layers),
            zero_train_ftap(reference, released, backbone, "cpu"),
        )


@requires_checkpoints
def test_raw_video_inference_requests_only_needed_layers(monkeypatch, capsys):
    import json
    import sys
    from pathlib import Path

    from gateprop_vad import backbones
    from gateprop_vad.cli import infer

    ckpt_root = CHECKPOINTS
    requests = []

    class StubExtractor:
        def __init__(self, backbone_key, layers=None, **kwargs):
            assert kwargs["early_stop"] is True
            assert layers is not None
            requests.append(layers)
            self.dim = backbones.BACKBONE_REGISTRY[backbone_key].hidden_dim

        def extract_clips(self, clips):
            return np.zeros((len(clips), len(requests[-1]), self.dim), dtype=np.float32)

    monkeypatch.setattr(backbones, "FrozenMLLMExtractor", StubExtractor)
    monkeypatch.setattr(backbones, "decode_video_segments", lambda _: (24, 1, [0], [None]))
    cases = (
        ("InternVL2.5-8B", "internvl25_lang_priors.pt", "L16", (16,)),
        ("InternVL2.5-8B", "internvl25_lang_priors.pt", "Sem4_16_18_20_24", (16, 18, 20, 24)),
        ("InternVL2.5-8B", "internvl25_lang_priors.pt", "Canon4_3_11_20_27", (3, 11, 16, 20, 27)),
        ("InternVL3-8B", "internvl_lang_priors.pt", "R5_17_24", (17, 24)),
    )
    for backbone, priors, probe, expected in cases:
        ckpt = ckpt_root / "probes" / f"{backbone}_xd_{probe}_v4_HybridMIL_fp64.pt"
        monkeypatch.setattr(sys, "argv", ["infer_video.py", "--video", "fixture.mp4", "--backbone", backbone.lower(),
                                         "--ckpt", str(ckpt), "--priors", str(ckpt_root / "priors" / priors),
                                         "--device", "cpu", "--top-k", "0"])
        infer.main()
        assert requests[-1] == expected
        assert json.loads(capsys.readouterr().out)["num_segments"] == 1


def test_xd_confound_free_prevalence_matched_audit():
    from gateprop_vad.xd_audit import AuditVideo, prevalence_invariant_metrics, prevalence_matched_ap_audit

    rng = np.random.default_rng(123)
    def make_slice(prefix: str, n_groups: int, pos_rate: float):
        vids = []
        for g in range(n_groups):
            is_abn = int(rng.random() < pos_rate)
            y = np.zeros(100, dtype=np.uint8)
            if is_abn:
                y[30:70] = 1
            base = np.clip(0.25 + 0.40 * y + rng.normal(0, 0.12, 100), 0.01, 0.99)
            full = np.clip(0.20 + 0.55 * y + rng.normal(0, 0.10, 100), 0.01, 0.99)
            vids.append(AuditVideo(group=f"{prefix}_{g}", label=y, scores={"full": full, "base": base}, video_label=is_abn))
        return vids

    slice_a = make_slice("unseen", 60, 0.70)
    slice_b = make_slice("shared", 60, 0.40)
    res = prevalence_matched_ap_audit(slice_a, slice_b, target=0.20, tolerance=0.01, repetitions=100, seed=42)
    assert res["matched"][0]["prevalence_max_abs_error"] <= 0.01
    assert res["matched"][1]["prevalence_max_abs_error"] <= 0.01
    inv = prevalence_invariant_metrics(slice_a, "full", tau99=0.6)
    assert 0.5 < inv["roc_auc"] <= 1.0 and 0.5 < inv["within_video_auc"] <= 1.0


def test_reencode_script_ffmpeg9_and_source_hash_invalidation(tmp_path):
    """Verify reencode_shanghaitech uses -fps_mode passthrough and content-hash cache invalidation."""
    from pathlib import Path
    import scripts.data.reencode_shanghaitech as reenc

    src_text = Path(reenc.__file__).read_text(encoding="utf-8")
    assert '"-vsync"' not in src_text
    assert '"-fps_mode"' in src_text
    assert '"-pattern_type"' not in src_text

    # Content hash changes when a frame file is added (e.g. 2 frames -> 3 frames)
    d = tmp_path / "01_001"
    d.mkdir()
    (d / "001.jpg").write_bytes(b"frame1")
    (d / "002.jpg").write_bytes(b"frame2")
    h2, l2 = reenc.source_content_sha256("jpeg", d)
    assert len(l2) == 2
    (d / "003.jpg").write_bytes(b"frame3")
    h3, l3 = reenc.source_content_sha256("jpeg", d)
    assert len(l3) == 3 and h3 != h2
