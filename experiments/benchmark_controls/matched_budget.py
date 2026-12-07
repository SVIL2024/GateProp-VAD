"""Qwen UCF budget audit with matched L24 clips and fixed sources at each budget.

The 13-video draws use six normal and seven anomalous recordings, sampled within
class without replacement from sorted training IDs at seeds 29, 30, and 31.
The full-budget comparison uses all 1,316 retained training videos. Score all
290 UCF test videos by pooled frame ROC-AUC, without layer or threshold search.
The raw LR uses the published HiProbe scorer defaults (no feature scaling).
"""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
import torch

from gateprop_vad.config import UnifiedHyperParams
from gateprop_vad.gated_lasp import PriorCalibrator, compute_text_cosine_1d, fuse_gated_lasp
from gateprop_vad.solvers import build_bag_buckets, fit_hybrid_mil_fp64, to_solver_tensor
from gateprop_vad.sp_ftap import DiagonalWhitener, apply_sp_ftap, light_denoise
from gateprop_vad.cli.train import _build_flat_features
from experiments.benchmark_controls.evaluate import load_locked, read, save


@threadpool_limits.wrap(limits=3, user_api="blas")
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    root = args.archive_root
    q = root / "qwen_bag_scale_20261121"
    bench = root / "rank2_paper_benchmark_20261119"
    rows = sorted(read(q / "full_pool_manifest.json")["rows"], key=lambda r: r["id"])
    test = read(bench / "ucf_test_axis.json")["rows"]
    assert len(rows) == 1316 and len(test) == 290
    ck, pr = load_locked("ucf")
    hp = UnifiedHyperParams()
    direction = pr["d_text"][3].numpy()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    settings = {}
    for seed in (29, 30, 31, None):
        subset = rows
        if seed is not None:
            rng = np.random.default_rng(seed)
            subset = []
            for label, n in ((0, 6), (1, 7)):
                pool = [row for row in rows if row["label"] == label]
                subset.extend(pool[i] for i in rng.choice(len(pool), n, replace=False))
        x = [np.load(q / "features" / (row["id"] + ".npy"), allow_pickle=False) for row in subset]
        labels = [int(row["label"]) for row in subset]
        lengths = [len(a) for a in x]
        raw = np.concatenate([a[:, 3, :] for a in x])
        clf = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, class_weight=None)
        clf.fit(raw, np.repeat(labels, lengths))
        extended = None
        if clf.n_iter_[0] == clf.max_iter:
            extended = deepcopy(clf).set_params(max_iter=5000, warm_start=True)
            extended.fit(raw, np.repeat(labels, lengths))
        del raw
        if seed is None:
            white = DiagonalWhitener(ck["mus"], ck["stds"], ck["clip"])
            cal = PriorCalibrator(ck["zmu"], ck["zstd"])
            w, b, gn = ck["w_v4"], ck["b_v4"], ck["gn_v4"]
        else:
            white = DiagonalWhitener.fit(x, [3], clip_val=hp.clip_val)
            cal = PriorCalibrator.fit(x, direction, 3)
            features, y, lengths = _build_flat_features(x, labels, [3], white, hp, "sp_ftap", "cuda")
            xt = to_solver_tensor(features, "cuda")
            bags = build_bag_buckets(lengths, labels, "cuda")
            fit = fit_hybrid_mil_fp64(xt, torch.from_numpy(y).to("cuda"), bags, eta=hp.eta, tau=hp.tau,
                                      lam=hp.lam, maxiter=hp.lbfgs_maxiter, tol=hp.grad_tol)
            w, b, gn = fit.w, fit.b, fit.grad_norm
        settings[str(seed) if seed is not None else "full"] = {
            "ids": [r["id"] for r in subset], "logistic_steps": int(clf.n_iter_[0]),
            "gradient_norm": float(gn), "model": (white, cal, w, b, clf, extended),
            "extra_logistic_steps": int(extended.n_iter_[0]) if extended is not None else 0,
            "scores": {"RawLR": [], "Visual": [], "Full": []},
        }
        if extended is not None:
            settings["full" if seed is None else str(seed)]["scores"]["RawLR_extended"] = []
    periods = read(bench / "ucf_label_lock.json")["intervals"]
    masks = []
    for row in test:
        x = np.load(root / "rank2_endpoint_coverage_20261120/official/features" / (row["id"] + ".npy"))
        raw_cos = compute_text_cosine_1d(x, direction, 3)
        y = np.zeros(row["frames"], dtype=np.uint8)
        for a, b in periods[row["id"]]:
            y[a:b] = 1
        masks.append(y)
        for setting in settings.values():
            white, cal, w, b, clf, extended = setting["model"]
            xf, nbr, aff = apply_sp_ftap(white.transform(x, [3]), hp.sigma_t, hp.sigma_f, "cuda")
            lv = xf.astype(np.float64) @ w + b
            scores = (light_denoise(clf.predict_proba(x[:, 3, :])[:, 1]), light_denoise(expit(lv)),
                      fuse_gated_lasp(lv, raw_cos, nbr, aff, cal, gamma=hp.gamma))
            if extended is not None:
                scores += (light_denoise(extended.predict_proba(x[:, 3, :])[:, 1]),)
            for name, s in zip(setting["scores"], scores):
                setting["scores"][name].append(np.repeat(s, 24)[:len(y)])
    for setting in settings.values():
        del setting["model"]
        setting["auc"] = {k: float(100 * roc_auc_score(np.concatenate(masks), np.concatenate(v)))
                          for k, v in setting.pop("scores").items()}
        print(len(setting["ids"]), setting["auc"], flush=True)
    save(args.output, settings)


if __name__ == "__main__":
    main()
