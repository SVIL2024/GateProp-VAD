import numpy as np
import pytest
import torch
from torch.nn import functional as F

from scripts.analysis.run_layer_scan import between_video_variance_pct


@pytest.mark.parametrize("use_ln0", [True, False])
def test_between_video_variance_decomposition(use_ln0):
    # Unequal clip counts, two layers, different per-clip means/scales and one constant clip.
    rng = np.random.default_rng(42)
    videos = [rng.normal(size=(length, 2, 4)) for length in (2, 3, 7)]
    videos[0][0, 1] = 5.0
    videos[1][:, 1] *= 1e-3
    videos[2][:, 1] += 20.0
    rows = [torch.as_tensor(video[:, 1]) for video in videos]
    if use_ln0:
        rows = [F.layer_norm(row, (4,), eps=1e-5) for row in rows]
    all_rows = torch.cat(rows)
    grand_mean = all_rows.mean(0)
    offsets = torch.cat([(row.mean(0) - grand_mean).expand_as(row) for row in rows])
    residuals = torch.cat([row - row.mean(0) for row in rows])

    between = offsets.square().sum().item()
    within = residuals.square().sum().item()
    total = (all_rows - grand_mean).square().sum().item()
    assert (offsets * residuals).sum().item() == pytest.approx(0.0, abs=1e-10)
    assert total == pytest.approx(between + within, rel=1e-12)
    assert between_video_variance_pct(videos, 1, use_ln0=use_ln0) == round(100 * between / total, 2)
