"""Registration between canvases and exact batch Dice across two forwards."""

import numpy as np
import torch
from skp.models.classification.ich_auxiliary import (
    auxiliary_losses,
    auxiliary_sums,
    reduce_auxiliary_sums,
)
from skp.toolbox.ich_rect_teachers import place_mask


def test_export_center_and_random_training_offset_agree_for_odd_crop():
    # Odd content width gives one extra column of padding on the right.
    w, h = 403, 576
    canonical = np.zeros((576, 576), np.float16)
    canonical[3, (576 - w) // 2 + 7] = 0.625
    for canvas_width, x in [(416, 6), (480, 38), (512, 91), (576, 86)]:
        moved = place_mask(
            canonical, (h, canvas_width), (0, (576 - w) // 2, h, w, 0, x)
        )
        assert moved[3, x + 7] == 0.625 and np.count_nonzero(moved) == 1


def test_auxiliary_group_reduction_preserves_full_batch_gradient():
    rng = torch.Generator().manual_seed(76)
    seg = torch.randn(4, 1, 32, 48, generator=rng, requires_grad=True)
    spatial = torch.randn(4, 1, 2, 3, generator=rng, requires_grad=True)
    y = torch.rand(seg.shape, generator=rng)
    roi = torch.rand(seg.shape, generator=rng) > 0.5
    pos = torch.tensor([True, False, True, True])
    expected = auxiliary_losses(
        seg, spatial, y, roi=roi, positive=pos, outside_weight=0.25
    )
    # Different group sizes and positive prevalence make per-group averaging incorrect.
    terms = [
        auxiliary_sums(seg[g], spatial[g], y[g], roi[g], pos[g], 0.25)
        for g in [slice(None, 1), slice(1, None)]
    ]
    got = reduce_auxiliary_sums(torch.stack(terms).sum(0))
    torch.testing.assert_close(got, expected)
    torch.testing.assert_close(
        torch.autograd.grad(sum(got), (seg, spatial)),
        torch.autograd.grad(sum(expected), (seg, spatial)),
    )
