"""Regression checks for padding before augmentation and loss across unequal groups."""

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from skp.configs import Config
from skp.datasets.rsna_ich_head_crop_rect import Dataset, collate_groups
from skp.losses.ich import WeightedBCEWithLogitsLoss
from skp.tasks.ich_rect_classification import Task


def dataset(mode):
    ds = Dataset.__new__(Dataset)
    ds.mode, ds.rectangular, ds.side = mode, True, 64
    ds.shapes = np.array([[64, 31], [64, 33], [32, 64], [64, 29]], dtype=np.int16)
    ds.df = pd.DataFrame({"row": range(4)})
    ds.cfg = Config(crop_microbatch_size=2)

    def planes(row):
        h, w = ds.shapes[row.row]
        top, left = (64 - h) // 2, (64 - w) // 2
        plane = np.zeros((3, 64, 64), np.float32)
        plane[:, top : top + h, left : left + w] = 1 + row.row
        return [plane] * 3

    ds._load_triplet = planes
    ds._make_sample = lambda idx, row, triplet: {
        "index": idx,
        "x": torch.from_numpy(np.concatenate(triplet)),
    }
    return ds


@pytest.mark.parametrize("policy", [0, 1, 2])
def test_canvas_preserves_content_and_random_batch(policy):
    ds = dataset("train")

    # First RNG draw selects policy. Subsequent draws select a valid size or offset.
    def draw(*args):
        return policy if args == (3,) else (args[0] if len(args) == 2 else 0)

    with patch("numpy.random.randint", side_effect=draw):
        rows = ds.__getitems__([0, 2, 3])
    assert [s["index"] for s in rows] == [0, 2, 3]
    for s in rows:
        h, w = ds.shapes[s["index"]]
        assert s["x"].count_nonzero() == 9 * h * int(w)
        if policy == 1:
            assert s["x"].shape[-2:] == (64, 64)
    batches = collate_groups(rows)
    assert sorted(len(b["x"]) for b in batches) == [1, 2]


def test_tight_validation_does_not_depend_on_peers():
    ds = dataset("val")
    for row in ds.__getitems__([2, 0, 1]):
        i = row["index"]
        assert torch.equal(row["x"], ds[i]["x"])
        assert tuple(row["x"].shape[-2:]) == tuple((ds.shapes[i] + 15) // 16 * 16)


@pytest.mark.parametrize("mode", ["train", "val"])
def test_discrete_canvas_preserves_content_and_uses_smallest_group_fit(mode):
    ds = dataset(mode)
    ds.cfg.crop_canvas_widths = (32, 64)
    rows = ds.__getitems__([0, 2, 3, 1])
    assert [s["index"] for s in rows] == [0, 2, 3, 1]
    for sample in rows:
        i = sample["index"]
        assert tuple(sample["x"].shape[-2:]) == (64, 32 if i in (0, 3) else 64)
        assert sample["x"].count_nonzero().item() == 9 * int(ds.shapes[i].prod())
    # Narrow and wide examples in the same training forward must share the wide canvas.
    mixed = ds.__getitems__([0, 1])
    assert mixed[0]["x"].shape[-1] == (64 if mode == "train" else 32)


def test_grouped_loss_and_gradient_weight_every_sample_equally():
    class Net(nn.Linear):
        def forward(self, group):
            return {"logits": super().forward(group["x"])}

    model = Net(3, 6)
    model.criterion = WeightedBCEWithLogitsLoss({})
    task = Task(Config())
    task.model = model
    task.log = lambda *args, **kwargs: None
    x = torch.randn(3, 3)
    y = torch.rand(3, 6)
    batches = [{"x": x[:2], "y": y[:2]}, {"x": x[2:], "y": y[2:]}]
    got = task.training_step(batches, 0)
    expected = model.criterion(model({"x": x}), {"y": y})["loss"]
    torch.testing.assert_close(got, expected)
    torch.testing.assert_close(
        torch.autograd.grad(got, model.weight)[0],
        torch.autograd.grad(expected, model.weight)[0],
    )
