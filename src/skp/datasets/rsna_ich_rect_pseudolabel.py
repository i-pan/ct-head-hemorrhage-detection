"""V7 reconciled classification targets with cropped, aligned ensemble probabilities."""

from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from skp.datasets.rsna_ich_head_crop_rect import Dataset as RectDataset
from skp.datasets.rsna_ich_pseudolabel import hu_teacher_union
from skp.toolbox.ich_rect_teachers import digest, place_mask


class Dataset(RectDataset):
    def __init__(self, cfg, mode):
        super().__init__(cfg, mode)
        if mode != "train":
            return
        self.root = Path(cfg.pseudolabel_dir)
        completion = json.loads((self.root / "completion.json").read_text())
        assert completion["status"] == "complete" and completion["teachers"] == 15
        assert completion["provenance_sha256"] == digest(self.root / "provenance.json")
        provenance = json.loads((self.root / "provenance.json").read_text())
        assert provenance["manifest_sha256"] == digest(self.root / "manifest.parquet")
        assert provenance["split_sha256"] == digest(cfg.annotations_file)
        assert provenance["crop_sha256"] == digest(cfg.head_crop_manifest)
        self.shard_size = completion["shard_size"]
        rows = pd.read_parquet(self.root / "manifest.parquet").set_index(
            "slice_path", verify_integrity=True
        )
        self.indices = (
            self.df.slice_path.map(rows.target_index).fillna(-1).to_numpy(np.int64)
        )
        assert len(rows) == completion["slices"] == (self.indices >= 0).sum()
        assert np.array_equal(self.indices >= 0, self.df["any"].gt(0))

    @lru_cache(maxsize=6)
    def _shard(self, shard):
        return np.load(self.root / f"shard-{shard:04}.npy", mmap_mode="r")

    def _canvas_sample(self, index, row, triplet, placement):
        if self.mode != "train":
            return super()._canvas_sample(index, row, triplet, placement)
        x = np.concatenate(triplet).transpose(1, 2, 0)
        i = self.indices[index]
        if i >= 0:
            shard, offset = divmod(i, self.shard_size)
            mask = place_mask(self._shard(shard)[offset], x.shape[:2], placement)
        else:
            mask = np.zeros(x.shape[:2], np.float32)
        roi = hu_teacher_union(
            x[..., len(self.windows) + 1],
            mask,
            self.window_lowers[1],
            self.window_widths[1],
            self.cfg.auxiliary_roi_threshold,
            self.cfg.auxiliary_roi_radius,
        )
        masks = np.stack([mask, roi], axis=-1)
        transformed = self.transforms(image=x, mask=masks)
        x, masks = transformed["image"], transformed["mask"]
        x = x.reshape(*x.shape[:2], self.depth, len(self.windows))
        if np.random.random() < self.depth_flip_p:
            x = x[:, :, ::-1]
        if np.random.random() < self.horizontal_flip_p:
            x, masks = x[:, ::-1], masks[:, ::-1]
        if np.random.random() < self.vertical_flip_p:
            x, masks = x[::-1], masks[::-1]
        x = x.transpose(2, 3, 0, 1).reshape(9, *x.shape[:2])
        return dict(
            x=torch.from_numpy(np.ascontiguousarray(x)),
            y=torch.from_numpy(row[self.loss_columns].to_numpy(np.float32)),
            positive_slice=torch.tensor(bool(i >= 0)),
            segmentation_target=torch.from_numpy(
                np.ascontiguousarray(masks[..., 0][None])
            ),
            auxiliary_roi=torch.from_numpy((masks[..., 1][None] >= 0.5).copy()),
            index=torch.tensor(index),
            group_index=torch.tensor(self.series_index[row.series_uid]),
        )
