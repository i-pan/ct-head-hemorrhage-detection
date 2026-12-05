"""Rectangular head crops, with canvas selection inside an already sampled batch."""

import numpy as np
import pandas as pd
from torch.utils.data import default_collate

from skp.datasets.rsna_ich_head_crop import Dataset as SquareDataset


def collate_groups(samples):
    # Each group was rendered to a common shape before spatial augmentation.
    groups = {}
    for sample in samples:
        groups.setdefault(sample["canvas_group"], []).append(sample)
    batches = []
    for group in groups.values():
        batches.append(
            default_collate(
                [{k: v for k, v in s.items() if k != "canvas_group"} for s in group]
            )
        )
    return batches


class Dataset(SquareDataset):
    def __init__(self, cfg, mode):
        super().__init__(cfg, mode)
        self.rectangular = mode == "train" or cfg.get("tight_crop_eval", False)
        if not self.rectangular:
            return
        self.collate_fn = collate_groups
        self.side = self.image_size[0]
        if self.side % 16 or self.depth != 3:
            raise ValueError("Expected a stride-16 canvas and a native slice triplet")
        # Include both neighbors if a series contains multiple native grids.
        coord = pd.read_parquet(
            cfg.head_crop_manifest, columns=["slice_path", "x0", "x1", "y0", "y1"]
        ).set_index("slice_path", verify_integrity=True)
        wh = np.stack([coord.y1 - coord.y0, coord.x1 - coord.x0], axis=1)
        scaled = np.maximum(
            1, np.rint(wh * (self.side / wh.max(axis=1))[:, None])
        ).astype(np.int16)
        sizes = pd.DataFrame(scaled, index=coord.index)
        self.shapes = np.maximum.reduce(
            [
                sizes.reindex(self.df[col]).fillna(0).to_numpy(np.int16)
                for col in ("prev_slice_path", "slice_path", "next_slice_path")
            ]
        )
        if np.any(self.shapes.max(axis=1) != self.side):
            raise ValueError("Missing crop dimensions")

    def __getitem__(self, index):
        if self.rectangular:
            return self.__getitems__([index])[0]
        return super().__getitem__(index)

    def _canvas_sample(self, index, row, triplet, placement):
        return self._make_sample(index, row, triplet)

    def __getitems__(self, indices):
        if not self.rectangular:
            return [SquareDataset.__getitem__(self, i) for i in indices]
        indices = np.asarray(indices)
        shapes = self.shapes[indices]
        widths = self.cfg.get("crop_canvas_widths")
        if self.mode == "train":
            order = np.argsort(shapes[:, 1] / shapes[:, 0], kind="stable")
            size = self.cfg.crop_microbatch_size
            groups = [indices[order[i : i + size]] for i in range(0, len(order), size)]
        else:
            # Each example gets its own deterministic tight canvas regardless of peers.
            if widths:
                keys = np.searchsorted(widths, shapes[:, 1])[:, None]
            else:
                keys = (shapes + 15) // 16
            groups = [
                indices[(keys == key).all(axis=1)] for key in np.unique(keys, axis=0)
            ]
        samples = {}
        for group_id, group in enumerate(groups):
            tight = (self.shapes[group].max(axis=0).astype(int) + 15) // 16 * 16
            policy = np.random.randint(3) if self.mode == "train" and not widths else 0
            if widths:
                canvas = np.array([self.side, widths[np.searchsorted(widths, tight[1])]])
            elif policy == 1:
                canvas = np.full(2, self.side)
            elif policy == 2:
                # Strictly intermediate when one exists.
                canvas = np.array(
                    [
                        n + 16 * np.random.randint(1, (self.side - n) // 16)
                        if self.side - n >= 32
                        else n
                        for n in tight
                    ]
                )
            else:
                canvas = tight
            for i in group:
                row = self.df.iloc[i]
                h, w = self.shapes[i].astype(int)
                top, left = (self.side - h) // 2, (self.side - w) // 2
                slack = canvas - [h, w]
                offset = (
                    [np.random.randint(n + 1) for n in slack]
                    if policy == 2
                    else slack // 2
                )
                y, x = offset
                if policy == 1:
                    triplet = self._load_triplet(row)
                else:
                    triplet = []
                    for plane in self._load_triplet(row):
                        roi = plane[:, top : top + h, left : left + w]
                        image = np.zeros((plane.shape[0], *canvas), dtype=plane.dtype)
                        image[:, y : y + h, x : x + w] = roi
                        triplet.append(image)
                sample = self._canvas_sample(int(i), row, triplet, (top, left, h, w, y, x))
                sample["canvas_group"] = group_id
                samples[i] = sample
        return [samples[i] for i in indices]
