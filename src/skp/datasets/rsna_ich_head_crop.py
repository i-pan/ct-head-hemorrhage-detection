"""Apply one fixed, patient-held-out head crop to each native ICH triplet."""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from skp.datasets.rsna_ich_2p5d import Dataset as NativeDataset


class Dataset(NativeDataset):
    def __init__(self, cfg, mode):
        super().__init__(cfg, mode)
        if self.image_size[0] != self.image_size[1]:
            raise ValueError("Head crops require a square output canvas")
        coord = pd.read_parquet(
            cfg.head_crop_manifest,
            columns=[
                "slice_path",
                "series_id",
                "native_h",
                "native_w",
                "x0",
                "y0",
                "x1",
                "y1",
            ],
        )
        rows = self.df[["slice_path", "series_id"]].merge(
            coord, how="left", on=["slice_path", "series_id"], validate="one_to_one"
        )
        if rows.x0.isna().any():
            raise ValueError(f"Incomplete head crops in {mode} partition")
        boxes = rows.drop(columns="slice_path").drop_duplicates()
        if boxes.duplicated(["series_id", "native_h", "native_w"]).any():
            raise ValueError("Expected one fixed box per series and grid")
        self.boxes = {
            (sid, h, w): (x, y, X, Y)
            for sid, h, w, x, y, X, Y in boxes.itertuples(index=False, name=None)
        }

    def _load_windowed_slice(self, relative_path, *, slope, intercept):
        size = self.image_size[0]
        if not isinstance(relative_path, str) or not relative_path:
            return np.zeros((len(self.windows), size, size), dtype=np.float32)
        path = Path(self.cfg.data_dir) / relative_path
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None or image.ndim != 2:
            raise ValueError(f"Missing or invalid native slice: {path}")
        h, w = image.shape
        x, y, X, Y = self.boxes[(path.parent.name, h, w)]
        if not (0 <= x < X <= w and 0 <= y < Y <= h):
            raise ValueError(f"Crop outside native grid: {path}")
        scale = size / max(X - x, Y - y)
        rw, rh = max(1, round((X - x) * scale)), max(1, round((Y - y) * scale))
        hu = cv2.resize(
            image[y:Y, x:X].astype(np.float32), (rw, rh), interpolation=cv2.INTER_LINEAR
        )
        hu *= slope
        hu += intercept
        top, left = (size - rh) // 2, (size - rw) // 2
        # Zero is black in all three windowed channels, including the bone window.
        out = np.zeros((len(self.windows), size, size), dtype=np.float32)
        out[:, top : top + rh, left : left + rw] = self._window_hu(hu)
        return out
