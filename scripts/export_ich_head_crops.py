"""Export a fixed full-series crop to every slice of the fixed-split ICH manifest."""

import argparse
import hashlib
import json
from pathlib import Path
import struct

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from skp.configs.rsna_ich_convnext_tiny_logitmax_s16_series_sampling import cfg
from skp.ich_head_crop import (
    BACKBONE,
    build_model,
    corners,
    predict_xywh,
    prepare_slice,
    select_planes,
)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def png_shape(path):
    with path.open("rb") as stream:
        header = stream.read(24)
    if header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR":
        raise ValueError(f"Invalid PNG header in {path}")
    return struct.unpack(">II", header[16:24])  # width, height


class Series(Dataset):
    def __init__(self, frame, root):
        self.root = root
        self.groups = list(frame.groupby("series_id", sort=False).indices.values())
        self.frame = frame.reset_index(drop=True)

    def __len__(self):
        return len(self.groups)

    def __getitem__(self, idx):
        group = self.frame.iloc[self.groups[idx]]
        selected = set(select_planes(len(group)))
        sizes, images = [], []
        for i, row in enumerate(group.itertuples()):
            path = self.root / row.slice_path
            if i in selected:
                image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
                if image is None or image.ndim != 2:
                    raise ValueError(f"Invalid native slice {path}")
                sizes.append(image.shape[::-1])
                images.append(
                    prepare_slice(image, row.rescale_slope, row.rescale_intercept)
                )
            else:
                sizes.append(png_shape(path))
        return (
            group.series_id.iat[0],
            group.index.to_numpy(),
            np.asarray(sizes),
            np.stack(images),
        )


def identity(batch):
    return batch


@torch.inference_mode()
def infer(frame, model, root, workers, *, pad_to_256=False):
    data = Series(frame, root)
    loader = DataLoader(data, batch_size=4, collate_fn=identity, num_workers=workers)
    result = []
    for batch in loader:
        inputs = torch.from_numpy(
            np.concatenate([item[3] for item in batch])[:, None]
        ).cuda()
        count = len(inputs)
        if pad_to_256 and count < 256:
            padded = inputs.new_zeros((256, *inputs.shape[1:]))
            padded[:count] = inputs
            inputs = padded
        with torch.autocast("cuda", dtype=torch.bfloat16):
            predictions = corners(predict_xywh(model, inputs))[:count].cpu().numpy()
        for (sid, indices, sizes, images), pred in zip(
            batch,
            np.split(predictions, np.cumsum([len(item[3]) for item in batch])[:-1]),
            strict=True,
        ):
            union = np.r_[pred[:, :2].min(0), pred[:, 2:].max(0)]
            fallback = not np.isfinite(union).all() or (union[2:] <= union[:2]).any()
            if fallback:
                union = np.array([0, 0, 1, 1])
            scaled = union * np.tile(sizes, (1, 2))
            boxes = np.c_[np.floor(scaled[:, :2]), np.ceil(scaled[:, 2:])].astype(int)
            coords = data.frame.iloc[indices][["series_id", "slice_path"]].copy()
            coords[["native_w", "native_h"]] = sizes
            coords[["x0", "y0", "x1", "y1"]] = boxes
            coords["fallback"] = fallback
            coords["sampled"] = len(images)
            result.append(coords)
    return pd.concat(result, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", type=Path, default=Path("experiments/ich_head_crop_v1")
    )
    parser.add_argument(
        "--out", type=Path, default=Path("data/folds/rsna_ich_head_crop_oof.parquet")
    )
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    frame = pd.read_csv(cfg.annotations_file)
    # Patient routing also covers BHSD-excluded studies sharing a training patient.
    patients = frame.loc[
        frame.split.eq("train"), ["patient_id", "fold"]
    ].drop_duplicates()
    if not patients.patient_id.is_unique or not set(patients.patient_id).isdisjoint(
        frame.loc[frame.split.isin(["val", "test"]), "patient_id"]
    ):
        raise ValueError(
            "Training and fixed validation/test partitions are inconsistent"
        )
    frame["cropper_fold"] = (
        frame.patient_id.map(patients.set_index("patient_id").fold)
        .fillna(0)
        .astype(int)
    )
    frame["ordinal"] = frame.slice_path.str.extract(r"/IM(\d+)_", expand=False).astype(
        int
    )
    frame = frame.sort_values(["series_id", "ordinal", "slice_path"])
    calibrations = pd.read_csv(cfg.rescale_file)
    frame = frame.merge(
        calibrations,
        on=["series_id", "patient_id", "study_id"],
        validate="many_to_one",
        how="left",
    )
    if frame[["rescale_slope", "rescale_intercept"]].isna().any().any():
        raise ValueError("Missing intensity calibration")
    oof_path = args.run / "oof_series.parquet"
    oof = pd.read_parquet(oof_path)
    fields = ["series_id", "native_w", "native_h", "x0", "y0", "x1", "y1", "sampled"]
    fitted = pd.read_parquet(
        "data/head_crop_v1/training_slices.parquet",
        columns=["series_id", "patient_id", "fold"],
    ).drop_duplicates()
    if set(oof.series_id) != set(fitted.series_id):
        raise ValueError("Incomplete original OOF set")
    hashes, outputs = {}, []
    for fold in range(5):
        partition = frame[frame.cropper_fold.eq(fold)]
        if set(partition.patient_id) & set(
            fitted.loc[fitted.fold.ne(fold), "patient_id"]
        ):
            raise ValueError("Cropper has seen a target patient")
        filename = args.run / f"fold{fold}/final.pt"
        state = torch.load(filename, map_location="cpu", weights_only=True)
        if (state["fold"], state["epoch"], state["backbone"]) != (fold, 6, BACKBONE):
            raise ValueError("Unexpected cropper checkpoint")
        hashes[fold] = digest(filename)
        known = oof[oof.fold.eq(fold)][fields]
        saved = pd.read_parquet(filename.with_name("final_series.parquet"))[fields]
        pd.testing.assert_frame_equal(
            known.reset_index(drop=True), saved.reset_index(drop=True)
        )
        existing = partition[partition.series_id.isin(known.series_id)][
            ["series_id", "slice_path"]
        ].merge(known, on="series_id", validate="many_to_one")
        existing["fallback"] = False
        outputs.append(existing)
        missing = partition[~partition.series_id.isin(known.series_id)]
        model = build_model(False)
        model.load_state_dict(state["state_dict"])
        print(
            f"Fold {fold}: reuse {len(known)} series, infer {missing.series_id.nunique()}",
            flush=True,
        )
        if len(missing):
            outputs.append(
                infer(missing, model.cuda().eval(), Path(cfg.data_dir), args.workers)
            )
    coords = pd.concat(outputs, ignore_index=True)
    result = frame[
        [
            "patient_id",
            "study_id",
            "series_id",
            "slice_path",
            "split",
            "fold",
            "cropper_fold",
        ]
    ].merge(coords, on=["series_id", "slice_path"], how="left", validate="one_to_one")
    result["checkpoint_sha256"] = result.cropper_fold.map(hashes)
    if (
        len(coords) != len(frame)
        or not result.slice_path.is_unique
        or result.x0.isna().any()
        or not (
            (result.x0 >= 0)
            & (result.x0 < result.x1)
            & (result.x1 <= result.native_w)
            & (result.y0 >= 0)
            & (result.y0 < result.y1)
            & (result.y1 <= result.native_h)
        ).all()
    ):
        raise ValueError("Incomplete or invalid coordinates")
    tmp = args.out.with_suffix(".tmp.parquet")
    result.to_parquet(tmp, index=False)
    tmp.replace(args.out)
    summary = dict(
        source_sha256=digest(Path(cfg.annotations_file)),
        oof_sha256=digest(oof_path),
        manifest_sha256=digest(args.out),
        checkpoints=hashes,
        reused_oof_series=len(oof),
        fallback_series=result.loc[result.fallback, "series_id"].nunique(),
        splits=result.groupby("split")
        .agg(slices=("slice_path", "size"), series=("series_id", "nunique"))
        .to_dict("index"),
    )
    args.out.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    print(summary, flush=True)


if __name__ == "__main__":
    main()
