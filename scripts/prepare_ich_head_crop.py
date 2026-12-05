"""Build train-only, patient-folded head crop supervision from native undilated body masks."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sqlite3

import cv2
import numpy as np
import pandas as pd

# The reviewed montage includes valid large and rotated heads. Only definite
# contamination or confirmed calibration failures are listed here.
REVIEWED = {
    **dict.fromkeys(
        "02da87fe38 120c44f442 21da834182 3366f06e93 b2d86072c3 e9f43a2c5d".split(),
        "reviewed_shoulders",
    ),
    **dict.fromkeys(
        "16ebba18f0 698ffd3ad8 b68a1e835f c6f53380ac fe74330f17".split(),
        "reviewed_extraneous_mask",
    ),
    **dict.fromkeys("c5d11aa17d 8bc70bfc00".split(), "reviewed_invalid_HU"),
}
DEFAULT_MASKS = Path("/mnt/champaca/datasets/rsna-ct-ssl/body-mask-rle-v1")
DEFAULT_IMAGES = Path("/mnt/champaca/rsna-intracranial-hemorrhage-detection-16bit-png")
DEFAULT_OUT = Path("data/head_crop_v1")


def review_geometry(box, spacing):
    valid = box[box[:, 2] > box[:, 0]]
    if len(valid) < 3 or len(valid) < 0.70 * len(box):
        return "insufficient_nonempty_masks"
    top, left = valid[:, :2].min(0)
    bottom, right = valid[:, 2:].max(0)
    h, w = (bottom - top) * spacing[0], (right - left) * spacing[1]
    mid_width = np.median(valid[:, 3] - valid[:, 1]) * spacing[1]
    if w > 225 or (w > 185 and w > 1.32 * mid_width):
        return "excessive_lateral_extent"
    if h > 275:
        return "excessive_AP_extent"
    ordered = np.sort(valid, axis=0)
    spike = np.r_[ordered[1, :2] - ordered[0, :2], ordered[-1, 2:] - ordered[-2, 2:]]
    if (spike * np.tile(spacing, 2)).max() > 22:
        return "isolated_mask_extension"
    return ""


def init(out, images, maskroot):
    global pixels, scratch, png, masks
    scratch, png, masks = out, images, maskroot
    pixels = np.load(out / "images.npy", mmap_mode="r+")
    cv2.setNumThreads(0)


def process(job):
    series, rawpath, paths, ix, box, slope, offset = job
    if reason := REVIEWED.get(series.removeprefix("ID_")):
        return series, reason
    key = hashlib.sha256(rawpath.encode()).hexdigest()
    folder = masks / "masks/ICH" / key[:2] / key
    result = json.loads((folder / "result.json").read_text())
    if result["status"] != "complete" or not result["masks"]:
        return series, "incomplete_mask"
    # Mask generation splits on z spacing. Keep those stacks together when they
    # share a usable in-plane grid and jointly account for every native frame.
    sop = [Path(path).stem.split("_", 1)[1] for path in paths]
    assert len(set(sop)) == len(sop)
    seen = []
    spans = None
    for entry in result["masks"]:
        with np.load(folder / entry["file"], allow_pickle=False) as archive:
            meta = json.loads(archive["metadata"].tobytes())
            assert meta["series_uid"] == series and meta["source_path"] == rawpath
            assert meta["pooling"] == 1 and meta["dilation_mm"] == 0
            shape = meta["shape_zyx"][1:]
            grid = np.array(
                [*meta["pixel_spacing_yx_mm"], *meta["image_orientation_patient"]]
            )
            if spans is None:
                h, w = shape
                ref = grid
                spans = np.zeros(h * w + 1, np.int32)
            elif shape != [h, w] or not np.allclose(grid, ref, atol=1e-4, rtol=0):
                return series, "incompatible_grids"
            col = meta["frame_columns"].index("sop_uid")
            seen.extend(f[col] for f in meta["frames"])
            runs = archive["runs"].astype(np.intp)
            np.add.at(spans, runs[:, 0], 1)
            np.add.at(spans, runs[:, 1], -1)
    if len(seen) != len(sop) or set(seen) != set(sop):
        return series, "incomplete_frames"
    if reason := review_geometry(box, ref[:2]):
        return series, reason
    union = np.cumsum(spans[:-1]).reshape(h, w) > 0
    yy, xx = np.where(union)
    valid = box[box[:, 2] > 0]
    assert np.array_equal(
        [yy.min(), xx.min(), yy.max() + 1, xx.max() + 1],
        np.r_[valid[:, :2].min(0), valid[:, 2:].max(0)],
    )
    # Gross calibration screen on central slices, using the center of each mask box.
    # Inspect soft-tissue medians at several levels; avoid relying on padded corners.
    samples = set(
        np.linspace(len(paths) * 0.3, len(paths) * 0.7, 5)
        .astype(int)
        .clip(0, len(paths) - 1)
    )
    center_hu = []
    for i, path in enumerate(paths):
        arr = cv2.imread(str(png / path), cv2.IMREAD_UNCHANGED)
        if arr is None or arr.shape != (h, w):
            raise ValueError(f"Missing or misaligned native PNG: {path}")
        if i in samples and box[i, 2] > 0:
            y, x, Y, X = box[i]
            dy, dx = Y - y, X - x
            patch = arr[y + dy // 3 : Y - dy // 3, x + dx // 3 : X - dx // 3]
            if patch.size:
                center_hu.append(float(np.median(patch)) * slope + offset)
        # Fixed broad soft-tissue/bone window in native HU. No mask at inference.
        small = cv2.resize(
            arr.astype(np.float32), (128, 128), interpolation=cv2.INTER_AREA
        )
        pixels[ix + i] = np.rint(
            np.clip((small * slope + offset + 1000.0) * (255.0 / 2000.0), 0, 255)
        ).astype(np.uint8)
    if not center_hu or not -180 <= np.median(center_hu) <= 220:
        return series, "implausible_central_HU"
    np.save(scratch / "unions" / (series + ".npy"), np.packbits(union.ravel()))
    return series, "eligible"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--images", type=Path, default=DEFAULT_IMAGES)
    p.add_argument("--masks", type=Path, default=DEFAULT_MASKS)
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "unions").mkdir()
    splits = pd.read_csv("data/folds/rsna_ich_fixed_val_splits.csv")
    m = splits.loc[splits.split.eq("train") & ~splits.excluded_bhsd].copy()
    assert not set(m.patient_id) & set(
        splits.loc[splits.split.isin(["val", "test"]), "patient_id"]
    )
    assert m.groupby("patient_id").fold.nunique().max() == 1 and set(m.fold) == set(
        range(5)
    )
    m["sop"] = m.slice_path.str.extract(r"/IM\d+_(ID_[^.]+)\.png$")
    m["ordinal"] = m.slice_path.str.extract(r"/IM(\d+)_").astype(int)
    boxes = pd.read_parquet("diagnostics/ich_body_crops/native_slice_boxes.parquet")
    m = m.merge(
        boxes[["sop", "series_id", "native_h", "native_w", "x0", "y0", "x1", "y1"]],
        on=["sop", "series_id"],
        how="left",
        validate="1:1",
    )
    m = m.merge(
        pd.read_csv(args.images / "rescale_values.csv")[
            ["series_id", "rescale_slope", "rescale_intercept"]
        ],
        on="series_id",
        how="left",
        validate="m:1",
    )
    assert not m[["native_h", "rescale_slope", "rescale_intercept"]].isna().any().any()
    m = m.sort_values(["series_id", "ordinal", "slice_path"]).reset_index(drop=True)
    m["image_index"] = m.index
    runs = {}
    with sqlite3.connect(f"file:{args.masks}/progress.sqlite?mode=ro", uri=True) as db:
        for path, status in db.execute(
            "select path,status from jobs where source='ICH'"
        ):
            runs[Path(path).name] = (path, status)
    mem = np.lib.format.open_memmap(
        out / "images.npy", mode="w+", shape=(len(m), 128, 128), dtype=np.uint8
    )
    del mem
    audit = {}
    jobs = []
    for series, g in m.groupby("series_id", sort=False):
        raw, status = runs[series]
        if status != "complete":
            audit[series] = "mask_" + status
            continue
        jobs.append(
            (
                series,
                raw,
                g.slice_path.tolist(),
                int(g.index[0]),
                g[["y0", "x0", "y1", "x1"]].to_numpy(),
                g.rescale_slope.iat[0],
                g.rescale_intercept.iat[0],
            )
        )
    with ProcessPoolExecutor(
        args.workers, initializer=init, initargs=(out, args.images, args.masks)
    ) as pool:
        for i, (series, reason) in enumerate(pool.map(process, jobs, chunksize=3)):
            audit[series] = reason
            if (i + 1) % 1000 == 0:
                print(i + 1, len(jobs), flush=True)
    a = m[["patient_id", "series_id", "fold"]].drop_duplicates().copy()
    a["decision"] = a.series_id.map(audit)
    assert a.decision.notna().all()
    a.to_csv(out / "qc.csv", index=False)
    m = m[m.series_id.isin(a.loc[a.decision.eq("eligible"), "series_id"])].copy()
    m.fold = m.fold.astype(int)
    m.to_parquet(out / "slices.parquet", index=False)
    summary = dict(
        eligible=m.series_id.nunique(),
        slices=len(m),
        positive_area_slices=int((m.y1 > m.y0).sum()),
        folds=m.groupby("fold").series_id.nunique().to_dict(),
        decisions=dict(Counter(a.decision)),
        window_hu=[-1000, 1000],
        input_size=128,
    )
    tmp = out / "ready.tmp"
    tmp.write_text(json.dumps(summary, indent=2))
    os.replace(tmp, out / "ready.json")
    print(summary, flush=True)


if __name__ == "__main__":
    main()
