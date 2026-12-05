"""Package the historical geometry and crosswalks for Crop576 training replay."""

import argparse
from pathlib import Path

import pandas as pd


def snapshot(root, destination):
    """Release maintainer: export portable coordinates and membership, without pixels."""

    crops = pd.read_parquet(root / "data/folds/rsna_ich_head_crop_oof.parquet")
    series = crops[
        [
            "patient_id",
            "study_id",
            "series_id",
            "split",
            "fold",
            "cropper_fold",
            "native_h",
            "native_w",
            "x0",
            "y0",
            "x1",
            "y1",
        ]
    ].drop_duplicates()
    if not series.series_id.is_unique:
        raise ValueError("A multi-grid series requires per-plane geometry")
    sizes = crops.groupby("series_id").size().rename("native_slices")
    series = series.join(sizes, on="series_id")
    matches = pd.read_parquet(
        root / "diagnostics/ich_label_audit/bhsd_pixel_matched.parquet",
        columns=[
            "study_id",
            "uid",
            "bhsd_index",
            "slice_path",
            "matches",
            "flip_x",
            "mask_pixels",
        ],
    )
    curated = pd.read_csv(
        root / "data/folds" / "rsna_ich_fixed_val_v7.csv", usecols=["slice_path"]
    )
    extra = []
    for split in ("val", "test"):
        full = pd.read_parquet(
            root
            / "diagnostics/rect576_v7_final_lse025"
            / f"all_centers_{split}/expected_all_centers.parquet"
        )
        extra.append(full.loc[~full.slice_path.isin(curated.slice_path)])
    destination.mkdir(parents=True, exist_ok=False)
    for name, frame in [
        ("series", series),
        ("bhsd_planes", matches),
        ("additional_heldout_centers", pd.concat(extra)),
    ]:
        frame.to_parquet(destination / f"{name}.parquet", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output", type=Path, help="Fresh reproduction metadata directory"
    )
    snapshot(Path(__file__).resolve().parents[1], parser.parse_args().output)
