"""Reconstruct Crop576 training inputs from the HF release and original RSNA slice index."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import pandas as pd

from apply_ich_stack_curation import apply as apply_stacks

KEYS = ["patient_id", "study_id", "series_id"]
BOX = ["native_h", "native_w", "x0", "y0", "x1", "y1"]
V7 = "rsna_ich_fixed_val_v7.csv"


def prepare(labels, release, output):
    assets = release / "reproduction"
    qc = release / "dataset-curation"
    if output.exists():
        raise FileExistsError(output)
    receipt = json.loads((qc / "v7/inputs.json").read_text())
    with labels.open("rb") as stream:
        if (
            hashlib.file_digest(stream, "sha256").hexdigest()
            != receipt["input_sha256"]["native_labels"]
        ):
            raise ValueError(
                "RSNA slice_labels.csv differs from the released V7 source"
            )
    series = pd.read_parquet(assets / "series.parquet")
    cols = ["patient_ID", "study_ID", "series_ID", "filename"]
    native = pd.read_csv(labels, usecols=cols).rename(columns=dict(zip(cols[:3], KEYS)))
    native["slice_path"] = (
        "images/"
        + native.patient_id
        + "/"
        + native.study_id
        + "/"
        + native.series_id
        + "/"
        + native.pop("filename")
    )
    native = native.sort_values("slice_path").reset_index(drop=True)
    frame = native.merge(series, on=KEYS, validate="many_to_one", how="left")
    if (
        not frame.slice_path.is_unique
        or frame.isna().drop(columns="fold").any().any()
        or set(frame.series_id) != set(series.series_id)
        or not frame.groupby("series_id")
        .slice_path.transform("size")
        .eq(frame.native_slices)
        .all()
    ):
        raise ValueError("RSNA slice index differs from the release series inventory")
    coords = frame[["slice_path", "series_id", "cropper_fold", *BOX]]
    frame["excluded_bhsd"] = frame.split.eq("excluded_bhsd")
    frame = frame[[*KEYS, "slice_path", "split", "fold", "excluded_bhsd"]]
    frame = apply_stacks(frame, pd.read_csv(qc / "v2/stack_actions.csv"))
    removed = pd.read_csv(qc / "v4/fixed_split_decisions.csv").remove_series
    blanks = pd.read_csv(qc / "v5/blank_slices.csv").slice_path
    frame = frame.loc[
        ~frame.series_id.isin(removed) & ~frame.slice_path.isin(blanks)
    ].copy()
    for row in pd.read_csv(qc / "v6/repeated_planes.csv").itertuples():
        group = frame.loc[frame.series_id.eq(row.series_id)].sort_values("slice_path")
        names = group.slice_path.str.rsplit("/", n=1).str[-1]
        if len(group) != row.original_size or not {row.keep, row.drop} <= set(names):
            raise ValueError(f"Unexpected repeated planes in {row.series_id}")
        frame = frame.drop(group.index[names.eq(row.drop)])
        retained = group.index[names.ne(row.drop)]
        frame.loc[retained, "context_stack"] = 1
        frame.loc[retained, "stack_position"] = range(1, len(retained) + 1)
    frame["sop"] = frame.slice_path.str.extract(r"_(ID_[^/]+)\.png$")
    anatomy = pd.read_csv(qc / "v7/excluded_slices.csv")
    if not anatomy.sop.isin(frame.sop).all():
        raise ValueError("Anatomy exclusions differ from the retained cohort")
    frame = frame.loc[~frame.sop.isin(anatomy.sop)].copy()
    targets = pd.read_csv(qc / "v7/reconciled_training_labels.csv").set_index("sop")
    if not targets.index.isin(frame.loc[frame.split.eq("train"), "sop"]).all():
        raise ValueError("Target overrides must belong to retained training slices")
    frame = frame.join(
        targets.filter(like="train_target_"), on="sop", validate="1:1"
    ).drop(columns="sop")
    extra = pd.read_parquet(assets / "additional_heldout_centers.parquet")
    heldout = frame.loc[frame.split.isin(["val", "test"]), extra.columns]
    full = pd.concat([heldout, extra], ignore_index=True).sort_values("slice_path")
    if (
        not full.slice_path.is_unique
        or not full.slice_path.isin(coords.slice_path).all()
    ):
        raise ValueError("Invalid all-centers evaluation manifest")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        prepared = Path(tmp) / "manifests"
        prepared.mkdir()
        frame.to_csv(prepared / V7, index=False)
        full.to_csv(prepared / "rsna_ich_v7_all_centers.csv", index=False)
        coords.to_parquet(prepared / "rsna_ich_head_crop_oof.parquet", index=False)
        prepared.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--release", required=True, type=Path, help="Downloaded HF model directory"
    )
    parser.add_argument(
        "--labels", required=True, type=Path, help="Original RSNA slice_labels.csv"
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="New manifest directory"
    )
    args = parser.parse_args()
    prepare(args.labels, args.release, args.output)
