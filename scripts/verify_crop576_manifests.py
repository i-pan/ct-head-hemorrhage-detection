"""Check a local Crop576 reconstruction against aggregate digests of the historical cohort."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KEY = "slice_path"
TARGETS = [
    "epidural",
    "intraparenchymal",
    "intraventricular",
    "subarachnoid",
    "subdural",
    "any",
]
BASE = [
    KEY,
    "patient_id",
    "study_id",
    "series_id",
    "split",
    "fold",
    "excluded_bhsd",
    "context_stack",
    "stack_position",
]
SPECS = {
    "training": (
        "rsna_ich_fixed_val_v7.csv",
        BASE + ["train_target_" + k for k in TARGETS],
    ),
    "heldout": ("rsna_ich_v7_all_centers.csv", BASE),
    "donors": (
        "bhsd_planes.parquet",
        [KEY, "uid", "study_id", "bhsd_index", "flip_x", "mask_pixels"],
    ),
    "crops": (
        "rsna_ich_head_crop_oof.parquet",
        [KEY, "cropper_fold", "native_h", "native_w", "x0", "y0", "x1", "y1"],
    ),
}


def signature(frame, cols):
    frame = frame[cols].sort_values(KEY).copy()
    if frame[KEY].isna().any() or not frame[KEY].is_unique:
        raise ValueError("Missing or repeated native plane key")
    for col in [
        "fold",
        "cropper_fold",
        "context_stack",
        "stack_position",
        "bhsd_index",
        "mask_pixels",
    ]:
        if col in frame:
            frame[col] = frame[col].astype("Int64")
    payload = frame.to_csv(
        index=False, na_rep="", float_format="%.8g", lineterminator="\n"
    )
    return {"rows": len(frame), "sha256": hashlib.sha256(payload.encode()).hexdigest()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    reference = json.loads(
        (ROOT / "release/ich_crop576/manifest_checks.json").read_text()
    )
    mismatch = []
    for key, (name, cols) in SPECS.items():
        path = args.directory / name
        table = (
            pd.read_csv(path, usecols=cols)
            if path.suffix == ".csv"
            else pd.read_parquet(path, columns=cols)
        )
        observed = signature(table, cols)
        match = reference[key] == observed
        print(
            f"{key}: {observed['rows']:,} rows, {observed['sha256']}, historical match={match}"
        )
        if not match:
            mismatch.append(key)
    if mismatch:
        raise SystemExit("Historical differences in " + ", ".join(mismatch))
