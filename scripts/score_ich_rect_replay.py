"""Evaluate Crop576 on complete held-out series without historical prediction archives."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from score_ich_rect_ensemble import (
    CONFIGS,
    LABELS,
    digest,
    metrics,
    op,
    series_table,
    threshold95,
)


def evaluate(predictions, manifest, bhsd):
    donors = set(pd.read_csv(bhsd, usecols=["patient_id"]).patient_id)
    expected = pd.read_csv(
        manifest, usecols=["patient_id", "series_id", "slice_path", "split"]
    )
    if (
        not expected.slice_path.is_unique
        or expected.groupby("patient_id").split.nunique().max() != 1
    ):
        raise ValueError("Duplicate SOP or overlapping patient partitions")
    results = {}
    for split in ("val", "test"):
        folder = predictions / split
        info = json.loads((folder / "completion.json").read_text())
        frame = pd.read_parquet(folder / "slices.parquet")
        partition = expected.loc[
            expected.split.eq(split), ["slice_path", "series_id", "patient_id"]
        ]
        pd.testing.assert_frame_equal(
            frame[partition.columns].sort_values("slice_path").reset_index(drop=True),
            partition.sort_values("slice_path").reset_index(drop=True),
        )
        if (
            info["split"] != split
            or info["labels"] != LABELS
            or set(info["models"]) != set(CONFIGS)
            or info["split_sha256"] != digest(manifest)
            or info["manifest_sha256"] != digest(folder / "slices.parquet")
            or info["logits_sha256"] != digest(folder / "slice_logits.npz")
        ):
            raise ValueError(f"Invalid {split} prediction receipt")
        checkpoints = {k: m["checkpoint_sha256"] for k, m in info["models"].items()}
        if split == "val":
            val_checkpoints = checkpoints
        elif val_checkpoints != checkpoints:
            raise ValueError("Validation and test used different checkpoints")
        with np.load(folder / "slice_logits.npz") as archive:
            if set(archive.files) != set(CONFIGS) or any(
                archive[k].shape != (len(frame), len(LABELS)) for k in CONFIGS
            ):
                raise ValueError("Invalid ensemble member arrays")
            logits = np.mean([archive[k] for k in CONFIGS], axis=0, dtype=np.float64)
        use = ~frame.patient_id.isin(donors)
        frame, logits = frame[use], logits[use]
        table = series_table(frame, logits)
        if split == "val":
            threshold = threshold95(table)
        results[split] = metrics(frame, logits, table)
        results[split]["validation_threshold_operating_point"] = op(table, threshold)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--bhsd-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = evaluate(args.predictions, args.manifest, args.bhsd_manifest)
    with args.output.open("x") as f:
        json.dump(results, f, indent=2, allow_nan=False)
        f.write("\n")
