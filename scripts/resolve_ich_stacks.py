"""Discover overlapping native stacks from DICOM geometry, then apply RSNA stack labels."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from skp.ich_stack_geometry import (
    GEOMETRY,
    separated_parts,
    tracks_on_grid as tracks_on_grid,
)


def generate(geo, labels):
    data = geo.merge(labels, on=["series_id", "sop"], validate="1:1")
    if len(data) != len(labels) or len(data) != len(geo):
        raise ValueError("Missing geometry or labels")
    if not data["any"].isin([0, 1]).all():
        raise ValueError("Stack exclusion requires complete binary source labels")
    grouped = {}
    for part, kind, grid in separated_parts(data):
        grouped.setdefault(part.series_id.iloc[0], []).append((part, kind, grid))
    rows = []
    for parts in grouped.values():
        # Explicitly distinct grids can be separate reconstructions. Only drop
        # a negative track for overlapping coverage with an identified positive
        # track. Keep disjoint base/vertex slabs even when one is entirely negative.
        for stack, (part, kind, grid) in enumerate(parts, 1):
            peer = None
            if (
                kind in ("native", "resolved_grids")
                and len(part) >= 3
                and not part["any"].max()
            ):
                for j, (other, other_kind, other_grid) in enumerate(parts, 1):
                    if (
                        other_kind not in ("native", "resolved_grids")
                        or len(other) < 3
                        or not other["any"].max()
                    ):
                        continue
                    if grid != other_grid:
                        axes = [
                            p.iloc[0][GEOMETRY[:6]].to_numpy(dtype=float).reshape(2, 3)
                            for p in (part, other)
                        ]
                        if abs(np.dot(np.cross(*axes[0]), np.cross(*axes[1]))) < 0.95:
                            continue
                        shorter, longer = sorted((part, other), key=len)
                        common = shorter.reference_mm.between(
                            longer.reference_mm.min(), longer.reference_mm.max()
                        ).sum()
                        if common < max(3, 0.8 * len(shorter)):
                            continue
                    peer = j
                    break
            block = part[["series_id", "sop", "split", "any", "mm"]].copy()
            block["context_stack"] = stack
            block["stack_position"] = np.arange(1, len(block) + 1)
            block["resolution"] = kind
            block["exclude"] = peer is not None
            block["positive_peer"] = peer
            rows.append(block)
    if not rows:
        return pd.DataFrame(
            columns="series_id sop split any mm context_stack stack_position resolution exclude positive_peer".split()
        )
    return pd.concat(rows, ignore_index=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--geometry", type=Path, required=True)
    p.add_argument(
        "--labels", type=Path, required=True, help="Prepared slice_labels.csv"
    )
    p.add_argument("--splits", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    labs = pd.read_csv(args.labels, usecols=["series_ID", "filename", "any"]).rename(
        columns={"series_ID": "series_id"}
    )
    labs["sop"] = labs.filename.str.extract(r"_(ID_[^.]+)\.png$")
    splits = pd.read_csv(args.splits, usecols=["series_id", "slice_path", "split"])
    splits["sop"] = splits.slice_path.str.extract(r"_(ID_[^.]+)\.png$")
    labels = splits.merge(labs, on=["series_id", "sop"], validate="1:1")
    if len(labels) != len(splits):
        raise ValueError("Missing source annotations")
    result = generate(
        pd.read_parquet(args.geometry), labels[["series_id", "sop", "any", "split"]]
    )
    splits["ordinal"] = splits.slice_path.str.extract(r"/IM(\d+)_").astype(int)
    splits.sort_values(["series_id", "ordinal", "slice_path"], inplace=True)
    original = splits.groupby("series_id").sop
    splits["original_prev_sop"] = original.shift()
    splits["original_next_sop"] = original.shift(-1)
    result = result.merge(
        splits[["sop", "ordinal", "original_prev_sop", "original_next_sop"]],
        on="sop",
        validate="1:1",
    )
    context = result.groupby(["series_id", "context_stack"]).sop
    result["retained_prev_sop"] = context.shift().mask(result.exclude)
    result["retained_next_sop"] = context.shift(-1).mask(result.exclude)
    result.to_csv(args.output, index=False, float_format="%.6f")
