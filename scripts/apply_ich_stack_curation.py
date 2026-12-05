"""Apply the versioned stack inventory to an existing patient split without altering source data."""

import argparse
from pathlib import Path

import pandas as pd


def apply(splits, actions, keep_negative_stacks=False):
    if "context_stack" in splits or "stack_position" in splits:
        raise ValueError("Expected the original, uncurated split")
    splits = splits.copy()
    splits["sop"] = splits.slice_path.str.extract(r"_(ID_[^/]+)\.png$")
    if splits.sop.isna().any() or not splits.sop.is_unique or not actions.sop.is_unique:
        raise ValueError("SOP keys must be complete and unique")
    # Allow whole studies to be omitted by a different split protocol but
    # reject partial joins, which could silently bridge missing native planes.
    relevant = actions[actions.series_id.isin(splits.series_id)]
    observed = splits[splits.series_id.isin(relevant.series_id)]
    keys = ["series_id", "sop"]
    if set(observed.set_index(keys).index) != set(relevant.set_index(keys).index):
        raise ValueError("Affected series differ from the audited SOP inventory")
    joined = splits.merge(
        relevant[[*keys, "context_stack", "stack_position", "exclude"]],
        on=keys,
        how="left",
        validate="1:1",
        sort=False,
    )
    if not keep_negative_stacks:
        joined = joined.loc[~joined.exclude.eq(True)].copy()
    # Zero identifies series outside the inventory and preserves their historical order.
    joined["context_stack"] = joined.context_stack.fillna(0).astype(int)
    joined["stack_position"] = joined.stack_position.fillna(0).astype(int)
    return joined.drop(columns=["sop", "exclude"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument(
        "--actions",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "docs/dataset-curation/v2/stack_actions.csv",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--keep-negative-stacks",
        action="store_true",
        help="Geometry-only evaluation view. Keep all centers irrespective of label.",
    )
    args = parser.parse_args()
    result = apply(
        pd.read_csv(args.splits), pd.read_csv(args.actions), args.keep_negative_stacks
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, mode="x", index=False)
    print(f"{len(result):,} retained SOPs in {result.series_id.nunique():,} series")
