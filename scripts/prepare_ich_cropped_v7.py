"""Apply the v7 anatomy interval and reconcile native RSNA training loss targets."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs/dataset-curation"
DIAG = ROOT / "diagnostics"
FOLDS = ROOT / "data/folds"
TARGETS = [
    "epidural",
    "intraparenchymal",
    "intraventricular",
    "subarachnoid",
    "subdural",
    "any",
]
EXTRA = ["epidural", "subarachnoid", "subdural"]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def boundaries(frame, skull_dir):
    series = frame.series_id
    index = frame.axial_index
    brain = frame.brain_probability.ge(0.22)
    lo = index.where(brain).groupby(series).transform("min")
    brain_hi = index.where(brain).groupby(series).transform("max")
    # The upper bound can change only above the last accepted brain plane.
    need = index.gt(brain_hi)
    skull_files = sorted(skull_dir.glob("rank*/*.parquet"))
    skull = pd.concat(
        (pd.read_parquet(f) for f in skull_files), ignore_index=True
    ).set_index("slice_path", verify_integrity=True)
    skull_score = frame.slice_path.map(skull.skull)
    if not skull_score[need].between(0, 1).all():
        raise ValueError("Missing skull probabilities above the brain interval")
    hi = (
        index.where(brain | (need & skull_score.ge(0.40)))
        .groupby(series)
        .transform("max")
    )
    keep = index.between(lo, hi) | lo.isna()
    return keep, lo, hi


def targets(frame, labels, decisions, matches, masks):
    """Combine all applicable binary votes once. A conflict always yields 0.5."""
    native = labels.set_index("sop", verify_integrity=True)
    base = native.loc[frame.sop, TARGETS].copy()
    low, high = base.copy(), base.copy()
    removed_to_kept = decisions.set_index("remove_series").keep_series
    a_removed = matches.series_a.map(removed_to_kept).eq(matches.series_b)
    b_removed = matches.series_b.map(removed_to_kept).eq(matches.series_a)
    pairs = matches.loc[matches.label_diff & (a_removed | b_removed)].copy()
    pairs["keep"] = pairs.sop_a.where(~a_removed, pairs.sop_b)
    pairs["alternate"] = pairs.sop_b.where(~a_removed, pairs.sop_a)
    alt = pairs.set_index("keep", verify_integrity=True).alternate
    keep = base.index.intersection(alt.index)
    alternate = native.loc[alt.loc[keep], TARGETS].to_numpy()
    low.loc[keep] = np.minimum(base.loc[keep], alternate)
    high.loc[keep] = np.maximum(base.loc[keep], alternate)
    any_extra = high[EXTRA].max(axis=1).astype(bool)
    good = masks.loc[masks.geom_pass & masks.split.eq("train")].set_index(
        "sop", verify_integrity=True
    )
    selected = base.index.intersection(good.index)
    for field, evidence in [
        ("intraparenchymal", "iph_pixels"),
        ("intraventricular", "ivh_pixels"),
        ("any", "blood"),
    ]:
        mask_vote = good.loc[selected, evidence].gt(0)
        # An empty IPH/IVH mask offers no negative evidence against labeled extra-axial blood.
        if field == "any":
            mask_vote = mask_vote[mask_vote | ~any_extra.loc[selected]]
        keys = mask_vote.index
        low.loc[keys, field] = np.minimum(low.loc[keys, field], mask_vote.astype(int))
        high.loc[keys, field] = np.maximum(high.loc[keys, field], mask_vote.astype(int))
    reconciled = (low + high) * 0.5
    if reconciled[TARGETS[:-1]].gt(reconciled["any"], axis=0).any().any():
        raise ValueError("Subtype target exceeds any hemorrhage target")
    changed = reconciled.loc[reconciled.ne(base).any(axis=1)]
    receipt = (
        base.loc[changed.index]
        .add_prefix("original_")
        .join(changed.add_prefix("train_target_"))
    )
    receipt["alternate_sop"] = receipt.index.map(alt)
    for col in TARGETS:
        receipt["alternate_" + col] = receipt.alternate_sop.map(native[col])
    receipt["mask_alignment"] = receipt.index.map(good.status)
    for field in [
        "iph_pixels",
        "ivh_pixels",
        "edema_pixels",
        "release_study",
        "source_sop",
    ]:
        receipt["mask_" + field] = receipt.index.map(good[field])
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split", type=Path, default=FOLDS / "rsna_ich_fixed_val_v6.csv"
    )
    parser.add_argument(
        "--output", type=Path, default=FOLDS / "rsna_ich_fixed_val_v7.csv"
    )
    parser.add_argument("--receipt", type=Path, default=DOC / "v7")
    parser.add_argument(
        "--rsna-root",
        type=Path,
        default=Path("/mnt/champaca/rsna-intracranial-hemorrhage-detection-16bit-png"),
    )
    args = parser.parse_args()
    paths = dict(
        split=args.split,
        scores=DIAG / "ich_totalclassifier_brain/slice_scores.parquet",
        native_labels=args.rsna_root / "slice_labels.csv",
        decisions=DOC / "v4/fixed_split_decisions.csv",
        matches=DOC / "v1/exact_hu_pairs.csv",
        masks=DIAG / "rsna2026_label_alignment/curated_planes.parquet",
    )
    original = pd.read_csv(args.split)
    scores = pd.read_parquet(
        paths["scores"],
        columns=["slice_path", "series_id", "sop", "axial_index", "brain_probability"],
    )
    frame = original.merge(
        scores, how="left", on=["series_id", "slice_path"], validate="1:1"
    )
    if frame.sop.isna().any() or not frame.brain_probability.between(0, 1).all():
        raise ValueError("Incomplete anatomy evidence")
    skull_dir = DIAG / "ich_totalclassifier_brain/v7_skull"
    keep, lo, hi = boundaries(frame, skull_dir)
    reasons = np.where(
        frame.loc[~keep, "axial_index"] < lo[~keep],
        "inferior_to_brain",
        "superior_to_brain_and_skull",
    )
    exclusions = frame.loc[
        ~keep, ["series_id", "split", "sop", "axial_index", "brain_probability"]
    ].copy()
    exclusions["reason"] = reasons
    labels = pd.read_csv(paths["native_labels"])
    labels["sop"] = labels.filename.str.extract(r"_(ID_[^/]+)\.png$")
    retained = frame[keep].copy()
    receipt = targets(
        retained.loc[retained.split.eq("train") & ~retained.excluded_bhsd],
        labels,
        pd.read_csv(paths["decisions"]),
        pd.read_csv(paths["matches"]),
        pd.read_parquet(paths["masks"]),
    )
    overlay = receipt.filter(like="train_target_")
    result = (
        retained[[*original.columns, "sop"]]
        .join(overlay, on="sop", validate="1:1")
        .drop(columns="sop")
    )
    if not result.loc[result.split.ne("train"), overlay.columns].isna().all().all():
        raise ValueError("Loss overrides leaked outside training")
    # Series labels must still agree with the original labels of the full v6 series.
    original_y = frame[["series_id", "sop"]].merge(
        labels[["sop", *TARGETS]], on="sop", validate="1:1"
    )
    if len(original_y) != len(frame):
        raise ValueError("Incomplete original targets")
    pd.testing.assert_frame_equal(
        original_y.groupby("series_id")[TARGETS].max(),
        original_y[original_y.sop.isin(retained.sop)]
        .groupby("series_id")[TARGETS]
        .max(),
    )
    if args.output.exists():
        raise FileExistsError(args.output)
    args.receipt.mkdir(exist_ok=True, parents=True)
    exclusions.to_csv(args.receipt / "excluded_slices.csv", index=False)
    receipt.to_csv(args.receipt / "reconciled_training_labels.csv")
    tmp = args.output.with_suffix(".tmp.csv")
    result.to_csv(tmp, index=False)
    stats = dict(
        input_sha256={k: digest(v) for k, v in paths.items()},
        skull_shards={
            str(f.relative_to(skull_dir)): digest(f)
            for f in sorted(skull_dir.glob("rank*/*.parquet"))
        },
        output_sha256=digest(tmp),
        rows=result.split.value_counts().to_dict(),
        series=result.groupby("split").series_id.nunique().to_dict(),
        excluded=exclusions.split.value_counts().to_dict(),
        fallback_series=frame.loc[lo.isna(), "series_id"].nunique(),
        changed_training_slices=len(receipt),
        soft_per_target=overlay.eq(0.5).sum().to_dict(),
    )
    (args.receipt / "inputs.json").write_text(json.dumps(stats, indent=2) + "\n")
    tmp.replace(args.output)
    print(
        {
            k: v
            for k, v in stats.items()
            if not k.endswith("sha256") and k != "skull_shards"
        },
        flush=True,
    )


if __name__ == "__main__":
    main()
