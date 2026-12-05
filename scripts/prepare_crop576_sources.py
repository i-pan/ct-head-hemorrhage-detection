"""Reconstruct Crop576 training and evaluation manifests from licensed local sources."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
from itertools import combinations
from pathlib import Path

import cv2
import nibabel as nib
import numpy as np
import pandas as pd
import torch

from apply_ich_stack_curation import apply
from create_rsna_ich_splits import assign_splits
from crop576_duplicates import RANK, deduplicate, whole_series
from export_ich_head_crops import infer
from prepare_bhsd_segmentation import reorient_nifti_data
from prepare_ich_cropped_v7 import TARGETS, targets
from resolve_ich_stacks import generate
from crop576_mask_alignment import run as match_2026
from scan_ich_stack_geometry import read_series
from skp.ich_crop576 import anatomy_scores
from skp.ich_head_crop import build_model

KEYS = ["patient_id", "study_id", "series_id"]
REV = "7c00963bf5d7a5d290f150862689e2e6c6b83e98"
GEO = "series_id sop rx ry rz cx cy cz x y z dy dx height width acquisition instance time frame".split()


def native_frame(args):
    frame = pd.read_csv(args.png / "slice_labels.csv").rename(
        columns=dict(zip(["patient_ID", "study_ID", "series_ID"], KEYS))
    )
    frame["slice_path"] = (
        "images/"
        + frame.patient_id
        + "/"
        + frame.study_id
        + "/"
        + frame.series_id
        + "/"
        + frame.filename
    )
    frame["sop"] = frame.filename.str.extract(r"_(ID_[^.]+)\.png$")
    if frame.sop.isna().any() or not frame.sop.is_unique:
        raise ValueError("Incomplete native SOP inventory")
    studies = pd.read_csv(args.bhsd_manifest, usecols=["study_id"]).study_id.unique()
    frame["excluded_bhsd"] = frame.study_id.isin(studies)
    frame = assign_splits(
        frame.sort_values("slice_path"),
        test_studies=1000,
        val_studies=1000,
        num_folds=5,
        seed=88,
    )
    return frame.merge(
        pd.read_csv(args.png / "rescale_values.csv")[
            KEYS + ["rescale_slope", "rescale_intercept"]
        ],
        on=KEYS,
        validate="m:1",
        how="left",
    )


def fingerprint(plane):
    h = hashlib.sha256(np.asarray(plane.shape, dtype="<i4").tobytes())
    h.update(np.ascontiguousarray(plane, dtype="<f4"))
    return h.hexdigest()


def hu(path, slope, intercept):
    a = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if a is None or a.ndim != 2:
        raise ValueError(f"Invalid source plane {path}")
    return a.astype(np.float32) * float(slope) + float(intercept)


def inspect_series(job, *, dicoms, png):
    sid, paths, slope, intercept = job
    rows = read_series((dicoms, sid, paths))
    for i, path in enumerate(paths):
        plane = hu(png / path, slope, intercept)
        rows[i] = (*rows[i], fingerprint(plane), bool(plane.min() == plane.max()))
    return rows


def geometry(args, frame):
    jobs = (
        (sid, g.slice_path.tolist(), g.rescale_slope.iat[0], g.rescale_intercept.iat[0])
        for sid, g in frame.groupby("series_id")
    )
    with ProcessPoolExecutor(args.workers) as pool:
        blocks = pool.map(
            partial(inspect_series, dicoms=args.dicoms, png=args.png), jobs, chunksize=4
        )
        return pd.DataFrame(
            (r for block in blocks for r in block), columns=GEO + ["hash", "uniform"]
        )


def duplicates(frame):
    pairs = []
    drops = set()
    rebuild = set()
    repeated = frame[frame["hash"].duplicated(keep=False)].sort_values(
        ["series_id", "slice_path"]
    )
    for key, group in repeated.groupby("hash"):
        for a, b in combinations(group.itertuples(index=False), 2):
            if a.series_id == b.series_id:
                if a.uniform and b.uniform:
                    drops.update([a.sop, b.sop])
                elif np.allclose([a.x, a.y, a.z], [b.x, b.y, b.z], atol=1e-4, rtol=0):
                    drops.add(b.sop)
                    rebuild.add(b.series_id)
                else:
                    raise ValueError(
                        "Unexpected repeated nonuniform plane at different positions"
                    )
            else:
                pairs.append(
                    (
                        a.series_id,
                        a.sop,
                        b.series_id,
                        b.sop,
                        key,
                        any(getattr(a, k) != getattr(b, k) for k in TARGETS),
                    )
                )
    pairs = pd.DataFrame(
        pairs, columns=["series_a", "sop_a", "series_b", "sop_b", "hash", "label_diff"]
    )
    groups = whole_series(frame[["series_id", "sop"]], pairs)
    groups["bhsd_anchor"] = groups.series_id.isin(
        frame.loc[frame.excluded_bhsd, "series_id"]
    )
    return pairs, groups, drops, rebuild


def curated(frame, pairs, groups, drops, rebuild, actions, all_centers):
    cols = KEYS + ["slice_path", "split", "fold", "excluded_bhsd"]
    split = apply(frame[cols], actions, keep_negative_stacks=all_centers)
    split, decisions = deduplicate(split, groups, pairs)
    sizes = split.groupby("series_id").size()
    parts = split.drop_duplicates("series_id").set_index("series_id").split
    # One verified cross-partition containment: all 31 planes match, with one extra on the other side.
    for (a, b), p in pairs.groupby(["series_a", "series_b"]):
        if a not in sizes or b not in sizes or parts[a] == parts[b]:
            continue
        if (
            sorted((sizes[a], sizes[b])) == [31, 32]
            and len(p) == p.sop_a.nunique() == p.sop_b.nunique() == 31
        ):
            keep, drop = sorted((a, b), key=lambda s: RANK[parts[s]])
            decisions = pd.concat(
                [decisions, pd.DataFrame([dict(keep_series=keep, remove_series=drop)])],
                ignore_index=True,
            )
            split = split[split.series_id.ne(drop)]
    split = split.join(frame.set_index("slice_path").sop, on="slice_path")
    split = split[~split.sop.isin(drops)].copy()
    repeated = split[split.series_id.isin(rebuild)].sort_values("slice_path")
    split.loc[repeated.index, "context_stack"] = 1
    split.loc[repeated.index, "stack_position"] = (
        repeated.groupby("series_id").cumcount() + 1
    )
    return split, decisions


def bhsd_crosswalk(frame, args):
    rows = []
    folders = args.bhsd / "images", args.bhsd / "labels"
    for study, group in frame[frame.excluded_bhsd].groupby("study_id"):
        uid = group.patient_id.iat[0] + "_" + study
        name = uid + ".nii.gz"
        image, mask = [
            reorient_nifti_data(nib.load(folder / name).get_fdata(dtype=np.float32))
            for folder in folders
        ]
        lookup = defaultdict(list)
        for r in group.itertuples():
            lookup[r.hash].append(r.slice_path)
        for z in range(image.shape[2]):
            plane = image[:, :, z]
            for candidate in [plane, np.where(plane >= 2048, plane - 4096, plane)]:
                normal = lookup[fingerprint(candidate)]
                mirror = lookup[fingerprint(candidate[:, ::-1])]
                paths = set(normal + mirror)
                if len(paths) == 1:
                    break
                if paths:
                    raise ValueError("Ambiguous BHSD plane")
            if len(paths) != 1:
                raise ValueError(f"Unmatched BHSD plane in {uid}")
            rows.append(
                (
                    study,
                    uid,
                    z,
                    paths.pop(),
                    1,
                    bool(mirror),
                    np.count_nonzero(mask[:, :, z]),
                )
            )
    result = pd.DataFrame(
        rows,
        columns="study_id uid bhsd_index slice_path matches flip_x mask_pixels".split(),
    )
    if not result.slice_path.is_unique:
        raise ValueError("Duplicate BHSD correspondence")
    return result


def mask_votes(frame, args, curated_split, decisions, pairs):
    mp = pd.read_csv(args.masks / "ID_mapping.csv")
    jobs = []
    for r in mp.itertuples(index=False):
        patient = frame[frame.patient_id.eq(r.patient_id)]
        g = patient[
            patient.series_id.eq(r.series_uid) & patient.study_id.eq(r.study_uid)
        ]
        # Resolve crosswalk exceptions from the release CT itself. Check all planes in the matcher.
        vol = nib.load(args.masks / "volumes" / f"{r.patient_id}_{r.study_uid}.nii.gz")
        middle = fingerprint(np.asarray(vol.dataobj[:, :, vol.shape[2] // 2]).T)
        ids = patient.loc[patient["hash"].eq(middle), "series_id"].unique()
        if len(ids) == 1 and (g.empty or ids[0] != r.series_uid):
            g = patient[patient.series_id.eq(ids[0])]
        if g.empty:
            raise ValueError(f"Cannot resolve native 2026 volume {r.study_uid}")
        jobs.append(
            (
                r.patient_id,
                r.study_uid,
                r.series_uid,
                g.study_id.iat[0],
                g.series_id.iat[0],
                g[GEO + ["slice_path"]],
                g.rescale_slope.iat[0],
                g.rescale_intercept.iat[0],
            )
        )
    with ProcessPoolExecutor(args.workers) as pool:
        blocks = pool.map(partial(match_2026, release=args.masks, png=args.png), jobs)
        raw = pd.DataFrame(r for block in blocks for r in block)
    removed = decisions.set_index("remove_series").keep_series
    transfer = {}
    for r in pairs.itertuples():
        if removed.get(r.series_a) == r.series_b:
            transfer[r.sop_a] = r.sop_b
        if removed.get(r.series_b) == r.series_a:
            transfer[r.sop_b] = r.sop_a
    raw["sop"] = raw.source_sop.map(transfer).fillna(raw.source_sop)
    alternate = raw.source_series.map(removed).isin(
        raw.loc[~raw.source_series.isin(removed.index), "source_series"]
    )
    raw = raw[~alternate].merge(
        curated_split[["sop", "split"]], on="sop", validate="1:1"
    )
    raw["blood"] = raw.iph_pixels.gt(0) | raw.ivh_pixels.gt(0)
    raw["geom_pass"] = raw.status.eq("exact") | (
        raw.status.eq("geometry")
        & raw.center_k.between(0, raw.depth - 1)
        & raw.coverage.ge(0.75)
        & raw["corr"].ge(0.5)
        & raw.margin.gt(0)
    )
    return raw


@torch.inference_mode()
def score_anatomy(frame, args):
    from transformers import AutoModel

    model = (
        AutoModel.from_pretrained(
            "ianpan/total-classifier",
            revision=REV,
            code_revision=REV,
            trust_remote_code=True,
        )
        .eval()
        .cuda()
    )
    results = []
    for _, g in frame.sort_values(["series_id", "z", "slice_path"]).groupby(
        "series_id", sort=False
    ):
        planes = (
            hu(args.png / r.slice_path, r.rescale_slope, r.rescale_intercept)
            for r in g.itertuples()
        )
        brain, skull = anatomy_scores(model, torch.device("cuda"), planes).T
        results.append(
            g[["sop"]].assign(brain=brain, skull=skull, axial_index=np.arange(len(g)))
        )
    return pd.concat(results, ignore_index=True)


def filter_anatomy(split, scores):
    f = split.merge(
        scores[["sop", "axial_index", "brain", "skull"]],
        on="sop",
        validate="1:1",
        how="left",
    )
    if not f[["brain", "skull"]].apply(lambda x: x.between(0, 1).all()).all():
        raise ValueError("Missing anatomy probabilities")
    idx = f.axial_index
    brain = f.brain.ge(0.22)
    lo = idx.where(brain).groupby(f.series_id).transform("min")
    hi = idx.where(brain | f.skull.ge(0.40)).groupby(f.series_id).transform("max")
    return f.loc[idx.between(lo, hi) | lo.isna(), split.columns].copy()


def crops(frame, args):
    from safetensors.torch import load_file

    patients = frame.loc[
        frame.split.eq("train"), ["patient_id", "fold"]
    ].drop_duplicates()
    route = patients.set_index("patient_id", verify_integrity=True).fold
    frame = frame.sort_values(["series_id", "slice_path"]).assign(
        cropper_fold=frame.patient_id.map(route).fillna(0).astype(int)
    )
    blocks = []
    for fold, part in frame.groupby("cropper_fold"):
        model = build_model(False)
        if fold == 0:
            state = {
                k.removeprefix("cropper."): v
                for k, v in load_file(
                    args.release / "weights/cropper.safetensors"
                ).items()
            }
        else:
            state = load_file(args.release / f"training/cropper_fold{fold}.safetensors")
        model.load_state_dict(state, strict=True)
        blocks.append(
            infer(
                part, model.cuda().eval(), args.png, args.workers, pad_to_256=True
            ).assign(cropper_fold=fold)
        )
    return pd.concat(blocks, ignore_index=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["png", "dicoms", "masks", "bhsd", "bhsd-manifest", "release", "output"]:
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    cv2.setNumThreads(0)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)

    def cache(name, build):
        path = out / (name + ".parquet")
        if not path.exists():
            print(f"Building {name}", flush=True)
            tmp = path.with_suffix(".tmp.parquet")
            build().to_parquet(tmp, index=False)
            tmp.replace(path)
        return pd.read_parquet(path)

    native = native_frame(args)
    geo = cache("geometry", lambda: geometry(args, native))
    frame = native.merge(geo, on=["sop", "series_id"], validate="1:1")
    if len(frame) != len(native):
        raise ValueError("Geometry coverage differs from native slice inventory")
    cache("bhsd_planes", lambda: bhsd_crosswalk(frame, args))
    actions = cache(
        "stack_actions",
        lambda: generate(geo[GEO], frame[["series_id", "sop", "any", "split"]]),
    )
    pairs, groups, drops, rebuild = duplicates(frame)
    train, decisions = curated(frame, pairs, groups, drops, rebuild, actions, False)
    all_centers, _ = curated(frame, pairs, groups, drops, rebuild, actions, True)
    votes = cache(
        "mask_votes", lambda: mask_votes(frame, args, train, decisions, pairs)
    )
    scores = cache("anatomy", lambda: score_anatomy(frame, args))
    train = filter_anatomy(train, scores)
    heldout = filter_anatomy(
        all_centers[all_centers.split.isin(["val", "test"])], scores
    )
    receipt = targets(train[train.split.eq("train")], frame, decisions, pairs, votes)
    result = train.join(receipt.filter(like="train_target_"), on="sop", validate="1:1")
    for name, df in [
        ("rsna_ich_fixed_val_v7", result.drop(columns="sop")),
        ("rsna_ich_v7_all_centers", heldout.drop(columns="sop")),
        ("reconciled_training_labels", receipt.reset_index()),
    ]:
        tmp = out / (name + ".tmp.csv")
        df.to_csv(tmp, index=False)
        tmp.replace(out / (name + ".csv"))
    cache("rsna_ich_head_crop_oof", lambda: crops(frame, args))
    print(
        f"V7 {len(train):,} slices; all-centers validation/test {len(heldout):,}; reconciled {len(receipt):,}",
        flush=True,
    )


if __name__ == "__main__":
    main()
