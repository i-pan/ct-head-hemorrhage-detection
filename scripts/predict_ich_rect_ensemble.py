"""Export six raw slice logits from each final student with deterministic rectangular padding."""

import argparse
from functools import lru_cache
from importlib import import_module
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from analyze_ich_backbone_ensemble import load_model
from skp.datasets.rsna_ich_head_crop_rect import Dataset as RectDataset
from skp.toolbox.ich_rect_teachers import CONFIGS, ROOT, SPLITS, WORK, digest

OUT = ROOT / "diagnostics/rect576_v7_final_lse025"
LABELS = [
    "epidural",
    "intraparenchymal",
    "intraventricular",
    "subarachnoid",
    "subdural",
    "any",
]


class Triplets(Dataset):
    """Reuse decoded neighbors. Zero-padding to the dual canvas commutes with center cropping."""

    def __init__(self, data):
        self.data = data
        self.shapes = ((data.shapes.astype(int) + 15) // 16) * 16
        self.read_plane = lru_cache(maxsize=8)(data._load_windowed_slice)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        row = self.data.df.iloc[i]
        h, w = self.shapes[i]
        y, x = (576 - h) // 2, (576 - w) // 2
        frames = [
            self.read_plane(p, slope=row.rescale_slope, intercept=row.rescale_intercept)
            for p in (row.prev_slice_path, row.slice_path, row.next_slice_path)
        ]
        return np.concatenate([f[:, y : y + h, x : x + w] for f in frames]), i


def dual(x):
    h, w = x.shape[-2:]
    y = (576 - h) // 2
    dx = ((480 if w <= 480 else 576) - w) // 2
    return F.pad(x, (dx, dx, y, y)) if dx or y else x


def verify_inputs(data, triplets, wide_cfg, split):
    probe = RectDataset(wide_cfg, split)
    np.testing.assert_array_equal(data.df.slice_path, probe.df.slice_path)
    representatives = np.unique(triplets.shapes, axis=0, return_index=True)[1]
    indices = np.unique(np.r_[representatives, 0, len(data) - 1])
    for i in indices:
        x = torch.from_numpy(triplets[i][0])
        torch.testing.assert_close(x, data[int(i)]["x"], rtol=0, atol=0)
        torch.testing.assert_close(dual(x), probe[int(i)]["x"], rtol=0, atol=0)
    return len(indices)


def all_centers_changes(split, out):
    """Rerun every series whose membership changes when negative stacks are retained."""
    from prepare_ich_cropped_v7 import boundaries

    base = pd.read_csv(SPLITS.with_name("rsna_ich_fixed_val_v6_all_centers.csv"))
    base = base[base.split == split].copy()
    cols = base.columns.tolist()
    scores = pd.read_parquet(
        ROOT / "diagnostics/ich_totalclassifier_brain/slice_scores.parquet",
        columns=["series_id", "slice_path", "axial_index", "brain_probability"],
    )
    frame = base.merge(
        scores, on=["series_id", "slice_path"], validate="1:1", how="left"
    )
    assert frame.brain_probability.between(0, 1).all()
    keep, _, _ = boundaries(
        frame, ROOT / "diagnostics/ich_totalclassifier_brain/v7_skull"
    )
    full = frame.loc[keep, cols]
    curated = pd.read_csv(SPLITS, usecols=cols)
    curated = curated[curated.split == split]
    assert set(curated.slice_path) <= set(full.slice_path)
    shared = full[full.slice_path.isin(curated.slice_path)]
    pd.testing.assert_frame_equal(
        shared[cols].sort_values("slice_path").reset_index(drop=True),
        curated[cols].sort_values("slice_path").reset_index(drop=True),
    )
    full.to_parquet(out / "expected_all_centers.parquet", index=False)
    changed = full.loc[~full.slice_path.isin(curated.slice_path), "series_id"].unique()
    path = out / "affected_series.csv"
    full[full.series_id.isin(changed)].to_csv(path, index=False)
    return path


def published_student(release, family, config_name, device):
    from safetensors.torch import load_file

    info = json.loads((release / "release.json").read_text())["components"][family]
    if info["state"] != "raw final" or info["epoch"] != 50:
        raise ValueError(f"Unexpected released student state for {family}")
    shard = release / info["file"]
    expected = json.loads((release / "inventory.json").read_text())[info["file"]][
        "sha256"
    ]
    if digest(shard) != expected:
        raise ValueError(f"Incorrect released shard for {family}")
    cfg = import_module(f"skp.configs.{config_name}").cfg.__deepcopy__()
    cfg.pretrained = False
    model = import_module(f"skp.models.{cfg.model}").Net(cfg)
    prefix = f"students.{family}."
    state = {k.removeprefix(prefix): v for k, v in load_file(shard).items()}
    model.load_state_dict(state, strict=True)
    return (
        model.eval().to(device),
        cfg,
        dict(checkpoint_sha256=info["source_checkpoint_sha256"], shard_sha256=expected),
    )


@torch.inference_mode()
def run(split, device, all_centers, manifest=None, output=OUT, release=None):
    if release is not None and manifest is None:
        raise ValueError("Pass the complete local evaluation manifest with --release")
    torch.set_num_threads(2)
    cv2.setNumThreads(0)
    torch.cuda.set_device(device)
    out = output / ("all_centers_" + split if all_centers else split)
    out.mkdir(parents=True, exist_ok=False)
    annotations = (
        all_centers_changes(split, out) if all_centers else (manifest or SPLITS)
    )
    models, configs, provenance = {}, {}, {}
    for family in CONFIGS:
        name = f"rsna_ich_{family}_rect576_aux_v7"
        if release is not None:
            m, cfg, info = published_student(release, family, name, device)
        else:
            [sidecar] = (ROOT / "experiments" / name).glob(
                "*/validation_predictions_final.json"
            )
            info = json.loads(sidecar.read_text())
            assert (
                info["config"] == name
                and info["role"] == "final"
                and info["prediction_weights"] == "raw"
            )
            assert info["completed_epochs"] == 50 and info["global_step"] > 0
            assert digest(info["checkpoint"]) == info["checkpoint_sha256"]
            m, cfg = load_model(name, Path(info["checkpoint"]), device)
        assert (
            len(m.decoder) == 5
            and m.segmentation_head.out_channels == 1
            and cfg.label_columns == LABELS
        )
        cfg.tight_crop_eval = True
        cfg.test_transforms = cfg.val_transforms
        assert (
            not cfg.val_transforms.transforms
            and Path(cfg.annotations_file).resolve() == SPLITS
        )
        cfg.annotations_file = str(annotations)
        models[family], configs[family] = m, cfg
        provenance[family] = info
    cfg = configs["convnext"]
    data = RectDataset(cfg, split)
    if release is None:
        donors = pd.read_parquet(WORK / "donors.parquet", columns=["patient_id"])
        assert set(data.df.patient_id).isdisjoint(donors.patient_id)
    assert set(data.df.split) == {split} and data.df.slice_path.is_unique
    ds = Triplets(data)
    checked = verify_inputs(data, ds, configs["maxxvitv2"], split)
    df = data.df[
        ["patient_id", "study_id", "series_id", "series_uid", "slice_path", *LABELS]
    ].copy()
    df["tight_height"], df["tight_width"] = ds.shapes.T
    df["dual_width"] = np.where(df.tight_width <= 480, 480, 576)
    df.to_parquet(out / "slices.parquet", index=False)
    if split == "val" and not all_centers and manifest is None:
        for d in provenance.values():
            run_dir = Path(d["checkpoint"]).parents[2]
            with np.load(run_dir / "validation_predictions_final.npz") as a:
                np.testing.assert_array_equal(df[LABELS], a["targets"])
                np.testing.assert_array_equal(
                    df.series_uid.map(data.series_index), a["groups"]
                )
    batches = []
    for _, indices in df.groupby(
        ["tight_height", "tight_width"], sort=False
    ).indices.items():
        batches.extend(indices[i : i + 32].tolist() for i in range(0, len(indices), 32))
    loader = DataLoader(
        ds, batch_sampler=batches, num_workers=4, pin_memory=True, prefetch_factor=1
    )
    logits = {k: np.full((len(df), 6), np.nan, np.float32) for k in models}
    seen = np.zeros(len(df), int)
    print(
        split,
        len(df),
        "slices",
        len(batches),
        "batches; native input parity:",
        checked,
        "probes",
        flush=True,
    )
    for j, (x, ids) in enumerate(loader, 1):
        x = x.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for family, model in models.items():
                inp = dual(x) if family == "maxxvitv2" else x
                logits[family][ids.numpy()] = (
                    model({"x": inp})["logits"].float().cpu().numpy()
                )
        seen[ids.numpy()] += 1
        if j % 100 == 0 or j == len(loader):
            print(split, j, "/", len(loader), flush=True)
    assert (seen == 1).all() and all(np.isfinite(z).all() for z in logits.values())
    np.savez_compressed(out / "slice_logits.npz", **logits)
    receipt = dict(
        split=split,
        canvas="tight stride-16 or smallest fitting 576x480/576x576",
        input_parity_probes=checked,
        models=provenance,
        labels=LABELS,
        slices=len(df),
        split_sha256=digest(annotations),
        crop_sha256=digest(cfg.head_crop_manifest),
        donor_sha256=digest(WORK / "donors.parquet") if release is None else None,
        manifest_sha256=digest(out / "slices.parquet"),
        logits_sha256=digest(out / "slice_logits.npz"),
    )
    (out / "completion.json").write_text(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=["val", "test"])
    p.add_argument("device")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--all-centers-changes", action="store_true")
    source.add_argument("--manifest", type=Path, help="Complete evaluation split CSV")
    p.add_argument("--output", type=Path, default=OUT)
    p.add_argument(
        "--release",
        type=Path,
        help="Downloaded Crop576 HF snapshot for evaluation without retraining",
    )
    a = p.parse_args()
    run(a.split, a.device, a.all_centers_changes, a.manifest, a.output, a.release)
