"""Cropped BHSD donors, teacher initialization and soft-mask geometry."""

from importlib import import_module
from pathlib import Path
import hashlib
import json

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from torch import nn

from skp.datasets.rsna_ich_head_crop_rect import Dataset as RectDataset
from skp.models.segmentation.decoders.unet import DecoderBlock
from skp.toolbox.ich_paths import ROOT, assert_teacher_isolation, path

CONFIGS = {
    "convnext": "rsna_ich_convnext_tiny_s16_head_crop576_rect",
    "coatnet": "rsna_ich_coatnet0_s16_head_crop576_rect",
    "maxxvitv2": "rsna_ich_maxxvitv2_nano_s16_head_crop576_dual",
}
WORK = ROOT / "experiments/ich_rect576_v7_alt"
SPLITS = path("ICH_SPLITS", ROOT / "data/folds/rsna_ich_fixed_val_v7.csv")


def config(family):
    cfg = import_module(f"skp.configs.{CONFIGS[family]}").cfg.__deepcopy__()
    cfg.annotations_file = str(SPLITS)
    cfg.fold = 0
    return cfg


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def json_write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


def prepare():
    WORK.mkdir(parents=True, exist_ok=True)
    cohort = pd.read_csv(
        path("ICH_BHSD_MANIFEST", ROOT / "data/bhsd/bhsd_segmentation_slices.csv")
    )
    matched = pd.read_parquet(
        path(
            "ICH_BHSD_PLANES",
            ROOT / "diagnostics/ich_label_audit/bhsd_pixel_matched.parquet",
        )
    )
    cohort = cohort.merge(
        matched,
        left_on=["series_uid", "slice_index", "study_id"],
        right_on=["uid", "bhsd_index", "study_id"],
        validate="one_to_one",
        how="left",
    )
    assert cohort.matches.eq(1).all() and cohort.slice_path.is_unique
    assert cohort.has_mask.equals(cohort.mask_pixels.gt(0))
    splits = pd.read_csv(SPLITS, usecols=["split", "patient_id"])
    heldout = cohort.patient_id.isin(
        splits.loc[splits.split.isin(["val", "test"]), "patient_id"]
    )
    cohort[heldout].to_csv(WORK / "excluded_teacher_slices.csv", index=False)
    cohort = cohort[~heldout].copy()
    assert_teacher_isolation(cohort, splits)
    assert cohort.groupby("patient_id").fold.nunique().eq(1).all()
    cohort["series_id"] = cohort.slice_path.str.split("/").str[-2]
    rescale = pd.read_csv(config("convnext").rescale_file)
    cohort = cohort.merge(
        rescale,
        on=["series_id", "study_id", "patient_id"],
        how="left",
        validate="many_to_one",
    )
    assert cohort[["rescale_slope", "rescale_intercept"]].notna().all().all()
    cohort = cohort.sort_values("slice_path")
    neighbors = cohort.groupby("series_id").slice_path
    cohort["prev_slice_path"] = neighbors.shift(1)
    cohort["next_slice_path"] = neighbors.shift(-1)
    assert (
        cohort.groupby("series_id")
        .bhsd_index.apply(lambda s: np.all(np.diff(s) == -1))
        .all()
    )
    cohort.to_parquet(WORK / "donors.parquet", index=False)
    checkpoints = {}
    for family, name in CONFIGS.items():
        metas = list(
            (ROOT / "experiments" / name).glob("*v7/validation_predictions_final.json")
        )
        if len(metas) != 1:
            raise ValueError((name, metas))
        meta = json.loads(metas[0].read_text())
        assert meta["completed_epochs"] == 50 and meta["config"] == name
        assert digest(meta["checkpoint"]) == meta["checkpoint_sha256"]
        checkpoints[family] = meta
    json_write(WORK / "classifiers.json", checkpoints)


def place_mask(square, shape, placement):
    top, left, h, w, y, x = placement
    result = np.zeros(shape, np.float32)
    result[y : y + h, x : x + w] = square[top : top + h, left : left + w]
    return result


class TeacherData(RectDataset):
    def _load_annotations(self):
        return pd.read_parquet(WORK / "donors.parquet")

    def _filter_mode(self, df, mode):
        if mode == "train":
            return df[df.fold.ne(self.cfg.fold) & df.has_mask]
        return df[df.fold.eq(self.cfg.fold)]

    def __init__(self, cfg, mode):
        cfg.tight_crop_eval = True
        super().__init__(cfg, mode)
        if mode == "train":
            ops = [
                t
                for t in cfg.train_transforms.transforms[0].transforms
                if not isinstance(t, A.CoarseDropout)
            ]
            self.transforms = A.Compose(
                [A.OneOf(ops, p=1), A.HorizontalFlip(p=0.25), A.VerticalFlip(p=0.25)]
            )

    def native_mask(self, row):
        mask = np.load(row.mask_volume_path, mmap_mode="r")[..., row.slice_index]
        return (mask[:, ::-1] if row.flip_x else mask) > 0

    def _canvas_sample(self, index, row, triplet, placement):
        x = np.concatenate(triplet).transpose(1, 2, 0)
        mask = self.native_mask(row)
        a, b, c, d = self.boxes[(row.series_id, *mask.shape)]
        top, left, h, w, y, offset = placement
        # BHSD has a single native grid per series, hence identical triplet boxes.
        target = np.zeros(x.shape[:2], np.uint8)
        target[y : y + h, offset : offset + w] = cv2.resize(
            mask[b:d, a:c].astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST
        )
        if self.mode == "train":
            aug = self.transforms(image=x, mask=target)
            x, target = aug["image"], aug["mask"]
            if np.random.random() < self.depth_flip_p:
                x = x.reshape(*x.shape[:2], 3, 3)[:, :, ::-1].reshape(x.shape)
        return dict(
            x=torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))),
            target=torch.from_numpy(target[None].copy()),
            index=index,
            geometry=torch.tensor([y, offset, h, w, b, a, d, c]),
        )


class Teacher(nn.Module):
    def __init__(self, family, initialize=False):
        super().__init__()
        cfg = config(family)
        cfg.pretrained = False
        base = import_module(f"skp.models.{cfg.model}").Net(cfg)
        if initialize:
            meta = json.loads((WORK / "classifiers.json").read_text())[family]
            ckpt = torch.load(
                meta["checkpoint"], mmap=True, map_location="cpu", weights_only=False
            )
            assert ckpt["epoch"] == 49 and ckpt["global_step"] == meta["global_step"]
            base.load_state_dict(
                {
                    k[6:]: v
                    for k, v in ckpt["state_dict"].items()
                    if k.startswith("model.")
                },
                strict=True,
            )
        self.encoder = base.backbone
        self.normalize = base.normalize
        info = self.encoder.feature_info
        self.indices = list(range(len(info) - 4, len(info)))
        channels = [s["num_chs"] for s in info[-4:]]
        self.decoder = nn.ModuleList(
            [
                DecoderBlock(base.feature_dim, channels[-2], 256),
                DecoderBlock(256, channels[-3], 128),
                DecoderBlock(128, channels[-4], 64),
                DecoderBlock(64, 0, 32),
                DecoderBlock(32, 0, 16),
            ]
        )
        self.head = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        last, skips = self.encoder.forward_intermediates(
            self.normalize(x), indices=self.indices
        )
        y = self.encoder.forward_head(last)
        assert y.shape[-2:] == (x.shape[-2] // 16, x.shape[-1] // 16)
        for i, block in enumerate(self.decoder):
            y = block(y, skips[-2 - i] if i < 3 else None)
        y = self.head(y)
        assert y.shape[-2:] == x.shape[-2:]
        return y
