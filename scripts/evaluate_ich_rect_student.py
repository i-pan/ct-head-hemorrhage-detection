"""Evaluate cropped joint students on the teacher donor cohort in native coordinates."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from analyze_ich_backbone_ensemble import load_model
from evaluate_ich_auxiliary_bhsd import save_results
from skp.datasets.rsna_ich_head_crop_rect import collate_groups
from skp.toolbox.bhsd_convnext import THRESHOLDS
from skp.toolbox.ich_rect_teachers import CONFIGS, WORK, TeacherData, config, digest


def native_point(peak, coarse_peak, geometry, mask, spacing):
    y, x, h, w, b, a, d, c = geometry
    row = int(np.floor(b + (peak[0] - y + 0.5) * (d - b) / h))
    col = int(np.floor(a + (peak[1] - x + 0.5) * (c - a) / w))
    yy, xx = np.nonzero(mask)
    result = dict(
        point_row=row,
        point_col=col,
        positive=bool(len(yy)),
        point_hit=None,
        coarse_cell_hit=None,
        distance_mm=None,
        within_5mm=None,
    )
    if len(yy):
        distance = float(
            np.hypot((yy - row) * spacing[0], (xx - col) * spacing[1]).min()
        )
        inside = (b <= yy) & (yy < d) & (a <= xx) & (xx < c)
        map_y = np.floor(((yy - b + 0.5) * h / (d - b) + y) / 16)
        map_x = np.floor(((xx - a + 0.5) * w / (c - a) + x) / 16)
        result.update(
            distance_mm=distance,
            within_5mm=distance <= 5,
            point_hit=bool(
                0 <= row < mask.shape[0] and 0 <= col < mask.shape[1] and mask[row, col]
            ),
            coarse_cell_hit=bool(
                (inside & (map_y == coarse_peak[0]) & (map_x == coarse_peak[1])).any()
            ),
        )
    return result


@torch.inference_mode()
def evaluate(family, run):
    name = f"rsna_ich_{family}_rect576_aux_v7"
    meta = json.loads((run / "validation_predictions_final.json").read_text())
    assert meta["completed_epochs"] == 50 and meta["config"] == name
    assert digest(meta["checkpoint"]) == meta["checkpoint_sha256"]
    dest = run / "bhsd_final"
    dest.mkdir(exist_ok=True)
    if (dest / "completion.json").exists():
        assert (
            json.loads((dest / "completion.json").read_text())["checkpoint_sha256"]
            == meta["checkpoint_sha256"]
        )
        return
    model, _ = load_model(name, Path(meta["checkpoint"]), "cuda:0")
    manifest = (
        pd.read_parquet(WORK / "donors.parquet")
        .sort_values("fold", kind="stable")
        .reset_index(drop=True)
    )
    manifest.to_csv(dest / "manifest.csv", index=False)
    n = len(manifest)
    counts = np.zeros((n, 9, 3), np.int64)
    points = [None] * n
    logits = np.empty((n, 6), np.float32)
    geometry = np.empty((n, 10), np.int32)
    probs = np.lib.format.open_memmap(
        dest / "decoder_probabilities.npy",
        mode="w+",
        dtype=np.float16,
        shape=(n, 512, 512),
    )
    maps = np.lib.format.open_memmap(
        dest / "any_logit_maps.npy", mode="w+", dtype=np.float16, shape=(n, 36, 36)
    )
    offset = 0
    for fold in range(5):
        cfg = config(family)
        cfg.fold = fold
        data = TeacherData(cfg, "val")
        assert np.array_equal(
            data.df.slice_path, manifest.slice_path[offset : offset + len(data)]
        )
        loader = DataLoader(
            data,
            batch_size=16,
            num_workers=2,
            collate_fn=collate_groups,
            pin_memory=True,
        )
        for groups in loader:
            for group in groups:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = model(
                        {"x": group["x"].cuda()},
                        return_features=True,
                        return_segmentation=True,
                    )
                local = group["index"].numpy()
                indices = local + offset
                logits[indices] = out["logits"].float().cpu().numpy()
                p = out["segmentation_logits"][:, 0].float().sigmoid().cpu().numpy()
                coarse = out["logit_map"][
                    :, model.any_index : model.any_index + 1
                ].float()
                if not (
                    np.isfinite(p).all()
                    and torch.isfinite(coarse).all()
                    and np.isfinite(logits[indices]).all()
                ):
                    raise ValueError("Nonfinite student output")
                H, W = p.shape[-2:]
                peaks = (
                    F.interpolate(
                        coarse, size=(H, W), mode="bilinear", align_corners=False
                    )[:, 0]
                    .flatten(1)
                    .argmax(1)
                    .cpu()
                    .numpy()
                )
                coarse = coarse[:, 0].cpu().numpy()
                for j, i in enumerate(indices):
                    geom = group["geometry"][j].tolist()
                    y, x, h, w, b, a, d, c = geom
                    native = np.zeros((512, 512), np.float32)
                    native[b:d, a:c] = cv2.resize(
                        p[j, y : y + h, x : x + w],
                        (c - a, d - b),
                        interpolation=cv2.INTER_LINEAR,
                    )
                    probs[i] = native
                    mh, mw = coarse[j].shape
                    maps[i, :mh, :mw] = coarse[j]
                    geometry[i] = [*geom, mh, mw]
                    row = data.df.iloc[local[j]]
                    target = data.native_mask(row)
                    points[i] = native_point(
                        divmod(peaks[j], W),
                        np.unravel_index(coarse[j].argmax(), (mh, mw)),
                        geom,
                        target,
                        (row.row_spacing_mm, row.col_spacing_mm),
                    )
                    for k, t in enumerate(THRESHOLDS):
                        pred = native >= t
                        counts[i, k] = [(pred & target).sum(), pred.sum(), target.sum()]
        offset += len(data)
    assert offset == n and all(x is not None for x in points)
    probs.flush()
    maps.flush()
    np.save(dest / "canvas_geometry.npy", geometry)
    meta.update(
        caveat="Exploratory teacher-donor BHSD evaluation.",
        thresholds=THRESHOLDS.tolist(),
        pointing="Canvas bilinear peak projected to native pixels. Coarse hit requires a positive native pixel center in the winning stride-16 cell.",
        geometry_columns=[
            "top",
            "left",
            "rendered_h",
            "rendered_w",
            "native_y0",
            "native_x0",
            "native_y1",
            "native_x1",
            "map_h",
            "map_w",
        ],
    )
    save_results(dest, manifest, counts, points, logits, meta)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("family", choices=CONFIGS)
    ap.add_argument("run", type=Path)
    args = ap.parse_args()
    torch.set_num_threads(3)
    cv2.setNumThreads(0)
    evaluate(args.family, args.run)
