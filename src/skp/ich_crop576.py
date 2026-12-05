"""One-series inference for the cropped 576 ICH encoder–decoder ensemble."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import pandas as pd
import pydicom
import torch
from safetensors.torch import load_file
from transformers import AutoModel

from skp import ich_head_crop
from skp.ich_alt import LABELS, model_config, pool_series, sha256
from skp.ich_stack_geometry import GEOMETRY, separated_parts
from skp.models.classification.ich_auxiliary import Net

REVISION = "7c00963bf5d7a5d290f150862689e2e6c6b83e98"
FAMILIES = ("convnext", "coatnet", "maxxvitv2")


def load_component(directory, name, device):
    """Load a single cropper or trainable joint student from the release."""
    directory = Path(directory)
    receipt = json.loads((directory / "release.json").read_text())
    if receipt["model"] != "ich-crop576-v1" or receipt["labels"] != list(LABELS):
        raise ValueError("Unexpected model or label order")
    if name not in (*FAMILIES, "cropper"):
        raise ValueError(f"Unknown release component {name}")
    path = directory / "weights" / f"{name}.safetensors"
    if sha256(path) != receipt["weights"][name]["sha256"]:
        raise ValueError(f"Weight checksum mismatch for {name}")
    if name == "cropper":
        model = ich_head_crop.build_model(False)
    else:
        cfg = model_config("coatnet0" if name == "coatnet" else "convnext_tiny")
        cfg.image_height = cfg.image_width = 576
        cfg.rectangular_attention = name == "coatnet"
        if name == "maxxvitv2":
            cfg.backbone = "maxxvitv2_nano_rw_256.sw_in1k"
            cfg.backbone_img_size = True
            cfg.maxxvit_grid_size = (9, 6)
        model = Net(cfg)
    model.load_state_dict(load_file(path), strict=True)
    return model.to(device).eval()


def read_series(folder):
    records, images = [], {}
    for path in sorted(Path(folder).iterdir()):
        if not path.is_file():
            continue
        ds = pydicom.dcmread(path)
        if (
            ds.Modality != "CT"
            or int(ds.get("NumberOfFrames", 1)) != 1
            or ds.PhotometricInterpretation != "MONOCHROME2"
            or "LOCALIZER" in ds.get("ImageType", [])
        ):
            raise ValueError("Supply one single-frame axial MONOCHROME2 CT series")
        axes = np.array(ds.ImageOrientationPatient, dtype=float).reshape(2, 3)
        normal = np.cross(*axes)
        if abs(normal[2]) < max(abs(normal[:2])) or abs(normal[2]) < 0.5:
            raise ValueError("Expected axial CT planes")
        uid = str(ds.SOPInstanceUID)
        if uid in images:
            raise ValueError("Duplicate SOPInstanceUID in series folder")
        values = [*axes.ravel(), *reversed(ds.PixelSpacing), ds.Columns, ds.Rows]
        xyz = np.array(ds.ImagePositionPatient, dtype=float)
        records.append(
            dict(
                series_id=str(ds.SeriesInstanceUID),
                sop=uid,
                x=xyz[0],
                y=xyz[1],
                z=xyz[2],
                plane_position=float(xyz @ normal),
                slope=float(ds.RescaleSlope),
                intercept=float(ds.RescaleIntercept),
                **dict(zip(GEOMETRY, map(float, values), strict=True)),
            )
        )
        pixels = ds.pixel_array.astype(np.float32)
        hu = pixels * float(ds.RescaleSlope) + float(ds.RescaleIntercept)
        if not np.isfinite(hu).all() or pixels.ndim != 2:
            raise ValueError("Expected a finite calibrated image per SOP")
        images[uid] = pixels
    frame = pd.DataFrame(records)
    if frame.empty or frame.series_id.nunique() != 1:
        raise ValueError("Select a folder containing exactly one CT series")
    frame = frame.sort_values(["z", "sop"]).reset_index(drop=True)
    frame["stack"] = 0
    frame["position"] = frame.plane_position
    for stack, (part, _, _) in enumerate(separated_parts(frame), 1):
        frame.loc[part.index, "stack"] = stack
        frame.loc[part.index, "position"] = part.mm
    return frame, [images[uid] for uid in frame.sop]


def anatomy_interval(scores):
    if not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any():
        raise ValueError("Invalid anatomy probabilities")
    brain = np.flatnonzero(scores[:, 0] >= 0.22)
    if not brain.size:
        return np.arange(len(scores))
    upper = np.flatnonzero((scores[:, 0] >= 0.22) | (scores[:, 1] >= 0.40))[-1]
    return np.arange(brain[0], upper + 1)


def anatomy_scores(anatomy, device, hu_planes):
    anatomy_inputs = []
    for hu in hu_planes:
        window = ((np.clip(hu, -150, 250) + 150) / 400 * 255).astype(np.uint8)
        anatomy_inputs.append(cv2.resize(window, (256, 256)))
    x = torch.from_numpy(np.stack(anatomy_inputs)[:, None]).to(device, torch.float32)
    probs = anatomy(x[None])
    cols = [anatomy.label2index[k] for k in ("brain", "skull")]
    scores = probs[0][:, cols].cpu().numpy()
    return scores


def series_boxes(cropper, device, samples):
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
        x = torch.from_numpy(np.stack(samples)[:, None]).to(device)
        # The reference export batched up to four series of 64 cropper
        # inputs. A fixed batch stabilizes BF16 rounding at integer crop edges.
        if bf16:
            padded = x.new_zeros((256, *x.shape[1:]))
            padded[: len(x)] = x
            x = padded
        boxes = (
            ich_head_crop.corners(ich_head_crop.predict_xywh(cropper, x))[
                : len(samples)
            ]
            .cpu()
            .numpy()
        )
    if not np.isfinite(boxes).all() or np.any(
        boxes[:, 2:].max(0) <= boxes[:, :2].min(0)
    ):
        boxes = np.array([[0.0, 0.0, 1.0, 1.0]])
    return boxes


def resize_plane(pixels, slope=1.0, intercept=0.0):
    pixels = np.asarray(pixels, dtype=np.float32)
    if pixels.ndim != 2 or not pixels.size:
        raise ValueError("Each cropped plane must be a nonempty 2-D image")
    h, w = pixels.shape
    ratio = 576 / max(w, h)
    size = tuple(max(1, round(v * ratio)) for v in (w, h))
    plane = cv2.resize(pixels, size, interpolation=cv2.INTER_LINEAR)
    plane *= slope
    plane += intercept
    lower = np.array([0, -20, -800], np.float32)[:, None, None]
    width = np.array([80, 200, 2800], np.float32)[:, None, None]
    return np.clip(plane[None] - lower, 0, width) / (width + 1e-6)


def crop_planes(images, frame, boxes, retained):
    windowed = {}
    bounds = {}
    for i in retained:
        x, y, X, Y = ich_head_crop.native_union(boxes, images[i].shape)
        bounds[i] = list(map(int, (x, y, X, Y)))
        windowed[i] = resize_plane(
            images[i][y:Y, x:X], frame.at[i, "slope"], frame.at[i, "intercept"]
        )
    return windowed, bounds


def canvas_shape(triplet, windowed, dual=False):
    shapes = [windowed[i].shape[1:] for i in triplet if i is not None]
    h, w = ((np.max(shapes, axis=0) + 15) // 16) * 16
    if dual:
        h, w = 576, 480 if w <= 480 else 576
    return int(h), int(w)


def canvas(triplet, windowed, dual):
    h, w = canvas_shape(triplet, windowed, dual)
    x = np.zeros((9, h, w), np.float32)
    for j, i in enumerate(triplet):
        if i is not None:
            plane = windowed[i]
            rh, rw = plane.shape[1:]
            top, left = (h - rh) // 2, (w - rw) // 2
            x[3 * j : 3 * j + 3, top : top + rh, left : left + rw] = plane
    return torch.from_numpy(x[None])


def native_map(plane, center, box, shape, outside):
    h, w = plane.shape
    rh, rw = center.shape[1:]
    top, left = (h - rh) // 2, (w - rw) // 2
    x, y, X, Y = box
    out = np.full(shape, outside, np.float32)
    out[y:Y, x:X] = cv2.resize(plane[top : top + rh, left : left + rw], (X - x, Y - y))
    return out


class CroppedEnsemble:
    def __init__(self, directory, device="cuda:0", offline=False):
        self.device = torch.device(device)
        self.cropper = load_component(directory, "cropper", device)
        self.students = {f: load_component(directory, f, device) for f in FAMILIES}
        self.anatomy = (
            AutoModel.from_pretrained(
                "ianpan/total-classifier",
                revision=REVISION,
                code_revision=REVISION,
                trust_remote_code=True,
                local_files_only=offline,
            )
            .to(device)
            .eval()
        )

    @torch.inference_mode()
    def predict(self, folder, output, maps=False, batch_size=8):
        """Write predictions for one DICOM series into a fresh output directory."""
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        output = Path(output)
        if output.exists():
            raise FileExistsError(output)
        frame, pixels = read_series(folder)
        hu_planes = (
            plane * frame.at[i, "slope"].item() + frame.at[i, "intercept"].item()
            for i, plane in enumerate(pixels)
        )
        scores = anatomy_scores(self.anatomy, self.device, hu_planes)
        keep = anatomy_interval(scores)
        bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        samples = [
            ich_head_crop.prepare_slice(
                pixels[i], float(frame.at[i, "slope"]), float(frame.at[i, "intercept"])
            )
            for i in ich_head_crop.select_planes(len(pixels))
        ]
        boxes = series_boxes(self.cropper, self.device, samples)
        planes, bounds = crop_planes(pixels, frame, boxes, keep)
        neighbors = {}
        for _, group in (
            frame.iloc[keep].sort_values(["stack", "position", "sop"]).groupby("stack")
        ):
            ids = [None, *group.index, None]
            for j in range(1, len(ids) - 1):
                neighbors[ids[j]] = ids[j - 1 : j + 2]

        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as tmp:
            dest = Path(tmp) / "predictions"
            dest.mkdir()
            rows = [
                dict(
                    sop_instance_uid=uid,
                    brain=float(scores[i, 0]),
                    skull=float(scores[i, 1]),
                    retained=i in neighbors,
                )
                for i, uid in enumerate(frame.sop)
            ]
            groups = {}
            for i in keep:
                groups.setdefault(canvas_shape(neighbors[i], planes), []).append(i)
            raw = []
            for group in groups.values():
                for start in range(0, len(group), batch_size):
                    ids = group[start : start + batch_size]
                    logits = []
                    masks = [[] for _ in ids]
                    peaks = [[] for _ in ids]
                    for f, model in self.students.items():
                        x = torch.cat(
                            [
                                canvas(neighbors[i], planes, dual=f == "maxxvitv2")
                                for i in ids
                            ]
                        ).to(self.device)
                        with torch.autocast(
                            self.device.type, dtype=torch.bfloat16, enabled=bf16
                        ):
                            pred = model(
                                {"x": x}, return_segmentation=maps, return_features=maps
                            )
                        logits.append(pred["logits"].float().cpu())
                        if maps:
                            seg = (
                                pred["segmentation_logits"][:, 0]
                                .float()
                                .sigmoid()
                                .cpu()
                                .numpy()
                            )
                            coarse = (
                                pred["logit_map"][:, model.any_index]
                                .float()
                                .cpu()
                                .numpy()
                            )
                            for j, i in enumerate(ids):
                                dense = cv2.resize(
                                    coarse[j], (x.shape[-1], x.shape[-2])
                                )
                                masks[j].append(
                                    native_map(
                                        seg[j], planes[i], bounds[i], pixels[i].shape, 0
                                    )
                                )
                                peaks[j].append(
                                    native_map(
                                        dense,
                                        planes[i],
                                        bounds[i],
                                        pixels[i].shape,
                                        np.nan,
                                    )
                                )
                    z = torch.stack(logits).mean(0)
                    raw.append(z)
                    for j, i in enumerate(ids):
                        rows[i].update(
                            crop_xyxy=bounds[i],
                            classification=dict(zip(LABELS, z[j].sigmoid().tolist())),
                        )
                        if maps:
                            rows[i]["maps"] = f"slice_{i:05d}.npz"
                            np.savez_compressed(
                                dest / rows[i]["maps"],
                                segmentation=np.mean(masks[j], axis=0),
                                any_logit_map=np.mean(peaks[j], axis=0),
                            )
            series = pool_series(torch.cat(raw)).sigmoid()
            result = dict(
                series_instance_uid=frame.series_id.iloc[0],
                slices=rows,
                series_classification=dict(zip(LABELS, series.tolist())),
            )
            (dest / "predictions.json").write_text(
                json.dumps(result, indent=2, allow_nan=False) + "\n"
            )
            if output.exists():
                raise FileExistsError(output)
            os.rename(dest, output)
        return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--series",
        type=Path,
        required=True,
        help="folder of single-series DICOM instances",
    )
    p.add_argument(
        "--release",
        type=Path,
        required=True,
        help="downloaded folder containing release.json and weights/",
    )
    p.add_argument("--output", type=Path, required=True, help="new predictions folder")
    p.add_argument(
        "--maps", action="store_true", help="also save native-plane overlays"
    )
    p.add_argument(
        "--offline", action="store_true", help="require cached pinned TotalClassifier"
    )
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument(
        "--batch-size", type=int, default=8, help="maximum student batch per canvas"
    )
    args = p.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    ensemble = CroppedEnsemble(args.release, args.device, args.offline)
    ensemble.predict(args.series, args.output, args.maps, args.batch_size)
    print(args.output / "predictions.json")


if __name__ == "__main__":
    main()
