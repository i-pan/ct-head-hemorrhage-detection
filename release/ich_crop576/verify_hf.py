"""Verify the Hub candidate offline against installed-runtime DICOM predictions."""

import argparse
import importlib.metadata
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import cv2
import torch
from safetensors import safe_open
from transformers import AutoModel
from transformers.dynamic_module_utils import get_class_from_dynamic_module

from prepare_hf import digest, write_inventory, write_json


def compare(pred, folder, reference):
    ref = json.loads((reference / "predictions.json").read_text())
    if pred["series_instance_uid"] != ref["series_instance_uid"] or len(
        pred["slices"]
    ) != len(ref["slices"]):
        raise ValueError("Different input series or row count")
    slice_deltas, map_deltas = [], []
    count = 0

    def scores(a, b):
        assert a.keys() == b.keys()
        return max(abs(a[k] - b[k]) for k in a)

    for a, b in zip(pred["slices"], ref["slices"], strict=True):
        assert a.keys() == b.keys()
        for key in a.keys() - {"classification", "maps"}:
            assert a[key] == b[key], key
        if a["retained"]:
            slice_deltas.append(scores(a["classification"], b["classification"]))
        if "maps" in a:
            count += 1
            with np.load(folder / a["maps"]) as m, np.load(reference / b["maps"]) as n:
                assert set(m) == set(n) == {"segmentation", "any_logit_map"}
                for k in m:
                    assert m[k].shape == n[k].shape
                    np.testing.assert_array_equal(np.isnan(m[k]), np.isnan(n[k]))
                    map_deltas.append(float(np.nanmax(np.abs(m[k] - n[k]))))
    result = dict(
        native_slices=len(ref["slices"]),
        retained_slices=len(slice_deltas),
        native_overlay_pairs=count,
        max_slice_probability_difference=max(slice_deltas),
        max_series_probability_difference=scores(
            pred["series_classification"], ref["series_classification"]
        ),
        max_overlay_difference=max(map_deltas, default=None),
    )
    if (
        max(
            result["max_slice_probability_difference"],
            result["max_series_probability_difference"],
            max(map_deltas, default=0),
        )
        > 1e-5
    ):
        raise ValueError(f"Wheel-free and reference outputs differ: {result}")
    return result


def check_resize(model):
    # Independent reference for interpolation, HU windows, neighbor order and padding.
    cases = []
    for h, w in [(257, 205), (576, 480), (576, 481), (256, 256), (199, 271)]:
        center = (np.arange(h * w).reshape(h, w) % 2200 - 900).astype(np.int16)
        triplet = [None, center, center[::-1]]
        rw, rh = (round(v * 576 / max(w, h)) for v in (w, h))
        tight = tuple((v + 15) // 16 * 16 for v in (rh, rw))
        for family in (None, "convnext", "coatnet", "maxxvitv2"):
            actual = model.resize(triplet, backbone=family)
            H, W = (576, 480 if rw <= 480 else 576) if family == "maxxvitv2" else tight
            expected = np.zeros((1, 9, H, W), dtype=np.float32)
            y, x = (H - rh) // 2, (W - rw) // 2
            for j in (1, 2):
                hu = cv2.resize(triplet[j].astype(np.float32), (rw, rh))
                for k, (lo, width) in enumerate([(0, 80), (-20, 200), (-800, 2800)]):
                    expected[0, 3 * j + k, y : y + rh, x : x + rw] = np.clip(
                        hu - lo, 0, width
                    ) / (width + 1e-6)
            np.testing.assert_array_equal(actual.numpy(), expected)
        cases.append([h, w])
    return cases


def verify(folder, cases, device):
    if importlib.util.find_spec("skp") is not None:
        raise ValueError(
            "Use a fresh environment without the project or custom wheel installed"
        )
    inv = json.loads((folder / "inventory.json").read_text())
    for rel, entry in inv.items():
        assert (folder / rel).stat().st_size == entry["bytes"] and digest(
            folder / rel
        ) == entry["sha256"], rel
    model, info = AutoModel.from_pretrained(
        str(folder),
        trust_remote_code=True,
        local_files_only=True,
        output_loading_info=True,
    )
    if any(info.values()):
        raise ValueError(info)
    params = model.state_dict()
    seen = set()
    for shard in sorted((folder / "weights").glob("*.safetensors")):
        with safe_open(shard, framework="pt", device="cpu") as handle:
            for k in handle.keys():
                assert k not in seen and torch.equal(params[k], handle.get_tensor(k)), k
                seen.add(k)
    assert seen == set(params)
    model.to(device).eval()
    report = dict(
        package="wheel-free Transformers AutoModel",
        transformers=importlib.metadata.version("transformers"),
        torch=torch.__version__,
        device=torch.cuda.get_device_name(device)
        if device.startswith("cuda")
        else device,
        fully_matched_state_tensors=len(seen),
        resize_verified_native_shapes=check_resize(model),
        cases=[],
    )
    with TemporaryDirectory() as tmp:
        for idx, (dicoms, reference) in enumerate(cases):
            out = Path(tmp) / str(idx)
            ref = json.loads((reference / "predictions.json").read_text())
            maps = any("maps" in r for r in ref["slices"])
            pred = model.predict_series(dicoms, out, maps=maps, local_files_only=True)
            report["cases"].append(compare(pred, out, reference))
        # Use a folder with a single shard to exercise the documented selective download.
        only = Path(tmp) / "single_student"
        (only / "weights").mkdir(parents=True)
        for p in folder.glob("*.py"):
            (only / p.name).symlink_to(p.resolve())
        (only / "weights/convnext.safetensors").symlink_to(
            (folder / "weights/convnext.safetensors").resolve()
        )
        cls = get_class_from_dynamic_module(
            "modeling.CroppedICHModel", str(only), local_files_only=True
        )
        student = cls.load_student(only, "convnext").to(device).train()
        x = torch.zeros(1, 9, 576, 480, device=device)
        out = student({"x": x}, return_segmentation=True)
        assert out["logits"].shape == (1, 6) and out["segmentation_logits"].shape == (
            1,
            1,
            576,
            480,
        )
        (out["logits"].mean() + out["segmentation_logits"].mean()).backward()
        for head in (student.linear, student.segmentation_head):
            assert (
                head.weight.grad is not None and torch.isfinite(head.weight.grad).all()
            )
    report["single_shard_finetuning"] = (
        "ConvNeXt: strict load; backward through classification and decoder heads"
    )
    report["scope"] = (
        "Local candidate, offline, against previously verified wheel outputs. Live Hub revision pending publication."
    )
    write_json(folder / "verification.json", report)
    write_inventory(folder)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--case",
        nargs=2,
        action="append",
        required=True,
        type=Path,
        metavar=("DICOM_SERIES", "REFERENCE_OUTPUT"),
    )
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    torch.set_num_threads(2)
    verify(args.folder.resolve(), args.case, args.device)
