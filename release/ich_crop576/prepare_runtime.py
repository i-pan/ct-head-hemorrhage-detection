"""Prepare local inference weights and wheel from hash-verified final checkpoints."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
import subprocess

import torch
from safetensors.torch import save_file
from skp.ich_alt import LABELS, sha256

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FILES = [
    "__init__.py",
    "ich_alt.py",
    "ich_crop576.py",
    "ich_stack_geometry.py",
    "ich_head_crop.py",
    "configs/__init__.py",
    "configs/base.py",
    "configs/defaults.py",
    "models/__init__.py",
    "models/normalization.py",
    "models/pooling.py",
    "models/utils.py",
    "models/classification/net2d.py",
    "models/classification/ich_auxiliary.py",
    "models/classification/spatial_logit_backbones.py",
    "models/classification/coatnet_rect_attention.py",
    "models/segmentation/decoders/unet.py",
]


def prepare(output):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    evidence = json.loads((HERE / "evaluation.json").read_text())
    sources = dict(
        evidence["test_prediction_inputs"]["final_checkpoints"],
        cropper=evidence["fold0_final_cropper_sha256"],
    )
    with TemporaryDirectory(dir=output.parent) as tmp:
        work = Path(tmp)
        dest = work / "release"
        weights = dest / "weights"
        weights.mkdir(parents=True)
        entries = {}
        for name, expected in sources.items():
            if name == "cropper":
                path = ROOT / "experiments/ich_head_crop_v1/fold0/final.pt"
            else:
                config = f"rsna_ich_{name}_rect576_aux_v7"
                [meta] = (ROOT / "experiments" / config).glob(
                    "*/validation_predictions_final.json"
                )
                path = Path(json.loads(meta.read_text())["checkpoint"])
            if sha256(path) != expected:
                raise ValueError(f"Wrong final source checkpoint for {name}")
            obj = torch.load(
                path, map_location="cpu", weights_only=name == "cropper", mmap=True
            )
            if name == "cropper":
                assert (obj["fold"], obj["epoch"]) == (0, 6)
                state = obj["state_dict"]
            else:
                assert (obj["epoch"], obj["global_step"]) == (49, 14850)
                state = {
                    k.removeprefix("model."): v
                    for k, v in obj["state_dict"].items()
                    if k.startswith("model.")
                }
            target = weights / f"{name}.safetensors"
            save_file({k: v.contiguous() for k, v in state.items()}, target)
            entries[name] = dict(
                sha256=sha256(target),
                bytes=target.stat().st_size,
                source_checkpoint_sha256=expected,
            )
        project = work / "wheel"
        for filename in FILES:
            target = project / "src/skp" / filename
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / "src/skp" / filename, target)
        shutil.copyfile(HERE / "runtime.toml", project / "pyproject.toml")
        shutil.copyfile(ROOT / "LICENSE", project / "LICENSE")
        shutil.copyfile(ROOT / "release/ich_alt/LICENSE-smp", project / "LICENSE-smp")
        subprocess.run(
            ["uv", "build", "--wheel", "--out-dir", str(dest), str(project)], check=True
        )
        [wheel] = dest.glob("*.whl")
        receipt = dict(
            model="ich-crop576-v1",
            labels=list(LABELS),
            weights=entries,
            wheel=dict(
                name=wheel.name, sha256=sha256(wheel), bytes=wheel.stat().st_size
            ),
        )
        (dest / "release.json").write_text(json.dumps(receipt, indent=2) + "\n")
        shutil.copyfile(HERE / "LOCAL_USAGE.md", dest / "README.md")
        dest.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    prepare(parser.parse_args().output.resolve())
