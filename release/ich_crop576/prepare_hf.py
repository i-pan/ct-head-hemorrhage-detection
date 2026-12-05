"""Assemble the stand-alone, wheel-free Hugging Face candidate into a fresh folder."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import textwrap

from safetensors.torch import load_file, save_file

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = ROOT / "src/skp"
REPO = "ianpan/ct-head-hemorrhage-detection-crop576"


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def definitions(path, names=None, class_name=None):
    """Copy the actual research definitions, including decorators, in source order."""
    source = path.read_text()
    lines = source.splitlines(keepends=True)
    nodes = ast.parse(source).body
    if class_name:
        nodes = next(n for n in nodes if getattr(n, "name", None) == class_name).body
    chosen = [
        n
        for n in nodes
        if isinstance(n, (ast.ClassDef, ast.FunctionDef))
        and (names is None or n.name in names)
    ]
    if names and {n.name for n in chosen} != set(names):
        raise ValueError(f"Missing definition in {path.name}")
    return "\n\n".join(
        textwrap.dedent(
            "".join(
                lines[
                    min([n.lineno, *(d.lineno for d in n.decorator_list)])
                    - 1 : n.end_lineno
                ]
            )
        )
        for n in chosen
    )


def substitute(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Expected a single source match: {old}")
    return text.replace(old, new)


def runtime(dest):
    for name in ("modeling", "configuration"):
        shutil.copyfile(HERE / "hf" / f"{name}.py", dest / f"{name}.py")
    shutil.copyfile(SRC / "ich_head_crop.py", dest / "head_crop.py")

    net = SRC / "models"
    base = (HERE / "hf/student_base.txt").read_text()
    spatial = definitions(net / "classification/spatial_logit_backbones.py", ["Net"])
    spatial = substitute(spatial, "class Net(", "class SpatialNet(")
    spatial = substitute(
        spatial,
        'with patch("skp.models.classification.net2d.create_model", side_effect=create):\n            super().__init__(cfg)',
        "super().__init__(cfg, create)",
    )
    aux = definitions(net / "classification/ich_auxiliary.py")
    aux = substitute(
        aux,
        'import_module(f"skp.models.{cfg.auxiliary_base_model}").Net(cfg)',
        "SpatialNet(cfg)",
    )
    pieces = [
        (HERE / "hf/network_header.txt").read_text(),
        definitions(SRC / "configs/base.py", ["Config"]),
        definitions(net / "normalization.py"),
        definitions(
            net / "segmentation/decoders/unet.py",
            ["SeparableConv2d", "Conv2dAct", "SCSEModule", "Attention", "DecoderBlock"],
        ),
        definitions(net / "classification/coatnet_rect_attention.py"),
        base,
        spatial,
        aux,
        (HERE / "hf/student_config.txt").read_text(),
    ]
    (dest / "networks.py").write_text("\n\n".join(pieces))
    series = SRC / "ich_crop576.py"
    parts = [
        (HERE / "hf/series_header.txt").read_text(),
        (SRC / "ich_stack_geometry.py").read_text(),
        definitions(SRC / "ich_alt.py", ["pool_series"]),
        definitions(
            series,
            [
                "read_series",
                "anatomy_interval",
                "anatomy_scores",
                "series_boxes",
                "resize_plane",
                "crop_planes",
                "canvas_shape",
                "canvas",
                "native_map",
            ],
        ),
        definitions(series, ["predict"], "CroppedEnsemble"),
    ]
    (dest / "series.py").write_text("\n\n".join(parts).replace("ich_head_crop.", ""))


def prepare(weights, output):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        dest = Path(tmp) / "candidate"
        (dest / "weights").mkdir(parents=True)
        runtime(dest)
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/export_ich_rect_replay_metadata.py"),
                str(dest / "reproduction"),
            ],
            check=True,
        )
        source = json.loads((weights / "release.json").read_text())
        evidence = json.loads((HERE / "evaluation.json").read_text())
        expected = dict(
            evidence["test_prediction_inputs"]["final_checkpoints"],
            cropper=evidence["fold0_final_cropper_sha256"],
        )
        index, entries, total = {}, {}, 0
        if set(source["weights"]) != set(expected):
            raise ValueError("Incomplete component set")
        for name, info in source["weights"].items():
            filename = f"weights/{name}.safetensors"
            if (
                info["source_checkpoint_sha256"] != expected[name]
                or digest(weights / filename) != info["sha256"]
            ):
                raise ValueError(f"Unexpected checkpoint for {name}")
            prefix = "cropper." if name == "cropper" else f"students.{name}."
            tensors = {prefix + k: v for k, v in load_file(weights / filename).items()}
            save_file(tensors, dest / filename, metadata={"format": "pt"})
            index.update({k: filename for k in tensors})
            total += sum(v.numel() * v.element_size() for v in tensors.values())
            entries[name] = dict(
                file=filename,
                state="raw final",
                epoch=6 if name == "cropper" else 50,
                fold=0,
                source_checkpoint_sha256=expected[name],
            )
        write_json(
            dest / "model.safetensors.index.json",
            {"metadata": {"total_size": total}, "weight_map": index},
        )
        labels = source["labels"]
        write_json(
            dest / "config.json",
            dict(
                model_type="cropped_ich",
                architectures=["CroppedICHModel"],
                auto_map={
                    "AutoModel": "modeling.CroppedICHModel",
                    "AutoConfig": "configuration.CroppedICHConfig",
                },
                id2label=dict(enumerate(labels)),
                label2id={v: k for k, v in enumerate(labels)},
                torch_dtype="float32",
            ),
        )
        shutil.copyfile(HERE / "hf/requirements.txt", dest / "requirements.txt")
        for name in (
            "README.md",
            "NOTICE.md",
            "evaluation.json",
            "REPRODUCTION.md",
            "DATA_QC.md",
        ):
            shutil.copyfile(
                HERE / "hf" / name if (HERE / "hf" / name).exists() else HERE / name,
                dest / name,
            )
        for src, name in [
            (ROOT / "LICENSE", "LICENSE-code"),
            (ROOT / "release/ich_alt/LICENSE-smp", "LICENSE-smp"),
            (ROOT / "release/ich_alt/LICENSE-weights", "LICENSE-weights"),
        ]:
            shutil.copyfile(src, dest / name)
        # Versioned ledgers were prepared specifically for release; copy only inventoried files.
        qc = ROOT / "docs/dataset-curation"
        for version, sha in evidence["curation_inventory_sha256"].items():
            inventory = qc / version / "SHA256SUMS"
            if digest(inventory) != sha:
                raise ValueError(f"Changed {version} curation manifest")
            target = dest / "dataset-curation" / version
            target.mkdir(parents=True)
            shutil.copyfile(inventory, target / "SHA256SUMS")
            for line in inventory.read_text().splitlines():
                expected_hash, filename = line.split(maxsplit=1)
                if (
                    Path(filename).name != filename
                    or digest(qc / version / filename) != expected_hash
                ):
                    raise ValueError(f"Unexpected curation artifact {filename}")
                shutil.copyfile(qc / version / filename, target / filename)
        for name in ("rsna2026_alignment.md", "rsna2026_study_corrections.csv"):
            shutil.copyfile(qc / name, dest / "dataset-curation" / name)
        sources = [
            *[
                SRC / name
                for name in (
                    "ich_alt.py",
                    "ich_crop576.py",
                    "ich_head_crop.py",
                    "ich_stack_geometry.py",
                )
            ],
            ROOT / "scripts/export_ich_rect_replay_metadata.py",
            HERE / "prepare_hf.py",
            HERE / "verify_hf.py",
            *sorted((HERE / "hf").glob("*.txt")),
            *sorted((HERE / "hf").glob("*.py")),
            *[
                SRC / p
                for p in (
                    "configs/base.py",
                    "models/normalization.py",
                    "models/segmentation/decoders/unet.py",
                    "models/classification/net2d.py",
                    "models/classification/ich_auxiliary.py",
                    "models/classification/spatial_logit_backbones.py",
                    "models/classification/coatnet_rect_attention.py",
                )
            ],
        ]
        write_json(
            dest / "release.json",
            dict(
                repo_id=REPO,
                status="prepared locally",
                components=entries,
                pooling="mean slice logits, normalized LSE T=0.25, sigmoid",
                anatomy_model="ianpan/total-classifier",
                anatomy_revision="7c00963bf5d7a5d290f150862689e2e6c6b83e98",
                source_base_commit=subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
                ).strip(),
                source_note="Working-tree source hashes identify the local implementation on top of this base.",
                source_sha256={str(p.relative_to(ROOT)): digest(p) for p in sources},
            ),
        )
        write_inventory(dest)
        dest.rename(output)


def write_inventory(folder):
    paths = sorted(
        p for p in folder.rglob("*") if p.is_file() and p != folder / "inventory.json"
    )
    write_json(
        folder / "inventory.json",
        {
            str(p.relative_to(folder)): {"sha256": digest(p), "bytes": p.stat().st_size}
            for p in paths
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "runtime", type=Path, help="verified local four-weight runtime folder"
    )
    parser.add_argument("output", type=Path, help="new HF staging directory")
    args = parser.parse_args()
    prepare(args.runtime.resolve(), args.output.resolve())
