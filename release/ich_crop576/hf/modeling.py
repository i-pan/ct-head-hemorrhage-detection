"""Transformers interface for the three final joint students and head cropper."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import AutoModel, PreTrainedModel

from .configuration import CroppedICHConfig
from .networks import build_student
from .head_crop import build_model, native_union, prepare_slice, select_planes
from .series import (
    anatomy_interval,
    anatomy_scores,
    canvas,
    predict,
    resize_plane,
    series_boxes,
    REVISION,
    FAMILIES,
)


class CroppedICHModel(PreTrainedModel):
    config_class = CroppedICHConfig

    def __init__(self, config):
        super().__init__(config)
        self.cropper = build_model(pretrained=False)
        self.students = torch.nn.ModuleDict({f: build_student(f) for f in FAMILIES})
        # TotalClassifier has its own pinned Hub revision and state dictionary.
        self._anatomy_cache = {}
        self.post_init()

    @staticmethod
    def resize(cropped_hu, *, backbone=None):
        """Window and resize three already-cropped HU planes into one CPU float32 batch.

        Supply previous, center and next planes, using None for a missing neighbor.
        The default tight canvas feeds the ensemble. Set backbone for a single student.
        """
        if backbone is not None and backbone not in FAMILIES:
            raise ValueError(f"Choose a backbone from {FAMILIES}")
        if len(cropped_hu) != 3 or cropped_hu[1] is None:
            raise ValueError("Expected three planes with a valid center slice")
        planes = {i: resize_plane(p) for i, p in enumerate(cropped_hu) if p is not None}
        indices = [i if i in planes else None for i in range(3)]
        return canvas(indices, planes, dual=backbone == "maxxvitv2")

    def forward(self, pixel_values):
        """Mean slice logits on pre-windowed, tight stride-16 triplet canvases."""
        h, w = pixel_values.shape[-2:]
        if (
            pixel_values.ndim != 4
            or pixel_values.shape[1] != 9
            or max(h, w) != 576
            or h % 16
            or w % 16
        ):
            raise ValueError(
                "Expected B x 9 x H x W with a 576-pixel long edge and stride-16 canvas"
            )
        dx, dy = ((480 if w <= 480 else 576) - w) // 2, (576 - h) // 2
        dual = torch.nn.functional.pad(pixel_values, (dx, dx, dy, dy))
        logits = [
            m({"x": dual if f == "maxxvitv2" else pixel_values})["logits"]
            for f, m in self.students.items()
        ]
        return {"logits": torch.stack([z.float() for z in logits]).mean(0)}

    @torch.inference_mode(False)
    def _anatomy_model(self, device, local_files_only):
        if "model" not in self._anatomy_cache:
            self._anatomy_cache["model"] = AutoModel.from_pretrained(
                "ianpan/total-classifier",
                revision=REVISION,
                code_revision=REVISION,
                trust_remote_code=True,
                local_files_only=local_files_only,
            ).eval()
        return self._anatomy_cache["model"].to(device)

    @torch.inference_mode()
    def prepare_series(self, hu_volume, *, local_files_only=False):
        """Get (x0,y0,x1,y1) and retained native indices for one inferior-first axial HU stack."""
        hu = np.asarray(hu_volume)
        if hu.ndim != 3 or not hu.size or hu.dtype.kind not in "ifu":
            raise ValueError(
                "Expected a nonempty numeric HU array with shape (slices, rows, columns)"
            )
        hu = hu.astype(np.float32, copy=False)
        if not np.isfinite(hu).all():
            raise ValueError("HU volume contains nonfinite values")
        self.eval()
        device = self.device
        scores = anatomy_scores(
            self._anatomy_model(device, local_files_only), device, hu
        )
        samples = [prepare_slice(hu[i]) for i in select_planes(len(hu))]
        boxes = series_boxes(self.cropper, device, samples)
        return tuple(map(int, native_union(boxes, hu.shape[1:]))), anatomy_interval(
            scores
        )

    def predict_series(
        self, folder, output, *, maps=False, batch_size=8, local_files_only=False
    ):
        """Read one complete native DICOM series and write native-SOP-keyed predictions."""
        self.eval()
        device = self.device
        pipeline = SimpleNamespace(
            device=device,
            cropper=self.cropper,
            students=self.students,
            anatomy=self._anatomy_model(device, local_files_only),
        )
        return predict(pipeline, folder, output, maps=maps, batch_size=batch_size)

    @staticmethod
    def load_student(repo_or_folder, family, *, revision=None, local_files_only=False):
        """Load only one student shard, with strict parameter and buffer matching."""
        if family not in FAMILIES:
            raise ValueError(f"Choose a student from {FAMILIES}")
        filename = f"weights/{family}.safetensors"
        path = (
            Path(repo_or_folder) / filename
            if Path(repo_or_folder).is_dir()
            else hf_hub_download(
                repo_or_folder,
                filename,
                revision=revision,
                local_files_only=local_files_only,
            )
        )
        module = build_student(family)
        prefix = f"students.{family}."
        state = load_file(path)
        if not all(k.startswith(prefix) for k in state):
            raise ValueError("Wrong component shard")
        module.load_state_dict(
            {k[len(prefix) :]: v for k, v in state.items()}, strict=True
        )
        return module.eval()
