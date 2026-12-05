---
license: apache-2.0
library_name: transformers
pipeline_tag: image-classification
tags:
- medical
- ct
- intracranial-hemorrhage
- image-segmentation
- timm
metrics:
- roc_auc
---

# CT Head Hemorrhage Detection — Cropped 576 Ensemble

This ensemble scores any intracranial hemorrhage and five hemorrhage subtypes on axial head CT, both per slice and per series. It uses the **final epoch-50 encoder–decoder students** from three backbone families. Each has a stride-16 spatial classification head and a binary U-Net decoder for exploratory localization.

The ensemble uses the same mean-logit and series-pooling method as the published `-alt` model. This version adds a learned series head crop, uses a 576-pixel long edge with backbone-specific rectangular canvases, replaces MaxViT-Tiny with MaxxViT-V2 Nano, and trains on the curated V7 cohort. Its intended use is retrospective research. [Published alternate ensemble](https://huggingface.co/ianpan/ct-head-hemorrhage-detection-alt) · [Original MaxViT/BiGRU model](https://huggingface.co/ianpan/ct-head-hemorrhage-detection) · [Training reproduction](https://github.com/i-pan/ct-head-hemorrhage-detection/blob/2c3f64a9f50e91cc933460683762a5a8157a0cc7/docs/ICH_CROP576.md)

## Run the ensemble on one CT series

Use Python 3.12. Install PyTorch 2.6.0 and torchvision 0.21.0 for your hardware, then install the pinned inference dependencies. In a downloaded snapshot, use `python -m pip install -r requirements.txt`. For direct Hub use after publication, install from the release repository as shown below. [Dependency versions](requirements.txt)

```bash
python -m pip install -r https://huggingface.co/ianpan/ct-head-hemorrhage-detection-crop576/resolve/main/requirements.txt
```

```python
import torch
from huggingface_hub import HfApi
from transformers import AutoModel

repo = "ianpan/ct-head-hemorrhage-detection-crop576"
revision = HfApi().model_info(repo).sha  # Save this commit to reproduce the run.
model = AutoModel.from_pretrained(repo, revision=revision, trust_remote_code=True)
model = model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
result = model.predict_series("/path/to/one/axial-dicom-series", "ich-result", maps=True)
print(result["series_classification"]["any"])
```

For a local download, pass the snapshot directory as the first argument to `AutoModel.from_pretrained`. This loads the cropper and all three students. The first series call loads and caches the pinned TotalClassifier model used for anatomy selection. The DICOM images and output files stay on the machine running Python. For disconnected use, pre-cache both repositories and their custom code, then pass `local_files_only=True` to both calls. You can download the full release ahead of time with `snapshot_download(repo, revision=revision)` from `huggingface_hub`.

Supply a folder containing one complete single-frame axial MONOCHROME2 CT series with its geometry and per-instance HU calibration. Compressed transfer syntaxes require a compatible pydicom pixel decoder. Reuse the loaded model for successive series and give each call a fresh output directory. Omit `maps=True` for classification alone. Reduce `batch_size` from 8 if student inference exceeds available GPU memory.

`ich-result/predictions.json` contains the six series probabilities and a row for every original SOP, including brain and skull scores and a retention flag. Retained slices also have six probabilities and a crop box in native pixel coordinates, with exclusive upper bounds. With maps enabled, each retained row links to a NumPy archive. Its `segmentation` array contains ungated decoder probabilities, with zero outside the crop. Its `any_logit_map` array contains upsampled coarse logits, with NaN outside the crop. Both arrays use the original SOP's rows and columns.

### Run from a NumPy volume returned by your DICOM pipeline

Load the ensemble as above. Supply one complete, continuous axial acquisition as a NumPy array of shape `(slices, rows, columns)`, ordered inferior to superior on a common native grid. Apply each DICOM instance’s rescale slope and intercept to its stored pixels to obtain HU. Preserve the native in-plane orientation. For repeated or interleaved acquisitions, resolve stack membership from DICOM geometry before using this single-stack example, or use `predict_series` on the original DICOM folder.

```python
import math
import numpy as np
import torch

hu = np.load("series_hu.npy")  # Your loader's original, unwindowed axial HU volume.
(x0, y0, x1, y1), keep = model.prepare_series(hu)
cropped = hu[keep, y0:y1, x0:x1]  # One native-pixel box for the entire series.

def triplet_at(j):
    previous = cropped[j - 1] if j > 0 else None
    following = cropped[j + 1] if j + 1 < len(cropped) else None
    return [previous, cropped[j], following]

use_bf16 = model.device.type == "cuda" and torch.cuda.is_bf16_supported()
batches = []
with torch.inference_mode():
    for start in range(0, len(keep), 8):
        # resize takes HU, resizes each plane, applies all three HU windows,
        # then pads and stacks the channels into one 1 × 9 × H × W tensor.
        inputs = [model.resize(triplet_at(j))
                  for j in range(start, min(start + 8, len(keep)))]
        x = torch.cat(inputs).to(model.device)
        with torch.autocast(model.device.type, dtype=torch.bfloat16, enabled=use_bf16):
            batches.append(model(x)["logits"].float().cpu())

slice_logits = torch.cat(batches)  # Row j corresponds to native slice keep[j].
slice_probabilities = slice_logits.sigmoid()
t = 0.25
series_logits = t * (torch.logsumexp(slice_logits / t, dim=0) - math.log(len(keep)))
any_index = model.config.label2id["any"]
print("Series probability of any hemorrhage:", series_logits.sigmoid()[any_index].item())
```

`prepare_series` uses the full native field of view for both the learned head crop and the TotalClassifier brain/skull interval. It returns exclusive upper crop bounds and the retained zero-based indices into your original array. The example forms neighbors within that interval and supplies `None` at its edges. With pre-calibrated HU, resizing occurs after HU conversion. The DICOM path resizes stored pixels before applying the per-instance slope and intercept, so floating-point rounding can produce slightly different scores.

**Windowing happens inside `resize`.** Pass cropped HU planes directly. Each plane is resized bilinearly to a 576-pixel long edge and windowed to three channels in this order: brain (center 40, width 80 HU), subdural (80, 200 HU), and bone (600, 2800 HU). Each window is clipped and scaled to [0, 1]. Channels 0–2 belong to the previous slice, 3–5 to the center, and 6–8 to the next. Padding and missing neighbors are zero in every window. The result is a CPU float32 tensor.

### Resize for one specific student

Use `model.resize(triplet)` for the ensemble. Its forward method supplies each backbone with its training canvas. For an individual student, pass the **same family name** to the resize call and the student lookup. This example runs the MaxxViT student on one retained center using the NumPy example above.

```python
family = "maxxvitv2"  # Also supported: "convnext", "coatnet".
triplet = triplet_at(len(keep) // 2)  # Three cropped HU planes, still unwindowed.
x = model.resize(triplet, backbone=family).to(model.device)  # Windows and pads here.
with torch.inference_mode():
    outputs = model.students[family]({"x": x}, return_segmentation=True)
slice_probabilities = outputs["logits"].sigmoid()              # 1 × 6
decoder_probabilities = outputs["segmentation_logits"].sigmoid()  # 1 × 1 × H × W
```

| Resize call | Where to pass the tensor | Canvas height × width |
|---|---|---|
| `model.resize(triplet)` | `model(x)` | Tight stride-16 rectangle. The ensemble handles MaxxViT padding internally. |
| `model.resize(triplet, backbone="convnext")` | `model.students["convnext"]({"x": x})` | Tight stride-16 rectangle |
| `model.resize(triplet, backbone="coatnet")` | `model.students["coatnet"]({"x": x})` | Tight stride-16 rectangle |
| `model.resize(triplet, backbone="maxxvitv2")` | `model.students["maxxvitv2"]({"x": x})` | 576 × 480 for resized widths up to 480 pixels, otherwise 576 × 576 |

### Load one student for fine-tuning

You can also load just one joint encoder–decoder shard. With an already-cropped HU triplet, the class-level `resize` method works without loading the ensemble or cropper.

```python
from transformers.dynamic_module_utils import get_class_from_dynamic_module

cls = get_class_from_dynamic_module("modeling.CroppedICHModel", repo, revision=revision)
family = "convnext"
student = cls.load_student(repo, family, revision=revision).train()
x = cls.resize(triplet, backbone=family)  # Cropped HU → windowed, student-sized tensor.
outputs = student({"x": x}, return_segmentation=True)
```

All student parameters are trainable. Use a fresh optimizer and the six multilabel targets for classification fine-tuning. The full series metrics below apply to the three-member ensemble.

## How the components work together

Start with the complete native axial series, DICOM geometry, and the rescale slope and intercept for each plane. Two preprocessing models have distinct roles.

1. **Select the anatomy interval with TotalClassifier.** In inferior-to-superior order, start at the first slice with **brain score ≥ 0.22** and end at the last slice meeting that threshold. Extend the superior boundary to the last slice with **skull score ≥ 0.40** if it lies farther superior. Keep **every intervening slice**, including slices below both thresholds. If there is no qualifying brain slice, keep the whole series. This rule determined which slice centers and neighbors were available for classification and which slices contributed to series pooling. [Pinned TotalClassifier](https://huggingface.co/ianpan/total-classifier/tree/7c00963bf5d7a5d290f150862689e2e6c6b83e98) · [Data QC and local reconstruction](https://github.com/i-pan/ct-head-hemorrhage-detection/blob/2c3f64a9f50e91cc933460683762a5a8157a0cc7/docs/ICH_CROP576.md#dataset-qc)
2. **Predict one head crop from the complete series.** The fold-0 MobileNetV3-Small cropper predicts boxes on up to 64 evenly spaced native planes. Their union defines one fixed field of view for the series. For mixed matrix sizes, map the normalized union onto each native grid, rounding lower bounds down and upper bounds up. The cropper was trained on undilated per-slice body-mask boxes. Training images used patient-held-out crop predictions. Fixed validation and test used the same fold-0 final cropper designated for deployment. [Crop export](REPRODUCTION.md)
3. **Form a three-slice input for each retained center.** Use the previous, center and following native slices in the same acquisition stack. Apply the series crop, resize each plane bilinearly to a **576-pixel long edge**, and preserve its aspect ratio. Use three HU windows per slice in brain, subdural and bone order (center/width of 40/80, 80/200 and 600/2800). Missing neighbors and canvas padding are zero in all windowed channels. Each input has nine channels. [Input preparation](REPRODUCTION.md)

| Final ensemble member | Inference canvas, height × width |
|---|---|
| ConvNeXt-Tiny | Smallest rectangle with both dimensions divisible by 16 that contains the triplet |
| CoAtNet-0 | Same stride-16 rectangle |
| MaxxViT-V2 Nano | Smallest fitting canvas from 576 × 480 and 576 × 576 |

**Classification outputs.** Each member takes the spatial maximum of each of its six logit maps. Average those slice logits across the three members, then apply sigmoid for slice probabilities. For a series of `N` retained centers, pool the mean logits `z` independently for each class as `T × (logsumexp(z / T) − log(N))`, with **T = 0.25**, then apply sigmoid. Output order is epidural, intraparenchymal, intraventricular, subarachnoid, subdural and any hemorrhage. Multiple labels can be positive. [Rectangular prediction](REPRODUCTION.md) · [Series scoring](REPRODUCTION.md)

**Localization outputs.** Each student's decoder predicts an any-hemorrhage probability map for the center slice. Its classification head also emits a coarse any-hemorrhage logit map. For overlays, remove the member-specific padding and map the result back through the crop to the native center plane before combining members. Only classification has a full-ensemble evaluation here. Individual decoder evaluations on BHSD reuse the teacher donor cohort. [Native-coordinate decoder evaluation](REPRODUCTION.md)

## Performance and limitations

Both ensembles were scored on the same **1,410 test series from 981 patients**, disjoint from the BHSD teacher patients of both pipelines. There were 623 positive and 787 negative series. The reference was the original binary RSNA labeling. Rectangular results were regenerated with the inference canvases above. The primary analysis included all anatomy-eligible stacks, restoring 80 slices across five test series where training curation would use hemorrhage labels to choose a stack.

| Series any-hemorrhage endpoint | Cropped 576 | Published `-alt` |
|---|---:|---:|
| AUROC | 0.981597 | 0.981499 |
| Brier score | 0.047046 | 0.048828 |
| Log loss | 0.168904 | 0.174175 |
| Sensitivity at 0.5 | 0.950241 | 0.951846 |
| Specificity at 0.5 | 0.927573 | 0.918679 |

At 0.5, the cropped ensemble detected 592 of 623 positive series and flagged 57 of 787 negative series. The paired AUROC difference was +0.000098 (95% patient-bootstrap interval −0.001455 to +0.001730). Brier score and log loss were numerically lower, with paired intervals also spanning zero. This previously evaluated RSNA test cohort provides a retrospective comparison. External-site performance, clinical utility and inference speedup remain unmeasured. [Aggregate evaluation and prediction hashes](evaluation.json)

### Subtype evaluation

The cropped ensemble evaluated 46,259 retained slices. The published `-alt` pipeline evaluated 48,972 slices in these same series. Both used the same pooling temperature for every class. The table reports the cropped ensemble.

| Label | Positive slices | Positive series | Slice AUROC | Series AUROC | Series Brier | Series log loss |
|---|---:|---:|---:|---:|---:|---:|
| Epidural | 254 | 25 | 0.959916 | 0.936462 | 0.015982 | 0.061001 |
| Intraparenchymal | 2,692 | 393 | 0.987613 | 0.974104 | 0.050589 | 0.180168 |
| Intraventricular | 2,066 | 295 | 0.993094 | 0.986979 | 0.031677 | 0.117573 |
| Subarachnoid | 2,534 | 280 | 0.967539 | 0.952721 | 0.064420 | 0.216777 |
| Subdural | 3,295 | 261 | 0.967208 | 0.955447 | 0.061272 | 0.200483 |
| Any hemorrhage | 7,582 | 623 | 0.979588 | 0.981597 | 0.047046 | 0.168904 |

Epidural hemorrhage had only 25 positive series. In the 64 series with hemorrhage on at most 10% of retained slices, both ensembles detected 54 (84.4%) at their respective thresholds selected for at least 95% specificity on matched validation. Slice burden is a proxy for bleed size.

## Training procedure

1. **Slice classifiers.** Train one stride-16 spatial-logit classifier per family on V7. One epoch samples one center per series. For a positive series containing both labels, choose its positive or negative bin with equal probability and exhaust each shuffled bin before reusing its slices.
2. **BHSD segmentation teachers.** Initialize each U-Net encoder from its family's final classifier. Train five folds per family for 25 passes through positive slices, using BCE plus batch Dice and a tenfold lower encoder learning rate. Align BHSD masks to the matched RSNA planes and apply the corresponding crop. Excluding nine BHSD patients overlapping V7 validation or test left 182 donor patients and 2,254 mask-positive slices.
3. **Soft segmentation targets.** Average sigmoid masks from all 15 final teachers on the 90,775 training slices with original positive any-hemorrhage labels. Assign a zero mask to original negatives.
4. **Joint students.** Train three new students from ImageNet initialization, with all encoder and decoder parameters trainable. Each uses six-label BCE (any-hemorrhage weight 2), plus 0.5 × (decoder weighted BCE + batch Dice on positive slices) and 0.5 × spatial-map weighted BCE. Coarse targets use max pooling. Auxiliary BCE weights are 1 for pixels in the 0–100 HU range or within a three-pixel dilation of teacher probabilities ≥ 0.07, and 0.25 elsewhere. Spatial augmentations transform targets and images together.

Each student used two GPUs, 32 samples per GPU, BF16, seed 88, and 50 sampled epochs. There were 297 optimizer steps per epoch and 14,850 total. AdamW used weight decay 0.01 and a 742-step warmup to 0.0003 followed by cosine decay to 0.000001. The released-state selection is the raw final checkpoint. For fine-tuning, start from the joint student architecture and its corresponding loss configuration. [Training reproduction](REPRODUCTION.md) · [Student configs and launch sequence](REPRODUCTION.md)

## Dataset curation

For cropper training, 17,844 of 19,102 candidate series passed mask and image QC. The 1,258 exclusions covered shoulder inclusion, invalid HU, missing mask frames and incompatible grids. These decisions applied only to fitting the cropper. [Data QC and local reconstruction](https://github.com/i-pan/ct-head-hemorrhage-detection/blob/2c3f64a9f50e91cc933460683762a5a8157a0cc7/docs/ICH_CROP576.md#dataset-qc)

The V7 classifier split descends from the original RSNA labels. We separated interleaved acquisitions, rebuilt same-stack neighbors, removed one copy from each of 125 whole-series duplicate pairs and a further training copy overlapping validation, removed four blank planes, and kept one copy of each of three remaining within-series repeats. The linked snapshots record the affected rows, original values, reasons and rebuild procedures. [Versioned curation history](https://github.com/i-pan/ct-head-hemorrhage-detection/blob/2c3f64a9f50e91cc933460683762a5a8157a0cc7/docs/ICH_CROP576.md#dataset-qc)

The TotalClassifier brain/skull interval removed **33,722 training, 1,853 validation and 2,850 test slices** from the parent curated split. These included 65, 3 and 18 originally hemorrhage-positive slices, respectively. Every series retained its original six series-level label maxima. The resulting training split contained 622,820 slices across 18,976 series. These exclusion counts describe the curation step before selection of the teacher-disjoint reporting cohort. [Data QC and local reconstruction](https://github.com/i-pan/ct-head-hemorrhage-detection/blob/2c3f64a9f50e91cc933460683762a5a8157a0cc7/docs/ICH_CROP576.md#dataset-qc)

On training slices, conflicting labels from exact duplicates or aligned 2026 intraparenchymal/intraventricular blood masks received a target of 0.5. Perihematomal edema was ignored. Empty blood masks supplied no negative any-hemorrhage vote when RSNA annotated extra-axial hemorrhage. Reconciliation changed at least one target on 1,202 training slices, including 518 any-hemorrhage targets. Sampling and evaluation used the original binary RSNA labels. [Data QC and local reconstruction](https://github.com/i-pan/ct-head-hemorrhage-detection/blob/2c3f64a9f50e91cc933460683762a5a8157a0cc7/docs/ICH_CROP576.md#dataset-qc)

## Runtime verification

A fresh Python 3.12 environment loaded all 1,036 state tensors through Transformers. The public resize method matched a pixel-level reference on five crop shapes across the ensemble and each backbone, including widths of 480 and 481 pixels. On three complete DICOM series, the Hub-format model matched the verified local runtime on all 101 retained slice predictions, all 18 series probabilities, and all 69 requested pairs of native overlays. The cases covered both MaxxViT canvases and an interleaved acquisition. On two single-stack series (65 retained slices), the NumPy example recovered the same crop boxes and native indices. Across the six classes, the largest absolute series probability difference from the native DICOM path was 0.00106. All three individual-student resize examples ran on both series. These checks used an RTX A6000. The cohort performance tables come from the full research evaluation. [Verification record](verification.json)

## Provenance and licensing

The release manifest records the final training checkpoints and model lineage. The inventory lists the byte size and SHA-256 of every other payload file. The weight license is Apache-2.0. Project code is MIT. See the notices for upstream attribution and the distinct terms covering the RSNA and BHSD data. [Release manifest](release.json) · [File inventory](inventory.json) · [Notices](NOTICE.md)
