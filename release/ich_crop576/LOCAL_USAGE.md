## Run the ensemble on one CT series

The cropped release folder contains the runtime wheel, `release.json`, and four files under `weights/` (the head cropper and three joint students). Use that folder for `--release`. The command checks each weight's SHA-256 and obtains the pinned TotalClassifier model and its Python implementation from Hugging Face on first use. Subsequent runs can use the local cache with `--offline`. The cropper, thresholds, HU windows and pooling temperature are configured automatically.

In a fresh Python 3.12 environment, install the wheel and run the following. For CUDA, install the matching PyTorch 2.6.0 and torchvision 0.21.0 GPU builds in that environment first. The CLI defaults to CUDA if available and also accepts `--device cpu`.

```bash
RELEASE_DIR=/path/to/cropped-release
python -m pip install "$RELEASE_DIR"/skp_ich_crop576_runtime-*.whl
ich-crop576 --release "$RELEASE_DIR" \
  --series /path/to/one/axial-dicom-series \
  --output ./ich-result --maps
```

Give it one folder containing the original single-frame axial MONOCHROME2 CT instances from **one** SeriesInstanceUID. Include the complete series with its DICOM geometry and HU calibration. Compressed transfer syntaxes require a compatible pydicom pixel decoder in the environment. Use a fresh output directory for each series. The command decodes and orders the slices, runs anatomy selection and cropping on the full series, reconstructs within-stack neighbors, scores every retained center with all three students, and pools the results. Omit `--maps` for classification alone. On smaller GPUs, lower `--batch-size` from its default of 8 to reduce student inference memory.

```python
import json
from pathlib import Path

result_dir = Path("ich-result")
pred = json.loads((result_dir / "predictions.json").read_text())
print(pred["series_classification"]["any"])  # full-series hemorrhage probability
for plane in pred["slices"]:
    if plane["retained"]:
        print(plane["sop_instance_uid"], plane["classification"]["any"])
```

Every native SOP has a row with its brain score, skull score, and retention flag. Retained rows also have six slice probabilities and the series crop on that native grid as `[x0, y0, x1, y1)`. With `--maps`, load `np.load(result_dir / plane["maps"])` for a retained row. Both arrays are aligned to the original SOP's rows and columns. `segmentation` contains ungated mean decoder probabilities (zero outside the crop). `any_logit_map` contains the mean upsampled coarse logits (NaN outside the crop). Use the SOP UID to attach an overlay to its source image.

For multiple series in a Python process, instantiate `CroppedEnsemble` once and call `predict` once per complete series with a separate output directory.

```python
from skp.ich_crop576 import CroppedEnsemble

model = CroppedEnsemble("/path/to/cropped-release", device="cuda:0")
result = model.predict("/path/to/one/axial-dicom-series", "second-result", maps=True)
```
