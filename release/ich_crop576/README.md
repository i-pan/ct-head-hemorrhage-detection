# Crop576 CT head hemorrhage ensemble

The public inference interface is a Hugging Face Transformers model with four weight shards. It loads the series head cropper, three final joint classification and segmentation students, and a pinned TotalClassifier dependency for brain/skull filtering. [Hugging Face model](https://huggingface.co/ianpan/ct-head-hemorrhage-detection-crop576) · [Training and evaluation reproduction](../../docs/ICH_CROP576.md)

The Hugging Face model card includes examples for a DICOM directory, a NumPy HU volume from a custom reader, and individual students. Relative links in the card resolve within the model snapshot. [Model card source](hf/README.md)

For release maintainers, `prepare_runtime.py` extracts the four hash-verified final checkpoints. `prepare_hf.py` builds the Transformers snapshot from those weights, and `verify_hf.py` checks it against reference DICOM predictions. The runtime wheel is for internal parity checks. End users can load the Hugging Face snapshot directly.
