# Reproduce the rectangular Crop576 hemorrhage ensemble

The trained release includes a series cropper and the final joint classification and segmentation students. To predict on DICOM, follow the Hugging Face model card. To retrain, run the commands below from a fresh checkout of this repository with two BF16-capable GPUs. [Hugging Face model](https://huggingface.co/ianpan/ct-head-hemorrhage-detection-crop576)

## Prepare the inputs

Download the original 16-bit RSNA PNG archive, slice labels and rescale values, and the BHSD labeled NIfTI archive. Follow the access terms of each source. Extract the RSNA archive with its original image paths. The HF model download provides the versioned curation ledgers and three compact tables in `reproduction/`. They record the pre-curation splits and out-of-fold crop coordinates, BHSD plane matches and orientation, and anatomy-eligible centers restored for evaluation. These tables let you use the same coordinates without training the five historical croppers. No source CT pixels are distributed with the model. [Prepared RSNA images](https://huggingface.co/datasets/ianpan/rsna-intracranial-hemorrhage-16bit-png) · [BHSD](https://huggingface.co/datasets/Wendy-Fly/BHSD)

Set the first three paths to your downloads. Use fresh output directories.

```bash
export ICH_RSNA_ROOT=/data/rsna16
export BHSD_SOURCE=/data/bhsd/label_192
export CROP576_RELEASE=/data/ct-head-hemorrhage-detection-crop576

uv sync --group train --group medical
.venv/bin/python scripts/prepare_bhsd_inputs.py --source "$BHSD_SOURCE" --output data/bhsd_source
.venv/bin/python scripts/prepare_bhsd_segmentation.py --bhsd-root "$PWD/data/bhsd_source" --output-dir "$PWD/data/bhsd"
.venv/bin/python scripts/prepare_ich_rect_replay.py --release "$CROP576_RELEASE" --labels "$ICH_RSNA_ROOT/slice_labels.csv" --output data/crop576
export ICH_SPLITS="$PWD/data/crop576/rsna_ich_fixed_val_v7.csv"
export ICH_HEAD_CROP_MANIFEST="$PWD/data/crop576/rsna_ich_head_crop_oof.parquet"
export ICH_BHSD_MANIFEST="$PWD/data/bhsd/bhsd_segmentation_slices.csv"
export ICH_BHSD_PLANES="$CROP576_RELEASE/reproduction/bhsd_planes.parquet"
```

The fixed V7 manifest has 709,361 rows, including the excluded BHSD partition. It preserves the six original binary targets for sampling and evaluation. Only training loss uses the reconciled targets. Crops cover all 752,802 original slices so that BHSD donors and restored held-out centers have coordinates. The cropper fits one fixed box per series. Training series use patient-held-out predictions, while validation and test use the deployed fold-0 cropper.

## Train the classifiers, teachers and joint students

Each stage-one classifier uses three native HU-windowed slices with a 576-pixel long edge. ConvNeXt-Tiny and CoAtNet-0 use rectangular canvases. MaxxViT-V2 Nano uses 576 × 480 or 576 × 576. One epoch samples one center per series. Each positive series has independent positive and negative sampling bins. Run each classifier with both GPUs.

```bash
for cfg in rsna_ich_convnext_tiny_s16_head_crop576_rect rsna_ich_coatnet0_s16_head_crop576_rect rsna_ich_maxxvitv2_nano_s16_head_crop576_dual; do
  .venv/bin/python scripts/run_ich_series_sampling_experiments.py --config "$cfg" --epochs 50 --validation-every 5 --tag reproduce_rect576_v7
done
.venv/bin/python -c 'from skp.toolbox.ich_rect_teachers import prepare; prepare()'
.venv/bin/python scripts/export_ich_rect_teacher_masks.py prepare
for family in convnext coatnet maxxvitv2; do
  for fold in 0 1 2 3 4; do
    .venv/bin/torchrun --standalone --nproc-per-node=2 scripts/train_ich_rect_teacher.py "$family" "$fold"
  done
done
bash scripts/run_ich_rect_pseudolabels.sh
bash scripts/run_ich_rect_students.sh
```

Each teacher starts from its family's final stage-one encoder. The teacher manifest drops BHSD patients overlapping held-out RSNA patients. Each of the 15 teachers trains for 25 positive passes. The mean of their final sigmoid masks supplies soft targets for 90,775 training slices with an original positive RSNA label. The three joint students start from ImageNet weights and use the rectangular classifier recipe. The decoder and spatial-map losses each have coefficient 0.5. The weight outside the HU/teacher union is 0.25. Dice uses positive slices only. The release selects raw epoch-50 student checkpoints.

## Evaluate classification

Use the complete evaluation manifest for both splits. It retains all anatomy-eligible acquisition stacks, including those removed from training based on their labels. This matters for deployment. Restricting evaluation to the curated training-style stacks changes its denominator.

```bash
manifest="$PWD/data/crop576/rsna_ich_v7_all_centers.csv"
predictions="$PWD/diagnostics/crop576_replay"
for split in val test; do
  .venv/bin/python scripts/predict_ich_rect_ensemble.py "$split" cuda:0 --manifest "$manifest" --output "$predictions"
done
.venv/bin/python scripts/score_ich_rect_replay.py --predictions "$predictions" --manifest "$manifest" --bhsd-manifest "$ICH_BHSD_MANIFEST" --output "$predictions/metrics.json"
```

The scorer joins patients, series and slices against the full manifest, excludes every BHSD patient to match the published comparison cohort, and averages the three raw logits per slice. Each class uses normalized log-sum-exp over slices at T = 0.25, followed by sigmoid. It reports series and slice AUROC, Brier score, log loss and calibration error for all six labels. The any-hemorrhage operating threshold is set on validation and carried into test. The original held-out run had 1,410 series from 981 patients after exclusions. Student BHSD segmentation results are exploratory because the teachers used the donor cohort.
