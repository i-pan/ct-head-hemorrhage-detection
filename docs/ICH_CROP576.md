# Reproduce the rectangular Crop576 hemorrhage ensemble

The trained release includes a series cropper and the final joint classification and segmentation students. To predict on DICOM, follow the Hugging Face model card. To retrain, run the commands below from a fresh checkout of this repository with two BF16-capable GPUs. [Hugging Face model](https://huggingface.co/ianpan/ct-head-hemorrhage-detection-crop576)

## Prepare the inputs

Obtain the 2019 RSNA training DICOMs, the corresponding 16-bit PNG export with `slice_labels.csv` and `rescale_values.csv`, the 192 labeled BHSD CT/mask pairs, and the 2026 RSNA segmentation release. For the last source, use the directory containing `ID_mapping.csv`, `volumes/` and `masks/`. The DICOM reader accepts both the original flat training directory and a patient/study/series tree. [RSNA 2019](https://www.kaggle.com/competitions/rsna-intracranial-hemorrhage-detection/data) · [Prepared PNGs](https://huggingface.co/datasets/ianpan/rsna-intracranial-hemorrhage-16bit-png) · [BHSD](https://huggingface.co/datasets/Wendy-Fly/BHSD) · [RSNA 2026 access](https://doi.org/10.1148/dataset.msich.2026)

From the repository root, set the source paths for your machine and use a fresh output directory. For a retry with the same inputs, rerun the preparation command to reuse its completed local Parquet stages. Use a new directory if any source or revision changes. This pass reads every native slice, runs TotalClassifier on all series, and runs the corresponding cropper for each patient. It requires a CUDA GPU with BF16 support.

```bash
export ICH_RSNA_ROOT=/data/rsna16
export RSNA_DICOMS=/data/rsna2019/stage_2_train
export BHSD_SOURCE=/data/bhsd/label_192
export RSNA_2026=/data/rsna2026/intracerebral-hemorrhage-multiclass-segmentation

uv sync --group train --group medical
uv pip install --python .venv/bin/python "transformers==4.57.6" pyarrow
export CROP576_RELEASE="$(.venv/bin/python -c 'from huggingface_hub import snapshot_download; print(snapshot_download("ianpan/ct-head-hemorrhage-detection-crop576", revision="c2bfd98b262c6894af4c37b076641af3901746c6"))')"
.venv/bin/python scripts/prepare_bhsd_inputs.py --source "$BHSD_SOURCE" --output data/bhsd_source
.venv/bin/python scripts/prepare_bhsd_segmentation.py --bhsd-root "$PWD/data/bhsd_source" --output-dir "$PWD/data/bhsd"
export ICH_BHSD_MANIFEST="$PWD/data/bhsd/bhsd_segmentation_slices.csv"
.venv/bin/python scripts/prepare_crop576_sources.py --png "$ICH_RSNA_ROOT" --dicoms "$RSNA_DICOMS" --masks "$RSNA_2026" --bhsd "$PWD/data/bhsd_source/label_192" --bhsd-manifest "$ICH_BHSD_MANIFEST" --release "$CROP576_RELEASE" --output data/crop576
export ICH_SPLITS="$PWD/data/crop576/rsna_ich_fixed_val_v7.csv"
export ICH_HEAD_CROP_MANIFEST="$PWD/data/crop576/rsna_ich_head_crop_oof.parquet"
export ICH_BHSD_PLANES="$PWD/data/crop576/bhsd_planes.parquet"
.venv/bin/python scripts/verify_crop576_manifests.py data/crop576
```

The preparation reconstructs the original patient assignments, interleaved stack decisions, exact-HU duplicate groups, and anatomy-filtered centers. It matches BHSD by native HU and orientation and projects the 2026 categorical masks to native slice geometry. The resulting reconciliation file records the original labels, alternate evidence and training targets. The historical reference is 1,202 changed training slices, 6,404 BHSD plane matches, and 46,259 matched teacher-disjoint test slices after scoring. Crop coordinates are regenerated from the frozen fold-specific models. The verifier compares normalized row-content digests with the historical assignments, targets, donor matches, and crop coordinates. Differences in GPU kernels or batch composition can change rounding at a crop edge. It reports each comparison separately.

Against the historical run, the reconstruction matched all 709,361 V7 rows and six training targets, all 80,567 held-out centers, and all 6,404 BHSD correspondences. The mask alignment rerun from the 2026 source matched all 12,167 retained records. These checks used the archived native header and anatomy evidence for the full cohort. Independent DICOM, PNG and anatomy inference matched on 181 planes across five series. In a separate 128-series held-out sample, 116 regenerated crop boxes were identical, ten differed by one native pixel on the most displaced edge, and two differed by two pixels. The crop digest checks exact coordinates and will flag these differences. With the historical crop coordinates, the HF weights reproduced all three students’ logits exactly on a 59-slice test.

The fixed V7 manifest has 709,361 rows, including the excluded BHSD partition. It preserves the six original binary targets for sampling and evaluation. Only training loss uses the reconciled targets. Crops cover all 752,802 original slices so that BHSD donors and restored held-out centers have coordinates. The cropper fits one fixed box per series. Training series use patient-held-out predictions, while validation and test use the deployed fold-0 cropper.

## Dataset QC

| Stage | Data decisions |
|---|---|
| Cropper | Fit five patient folds using undilated per-slice body-box targets. Crop-target quality exclusions applied only during cropper fitting. |
| Native classifier context | Separate overlapping acquisitions and rebuild previous/next links within each stack. Training can drop an all-negative overlapping stack alongside a positive stack. |
| Classifier split | Keep one copy of each completely duplicate series and remove the additional training copy that overlaps validation. |
| Centers and neighbors | Remove four blank planes and one copy of each of three remaining within-series repeats. |
| Training and anatomy | V7 applies the TotalClassifier brain ≥ 0.22 / superior skull ≥ 0.40 interval to centers and neighbors. Reconciled soft targets affect training loss. Sampling keeps original RSNA binary labels. |
| Teachers and students | BHSD donor fitting excluded the nine patients overlapping V7 validation or test. The 15 final teachers supplied soft masks to the three students. [Training procedure](#train-the-classifiers-teachers-and-joint-students) |
| Reported test results | Include every anatomy-eligible stack, retain original RSNA targets, and restrict the comparison to 1,410 series disjoint from both teacher cohorts. [Evaluation and manifest hashes](../release/ich_crop576/evaluation.json) |

The 2026 masks supplied votes for intraparenchymal and intraventricular blood. Perihematomal edema was ignored. A training slice with a source disagreement received a target of 0.5 for that class. All retained series preserved the maxima of their original six binary labels after the anatomy exclusions.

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

To reproduce the published metrics directly, run the following after input preparation. The command loads the three published students from the HF snapshot. To evaluate your own retrained students, omit `--release "$CROP576_RELEASE"`. Use the complete evaluation manifest for both splits. It retains all anatomy-eligible acquisition stacks, including those removed from training based on their labels. This matters for deployment. Restricting evaluation to the curated training-style stacks changes its denominator.

```bash
manifest="$PWD/data/crop576/rsna_ich_v7_all_centers.csv"
predictions="$PWD/diagnostics/crop576_replay"
for split in val test; do
  .venv/bin/python scripts/predict_ich_rect_ensemble.py "$split" cuda:0 --release "$CROP576_RELEASE" --manifest "$manifest" --output "$predictions"
done
.venv/bin/python scripts/score_ich_rect_replay.py --predictions "$predictions" --manifest "$manifest" --bhsd-manifest "$ICH_BHSD_MANIFEST" --output "$predictions/metrics.json"
```

The scorer joins patients, series and slices against the full manifest, excludes every BHSD patient to match the published comparison cohort, and averages the three raw logits per slice. Each class uses normalized log-sum-exp over slices at T = 0.25, followed by sigmoid. It reports series and slice AUROC, Brier score, log loss and calibration error for all six labels. The any-hemorrhage operating threshold is set on validation and carried into test. The original held-out run had 1,410 series from 981 patients after exclusions. Student BHSD segmentation results are exploratory because the teachers used the donor cohort.
