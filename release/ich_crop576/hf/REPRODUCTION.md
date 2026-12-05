# Reproducing the cropped 576 ensemble

For pretrained prediction, follow the model card in this download. For training or independent evaluation, use the ICH repository at the linked revision. It includes the environment setup, manifest replay, all three classifier and student configs, the 15-teacher protocol, and the standalone scorer. [Model card](README.md) · [Training and evaluation guide](https://github.com/i-pan/ct-head-hemorrhage-detection/blob/ef1738b340fd69674159c6b9f6b92241ddbc1fd5/docs/ICH_CROP576.md)

The training guide reads `dataset-curation/` and `reproduction/` from this HF download. The three small Parquet files supply the original split and crop geometry, the BHSD-to-RSNA slice and orientation mapping, and the extra held-out centers used for evaluation. You supply the RSNA images and original label CSV and the BHSD labeled volumes. [Dataset decisions](DATA_QC.md) · [Evaluation record](evaluation.json)

The December 3 run uses the epoch-50 rectangular ConvNeXt-Tiny, CoAtNet-0 and
dual-canvas MaxxViT-V2 Nano classifiers. All three retain the existing OOF
series head crops, native three-slice context and three HU windows. ConvNeXt
and CoAtNet use stride-16 rectangular canvases, including random padding during
training. MaxxViT uses 576×480 or 576×576. The long edge is 576 in each case.

The teacher donor manifest joins each BHSD mask plane to its unique, exact-HU
RSNA PNG match. It uses the recorded horizontal flip before applying the OOF
series crop and takes neighbors in RSNA slice order. All 6,404 BHSD planes
matched. Nine BHSD patients (354 planes, including 114 mask-positive) share
patient IDs with V7 validation or test. Excluding them from the teacher donor
pool leaves 182 patients, 6,050 slices and 2,254 mask-positive slices. The V7
classifier splits and targets stay fixed. The exact exclusions are recorded in
`experiments/ich_rect576_v7_alt/excluded_teacher_slices.csv`.

Each family initializes its U-Net encoder from the corresponding final classifier.
Each of five original BHSD folds runs 25 positive passes, with global batch 32
across two GPUs. Each positive occurs once per pass. BCE and Dice sums span the
whole batch. Encoder and decoder learning rates peak at 0.00003 and 0.0003
after 5% warmup and decay by cosine. Validation projects predictions back into
native RSNA coordinates and measures Dice against the whole mask, including any
portion outside the crop. Best and latest checkpoints and native validation
predictions are saved. Rank 0 predictions correspond to even validation manifest
rows and rank 1 predictions to odd rows.

The export uses the mean sigmoid mask from all 15 final teachers for every one
of the 90,775 V7 training slices with original positive any-hemorrhage labels.
For inference each teacher uses its smallest supported canvas. Predictions are
placed on the common centered crop grid, then stored as one float16 mask per
slice in 256-slice shards. Positions outside the triplet crop are zero.

The three joint students start from ImageNet weights. Each uses the corresponding
stage-one geometry and 50-epoch V7 classifier recipe. Classification uses the
reconciled training targets. The original binary any label controls positive-only
Dice and pseudolabel eligibility. Decoder and spatial any-map losses both have
coefficient 0.5, with weight 0.25 outside the HU/teacher union. Each student
uses both GPUs. Its rectangular microbatches contribute to one classification
loss and one set of auxiliary loss sums per rank and optimizer step. Fixed
classification validation retains the stage-one square evaluation geometry.

Fold results,
source checkpoint metadata, and the mask manifest live under
`experiments/ich_rect576_v7_alt`. The students use the normal series-sampling
runner and its best and final validation exports.

After student training, the final checkpoint of each student is scored on all
6,050 retained BHSD donor slices. The exploratory report includes positive-slice
Dice, whole-volume Dice, oracle-negative-gated volume Dice, and spatial-map
pointing. Native masks define the denominators. Canvas dimensions and the inverse
crop geometry accompany the saved maps so each peak can be traced to native pixels.
