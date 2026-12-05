# Data changes applied to this ensemble

The classifier cropper, stage-one encoders, BHSD teachers, joint students and published evaluation use different parts of the history. Every version directory contains its frozen ledger and SHA-256 inventory. Study and slice keys in these ledgers refer to the de-identified research datasets.

| Stage | Data decisions |
|---|---|
| Cropper | Fit five patient folds using undilated per-slice body-box targets. Crop-target quality exclusions applied only during cropper fitting. [V1 exclusions](dataset-curation/v1/crop_training_exclusions.csv) |
| Native classifier context | Separate overlapping acquisitions and rebuild previous/next links within each stack. Training can drop an all-negative overlapping stack alongside a positive stack. [V2 stack decisions](dataset-curation/v2/README.md) |
| Classifier split | Keep one copy of each completely duplicate series and remove the additional training copy that overlaps validation. [V3](dataset-curation/v3/README.md) · [V4](dataset-curation/v4/README.md) |
| Centers and neighbors | Remove four blank planes and one copy of each of three remaining within-series repeats. [V5](dataset-curation/v5/README.md) · [V6](dataset-curation/v6/README.md) |
| Training and anatomy | V7 applies the TotalClassifier brain ≥ 0.22 / superior skull ≥ 0.40 interval to centers and neighbors. Reconciled soft targets affect training loss. Sampling keeps original RSNA binary labels. [V7 thresholds, counts and label ledger](dataset-curation/v7/README.md) · [2026 mask alignment](dataset-curation/rsna2026_alignment.md) |
| Teachers and students | BHSD donor fitting excluded the nine patients overlapping V7 validation or test. The 15 final teachers supplied soft masks to the three students. [Training procedure](REPRODUCTION.md) |
| Reported test results | Include every anatomy-eligible stack, retain original RSNA targets, and restrict the comparison to 1,410 series disjoint from both teacher cohorts. [Evaluation and manifest hashes](evaluation.json) |

The 2026 masks supplied votes for intraparenchymal and intraventricular blood. Perihematomal edema was ignored. A training slice with a source disagreement received a target of 0.5 for that class. All retained series preserved the maxima of their original six binary labels after the anatomy exclusions.
