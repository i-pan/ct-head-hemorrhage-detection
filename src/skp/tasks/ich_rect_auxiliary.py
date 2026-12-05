"""Joint classification/segmentation loss over one randomly sampled rank batch."""

import torch
from skp.models.classification.ich_auxiliary import (
    auxiliary_sums,
    reduce_auxiliary_sums,
)
from skp.tasks.classification import Task as ClassificationTask


class Task(ClassificationTask):
    def training_step(self, batch, batch_idx):
        logits, targets, terms = [], [], []
        k = self.model.any_index
        for group in batch:
            out = self.model(group, return_features=True, return_segmentation=True)
            terms.append(
                auxiliary_sums(
                    out["segmentation_logits"],
                    out["logit_map"][:, k : k + 1],
                    group["segmentation_target"],
                    group["auxiliary_roi"],
                    group["positive_slice"],
                    self.cfg.auxiliary_outside_roi_weight,
                )
            )
            logits.append(out["logits"])
            targets.append(group["y"])
        targets = torch.cat(targets)
        cls_losses = self.model.criterion(
            {"logits": torch.cat(logits)}, {"y": targets}
        )
        classification = cls_losses["loss"]
        bce, dice, spatial = reduce_auxiliary_sums(torch.stack(terms).sum(0))
        loss = (
            classification
            + self.cfg.segmentation_loss_weight * (bce + dice)
            + self.cfg.spatial_loss_weight * spatial
        )
        metrics = dict(cls_losses)
        metrics.update(
            loss=loss,
            classification_loss=classification,
            segmentation_bce_loss=bce,
            segmentation_dice_loss=dice,
            spatial_loss=spatial,
        )
        for k, v in metrics.items():
            self.log(k, v, prog_bar=k == "loss", batch_size=len(targets))
        return loss
