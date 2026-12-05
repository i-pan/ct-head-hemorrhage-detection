"""One optimizer step per random batch, with two rectangular forward passes."""

import torch

from skp.tasks.classification import Task as ClassificationTask


class Task(ClassificationTask):
    def training_step(self, batch, batch_idx):
        logits = torch.cat([self.model(group)["logits"] for group in batch])
        targets = torch.cat([group["y"] for group in batch])
        losses = self.model.criterion({"logits": logits}, {"y": targets})
        for name, value in losses.items():
            self.log(name, value, prog_bar=name == "loss", batch_size=len(targets))
        return losses["loss"]
