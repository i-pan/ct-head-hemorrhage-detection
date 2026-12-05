"""Train one patient-held-out BHSD teacher on both GPUs, 32 slices per update."""

import argparse
import json
import math
import os
import random
import shutil
import time

import cv2
import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.nn.functional import all_reduce
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from skp.datasets.rsna_ich_head_crop_rect import collate_groups
from skp.toolbox.bhsd_convnext import (
    THRESHOLDS,
    learning_rates,
    loss_parts,
    summarize_counts,
)
from skp.toolbox.ich_rect_teachers import (
    CONFIGS,
    WORK,
    Teacher,
    TeacherData,
    config,
    json_write,
)


class Batches:
    def __init__(self, n, rank):
        self.n, self.rank, self.epoch = n, rank, 0

    def __len__(self):
        return math.ceil(self.n / 32)

    def __iter__(self):
        parts = np.array_split(
            np.random.default_rng(88 + self.epoch).permutation(self.n),
            np.arange(32, self.n, 32),
        )
        # Ensure both ranks get examples even if only one slice would remain.
        if len(parts[-1]) == 1:
            parts[-1] = np.r_[parts[-2][-1], parts[-1]]
            parts[-2] = parts[-2][:-1]
        for batch in parts:
            yield np.array_split(batch, 2)[self.rank].tolist()


def worker_init(i):
    cv2.setNumThreads(0)
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)
    transforms = torch.utils.data.get_worker_info().dataset.transforms
    if transforms is not None:
        transforms.set_random_seed(seed)


@torch.inference_mode()
def validate(model, data, loader, ids, out, rank):
    for buf in model.buffers():
        dist.broadcast(buf, src=0)
    model.eval()
    counts = np.zeros((len(data), len(THRESHOLDS), 3), np.float64)
    losses = np.zeros(3)
    native_preds = np.lib.format.open_memmap(
        out / f"pending-r{rank}.npy",
        mode="w+",
        dtype=np.float16,
        shape=(len(ids), 512, 512),
    )
    for groups in loader:
        for g in groups:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(g["x"].cuda(non_blocking=True))
            parts = loss_parts(logits, g["target"].cuda(non_blocking=True))
            losses += np.array([v.item() for v in parts]) * len(logits)
            preds = logits.float().sigmoid()[:, 0].cpu().numpy()
            for i, geom, p in zip(g["index"].tolist(), g["geometry"].tolist(), preds):
                y, x, h, w, b, a, d, c = geom
                native = np.zeros((512, 512), np.float32)
                native[b:d, a:c] = cv2.resize(
                    p[y : y + h, x : x + w],
                    (c - a, d - b),
                    interpolation=cv2.INTER_LINEAR,
                )
                native_preds[i // 2] = native
                target = data.native_mask(data.df.iloc[i])
                for j, t in enumerate(THRESHOLDS):
                    pred = native >= t
                    counts[i, j] = [(pred & target).sum(), pred.sum(), target.sum()]
    native_preds.flush()
    ct, ls = torch.from_numpy(counts).cuda(), torch.from_numpy(losses).cuda()
    dist.all_reduce(ct)
    dist.all_reduce(ls)
    metrics = summarize_counts(ct.cpu().numpy(), data.df.series_uid.to_numpy())
    metrics.update(
        zip(["val_loss", "val_dice_loss", "val_bce_loss"], (ls / len(data)).tolist())
    )
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("family", choices=CONFIGS)
    ap.add_argument("fold", type=int, choices=range(5))
    args = ap.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    assert dist.get_world_size() == 2
    torch.set_num_threads(3)
    torch.manual_seed(88)
    np.random.seed(88 + rank)
    random.seed(88 + rank)
    cfg = config(args.family)
    cfg.fold = args.fold
    train = TeacherData(cfg, "train")
    val = TeacherData(cfg, "val")
    assert train.df.has_mask.all() and set(train.df.patient_id).isdisjoint(
        val.df.patient_id
    )
    sampler = Batches(len(train), rank)
    ids = list(range(rank, len(val), 2))
    kwargs = dict(
        collate_fn=collate_groups,
        num_workers=2,
        persistent_workers=True,
        pin_memory=True,
        worker_init_fn=worker_init,
        prefetch_factor=1,
        generator=torch.Generator().manual_seed(88 + rank),
    )
    loader = DataLoader(train, batch_sampler=sampler, **kwargs)
    vloader = DataLoader(val, sampler=ids, batch_size=12, **kwargs)
    model = Teacher(args.family, initialize=True).cuda()
    ddp = DDP(model, device_ids=[rank], find_unused_parameters=False)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters()},
            {"params": [*model.decoder.parameters(), *model.head.parameters()]},
        ],
        weight_decay=0.01,
    )
    out = WORK / "teachers" / args.family / f"fold{args.fold}"
    total = len(loader) * 25
    if rank == 0:
        out.mkdir(parents=True, exist_ok=False)
        train.df.to_csv(out / "train_manifest.csv", index=False)
        val.df.to_csv(out / "validation_manifest.csv", index=False)
        json_write(
            out / "config.json",
            dict(
                family=args.family,
                fold=args.fold,
                passes=25,
                steps_per_pass=len(loader),
                total_steps=total,
                warmup_steps=math.ceil(total * 0.05),
                positive_slices=len(train),
                batch_size=32,
                encoder=json.loads((WORK / "classifiers.json").read_text())[
                    args.family
                ],
            ),
        )
    dist.barrier()
    step, best = 0, -1
    start = time.monotonic()
    for epoch in range(1, 26):
        sampler.epoch = epoch - 1
        ddp.train()
        loss_sum = 0.0
        tick = time.monotonic()
        for groups in loader:
            assert len(groups) == 1
            g = groups[0]
            step += 1
            rates = learning_rates(step, total)
            for pg, lr in zip(optimizer.param_groups, rates):
                pg["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = ddp(g["x"].cuda(non_blocking=True)).float()
            target = g["target"].cuda(non_blocking=True).float()
            prob = logits.sigmoid()
            stats = all_reduce(
                torch.stack(
                    [
                        (prob * target).sum(),
                        prob.sum() + target.sum(),
                        F.binary_cross_entropy_with_logits(
                            logits, target, reduction="sum"
                        ),
                        logits.new_tensor(target.numel()),
                    ]
                )
            )
            loss = 1 - (2 * stats[0] + 1e-5) / (stats[1] + 1e-5) + stats[2] / stats[3]
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite teacher loss")
            loss.backward()
            optimizer.step()
            loss_sum += loss.item()
            if rank == 0 and (step == 1 or step % 10 == 0):
                json_write(
                    out / "status.json",
                    dict(
                        status="training",
                        epoch=epoch,
                        step=step,
                        total_steps=total,
                        encoder_lr=rates[0],
                        decoder_lr=rates[1],
                        loss=loss.item(),
                        elapsed_seconds=time.monotonic() - start,
                        gpu_peak_allocated_gib=torch.cuda.max_memory_allocated()
                        / 2**30,
                    ),
                )
        train_seconds = time.monotonic() - tick
        tick = time.monotonic()
        metrics = validate(model, val, vloader, ids, out, rank)
        improved = metrics["positive_slice_dice_05"] > best
        if improved:
            best = metrics["positive_slice_dice_05"]
            shutil.copyfile(out / f"pending-r{rank}.npy", out / f"best-r{rank}.npy")
        (out / f"pending-r{rank}.npy").replace(out / f"latest-r{rank}.npy")
        if rank == 0:
            record = dict(
                epoch=epoch,
                step=step,
                total_steps=total,
                train_loss=loss_sum / len(loader),
                train_seconds=train_seconds,
                validation_seconds=time.monotonic() - tick,
                **metrics,
            )
            with (out / "metrics.jsonl").open("a") as stream:
                stream.write(json.dumps(record) + "\n")
            torch.save(
                dict(
                    model=model.state_dict(),
                    family=args.family,
                    fold=args.fold,
                    epoch=epoch,
                    step=step,
                ),
                out / "pending.pt",
            )
            (out / "pending.pt").replace(out / "latest.pt")
            if improved:
                shutil.copyfile(out / "latest.pt", out / "best.pt")
            json_write(
                out / "status.json",
                dict(status="complete" if step == total else "validated", **record),
            )
            print(json.dumps(record), flush=True)
        dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
