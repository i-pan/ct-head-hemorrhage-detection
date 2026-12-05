"""Five patient folds, one MobileNetV3 per fold using both GPUs via torchrun."""

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import Dataset, DataLoader, DistributedSampler
from torchvision.ops import generalized_box_iou_loss

from skp.ich_head_crop import (
    BACKBONE,
    build_model,
    corners,
    native_union,
    predict_xywh,
    select_planes,
)


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


class Slices(Dataset):
    def __init__(self, root, rows):
        self.images = np.load(root / "images.npy", mmap_mode="r")
        self.indices = rows.image_index.to_numpy()
        xy = rows[["x0", "y0", "x1", "y1"]].to_numpy(np.float32)
        xy[:, 2:] -= xy[:, :2]
        size = rows[["native_w", "native_h"]].to_numpy(np.float32)
        self.target = xy / np.tile(size, (1, 2))

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        return self.images[self.indices[i], None].copy(), self.target[i]


def loss_for(box, target):
    return F.smooth_l1_loss(box, target) + generalized_box_iou_loss(
        corners(box), corners(target), reduction="mean"
    )


def series_metrics(root, rows, predicted):
    results = []
    for series, group in rows.groupby("series_id", sort=False):
        p = predicted.loc[group.image_index].to_numpy()
        p = p[np.isfinite(p).all(axis=1)]
        assert len(p) == min(64, len(group))
        first = group.iloc[0]
        h, w = int(first.native_h), int(first.native_w)
        x, y, X, Y = native_union(p, (h, w))
        nz = group[group.y1 > group.y0]
        a, b = nz[["x0", "y0"]].min()
        A, B = nz[["x1", "y1"]].max()
        mask = np.unpackbits(
            np.load(root / "unions" / (series + ".npy")), count=h * w
        ).reshape(h, w)
        coverage = mask[y:Y, x:X].sum() / mask.sum()
        inter = max(0, min(A, X) - max(x, a)) * max(0, min(B, Y) - max(y, b))
        area = (X - x) * (Y - y)
        truth_area = (A - a) * (B - b)
        results.append(
            dict(
                series_id=series,
                patient_id=first.patient_id,
                study_id=first.study_id,
                fold=int(first.fold),
                native_w=w,
                native_h=h,
                x0=x,
                y0=y,
                x1=X,
                y1=Y,
                truth_x0=a,
                truth_y0=b,
                truth_x1=A,
                truth_y1=B,
                slices=len(group),
                sampled=len(p),
                coverage=coverage,
                under99=coverage < 0.99,
                iou=inter / (area + truth_area - inter),
                excess=(area - inter) / truth_area,
                crop_fraction=area / (h * w),
            )
        )
    return pd.DataFrame(results)


@torch.inference_mode()
def evaluate(model, loader, sampled, all_rows, root, rank, world):
    model.eval()
    for buf in model.buffers():
        dist.broadcast(buf, src=0)
    outputs = []
    for x, _ in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outputs.append(
                corners(predict_xywh(model, x.cuda(non_blocking=True))).cpu().numpy()
            )
    local = np.concatenate(outputs)
    shards = [None] * world if rank == 0 else None
    dist.gather_object(local, shards, dst=0)
    if rank == 0:
        pts = np.full((len(sampled), 4), np.nan, np.float32)
        for k, arr in enumerate(shards):
            pts[k::world] = arr
        assert np.isfinite(pts).all()
        pred = pd.DataFrame(pts, index=sampled.image_index).reindex(
            all_rows.image_index
        )
        return series_metrics(root, all_rows, pred)


def fit(fold, root, out, rows, rank, world):
    train = rows[(rows.fold != fold) & (rows.y1 > rows.y0)]
    valid = rows[rows.fold == fold]
    assert (
        len(valid) and len(train) and set(train.patient_id).isdisjoint(valid.patient_id)
    )
    sampled = valid.loc[
        np.concatenate(
            [
                g.index.to_numpy()[select_planes(len(g))]
                for _, g in valid.groupby("series_id", sort=False)
            ]
        )
    ]
    dataset = Slices(root, train)
    sampler = DistributedSampler(dataset, num_replicas=world, rank=rank, seed=88)
    options = dict(
        num_workers=3, pin_memory=True, persistent_workers=True, prefetch_factor=2
    )
    loader = DataLoader(dataset, batch_size=256 // world, sampler=sampler, **options)
    val = DataLoader(Slices(root, sampled.iloc[rank::world]), batch_size=256, **options)
    torch.manual_seed(88)
    model = build_model(True).cuda()
    ddp = DistributedDataParallel(model, device_ids=[rank])
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    steps = len(loader) * 6
    warm = int(round(steps * 0.05))

    def factor(step):
        if step < warm:
            return step / max(1, warm)
        alpha = (1 + math.cos(math.pi * (step - warm) / (steps - warm))) * 0.5
        return (1e-6 + alpha * (3e-4 - 1e-6)) / 3e-4

    schedule = torch.optim.lr_scheduler.LambdaLR(opt, factor)
    folder = out / f"fold{fold}"
    if rank == 0:
        folder.mkdir()
        write_json(
            folder / "protocol.json",
            dict(
                backbone=BACKBONE,
                resolution=128,
                global_batch=256,
                world_size=world,
                fold=fold,
                epochs=6,
                train_slices=len(train),
                val_series=valid.series_id.nunique(),
                train_patients=train.patient_id.nunique(),
                val_patients=valid.patient_id.nunique(),
                steps_per_epoch=len(loader),
                steps=steps,
                warmup_steps=warm,
                seed=88,
                target="undilated per-slice native body mask box",
                aggregation="union of up to 64 uniformly sampled predicted boxes per series",
            ),
        )
    prior = None
    for epoch in range(1, 7):
        ddp.train()
        sampler.set_epoch(epoch - 1)
        begin = time.monotonic()
        totals = torch.zeros(2, device=rank)
        for i, (x, y) in enumerate(loader, 1):
            x = x.cuda(non_blocking=True)
            y = y.cuda(non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                box = predict_xywh(ddp, x)
            loss = loss_for(box, y)
            loss.backward()
            opt.step()
            schedule.step()
            totals[0] += loss.detach() * len(y)
            totals[1] += len(y)
            if rank == 0 and (i == 1 or i % 100 == 0):
                print(
                    f"fold={fold} epoch={epoch}/6 batch={i}/{len(loader)} elapsed={time.monotonic() - begin:.1f}s loss={loss.item():.5f}",
                    flush=True,
                )
        dist.all_reduce(totals)
        train_s = time.monotonic() - begin
        val_start = time.monotonic()
        frame = evaluate(model, val, sampled, valid, root, rank, world)
        if rank == 0:
            metrics = {
                k: float(frame[k].mean())
                for k in ["coverage", "under99", "iou", "excess", "crop_fraction"]
            }
            metrics.update(
                epoch=epoch,
                train_loss=(totals[0] / totals[1]).item(),
                train_s=train_s,
                val_s=time.monotonic() - val_start,
                lr=opt.param_groups[0]["lr"],
                step=schedule.last_epoch,
                utc=datetime.now(timezone.utc).isoformat(),
            )
            with (folder / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(metrics) + "\n")
            score = (metrics["under99"], metrics["excess"])
            names = ["best"] if prior is None or score < prior else []
            if names:
                prior = score
            if epoch == 6:
                names.append("final")
            for name in names:
                tmp = folder / (name + ".tmp")
                torch.save(
                    dict(
                        state_dict=model.state_dict(),
                        epoch=epoch,
                        fold=fold,
                        step=schedule.last_epoch,
                        backbone=BACKBONE,
                        window_hu=[-1000, 1000],
                        metrics=metrics,
                    ),
                    tmp,
                )
                tmp.replace(folder / (name + ".pt"))
                frame.to_parquet(folder / (name + "_series.parquet"), index=False)
            print(f"fold={fold} validation {json.dumps(metrics)}", flush=True)
        dist.barrier()
    assert schedule.last_epoch == steps


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default="data/head_crop_v1")
    p.add_argument("--out", type=Path, default="experiments/ich_head_crop_v1")
    args = p.parse_args()
    ready = json.loads((args.data / "training_ready.json").read_text())
    rank = int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])
    assert world == 2
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    try:
        rows = pd.read_parquet(args.data / "training_slices.parquet")
        assert (
            rows.series_id.nunique() == ready["eligible"]
            and rows.groupby("patient_id").fold.nunique().max() == 1
        )
        if rank == 0:
            args.out.mkdir(parents=True, exist_ok=False)
        dist.barrier()
        for fold in range(5):
            fit(fold, args.data, args.out, rows, rank, world)
        if rank == 0:
            oof = pd.concat(
                [
                    pd.read_parquet(args.out / f"fold{f}/final_series.parquet")
                    for f in range(5)
                ]
            )
            assert oof.series_id.is_unique and set(oof.series_id) == set(rows.series_id)
            oof.to_parquet(args.out / "oof_series.parquet", index=False)
            write_json(
                args.out / "complete.json",
                dict(
                    series=len(oof),
                    patients=oof.patient_id.nunique(),
                    **oof[["coverage", "under99", "iou", "excess", "crop_fraction"]]
                    .mean()
                    .to_dict(),
                ),
            )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
