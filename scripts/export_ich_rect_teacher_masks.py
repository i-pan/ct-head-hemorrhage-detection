"""Export one mean soft mask per V7 training positive in the shared cropped coordinate system."""

import argparse
import json
import os

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

from skp.datasets.rsna_ich_head_crop_rect import Dataset as RectDataset
from skp.toolbox.ich_rect_teachers import (
    CONFIGS,
    SPLITS,
    WORK,
    Teacher,
    config,
    digest,
    json_write,
)

OUT = WORK / "pseudolabels"
SHARD_SIZE = 256


class ExportData(Dataset):
    def __init__(self):
        self.base = RectDataset(config("convnext"), "train")
        self.indices = np.flatnonzero(self.base.df["any"].gt(0))
        self.df = self.base.df.iloc[self.indices].reset_index(drop=True)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = self.indices[i]
        return (
            torch.from_numpy(np.concatenate(self.base._load_triplet(self.df.iloc[i]))),
            self.base.shapes[idx].astype(int),
            i,
        )


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    data = ExportData()
    manifest = data.df[["series_uid", "slice_path"]].copy()
    manifest["target_index"] = np.arange(len(data))
    assert manifest.slice_path.is_unique
    path = OUT / "manifest.parquet"
    if path.exists():
        pd.testing.assert_frame_equal(pd.read_parquet(path), manifest)
    else:
        manifest.to_parquet(path, index=False)
    return len(data)


def teacher_sources():
    teachers = []
    for family in CONFIGS:
        for fold in range(5):
            directory = WORK / "teachers" / family / f"fold{fold}"
            status = json.loads((directory / "status.json").read_text())
            if status["status"] != "complete" or status["epoch"] != 25:
                raise ValueError((family, fold, status))
            path = directory / "latest.pt"
            teachers.append(
                dict(family=family, fold=fold, path=str(path), sha256=digest(path))
            )
    return teachers


def bind_export():
    record = dict(
        teachers=teacher_sources(),
        manifest_sha256=digest(OUT / "manifest.parquet"),
        split_sha256=digest(SPLITS),
        crop_sha256=digest(config("convnext").head_crop_manifest),
        shard_size=SHARD_SIZE,
        side=576,
        projection="tight or dual centered evaluation canvas to square crop, zero outside triplet ROI",
    )
    path = OUT / "provenance.json"
    if path.exists() and json.loads(path.read_text()) != record:
        raise ValueError("Existing export is bound to different inputs")
    json_write(path, record)


@torch.inference_mode()
def ensemble_batch(x, shapes, models):
    side = x.shape[-1]
    result = x.new_zeros((len(x), side, side))
    for family, nets in models.items():
        keys = (shapes + 15) // 16 * 16
        if family == "maxxvitv2":
            keys = np.stack(
                [np.full(len(x), side), np.where(keys[:, 1] <= 480, 480, 576)], axis=1
            )
        for h, w in np.unique(keys, axis=0):
            indices = np.flatnonzero((keys == [h, w]).all(axis=1))
            indices_t = torch.as_tensor(indices, device=x.device)
            y0, x0 = (side - h) // 2, (side - w) // 2
            batch = x[indices_t, :, y0 : y0 + h, x0 : x0 + w].contiguous()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p = sum(net(batch)[:, 0].float().sigmoid() for net in nets)
            result[indices_t, y0 : y0 + h, x0 : x0 + w] += p
    result /= sum(map(len, models.values()))
    for i, (h, w) in enumerate(shapes):
        y, x0 = (side - h) // 2, (side - w) // 2
        result[i, :y] = 0
        result[i, y + h :] = 0
        result[i, :, :x0] = 0
        result[i, :, x0 + w :] = 0
    if not (torch.isfinite(result).all() and result.min() >= 0 and result.max() <= 1):
        raise ValueError("Invalid ensemble probabilities")
    return result.half().cpu().numpy()


def export(rank, world):
    torch.cuda.set_device(rank)
    torch.set_num_threads(3)
    cv2.setNumThreads(0)
    data = ExportData()
    manifest = pd.read_parquet(OUT / "manifest.parquet")
    assert data.df.slice_path.equals(manifest.slice_path)
    models = {}
    for spec in json.loads((OUT / "provenance.json").read_text())["teachers"]:
        ckpt = torch.load(
            spec["path"], mmap=True, weights_only=True, map_location="cpu"
        )
        assert ckpt["epoch"] == 25 and (ckpt["family"], ckpt["fold"]) == (
            spec["family"],
            spec["fold"],
        )
        m = Teacher(spec["family"])
        m.load_state_dict(ckpt["model"], strict=True)
        models.setdefault(spec["family"], []).append(m.eval().cuda())
    assert set(models) == set(CONFIGS) and all(len(v) == 5 for v in models.values())
    n_shards = (len(data) + SHARD_SIZE - 1) // SHARD_SIZE
    for shard in range(rank, n_shards, world):
        start, end = shard * SHARD_SIZE, min(len(data), (shard + 1) * SHARD_SIZE)
        path = OUT / f"shard-{shard:04}.npy"
        if path.exists():
            verify_shard(path, end - start)
            continue
        tmp = path.with_suffix(".pending.npy")
        output = np.lib.format.open_memmap(
            tmp, mode="w+", dtype=np.float16, shape=(end - start, 576, 576)
        )
        loader = DataLoader(
            data,
            sampler=range(start, end),
            batch_size=8,
            num_workers=2,
            pin_memory=True,
        )
        seen = 0
        for x, shapes, indices in loader:
            assert indices.tolist() == list(range(start + seen, start + seen + len(x)))
            output[seen : seen + len(x)] = ensemble_batch(
                x.cuda(non_blocking=True), shapes.numpy(), models
            )
            seen += len(x)
        assert seen == len(output)
        output.flush()
        del output
        tmp.replace(path)
        print(f"GPU {rank} wrote shard {shard + 1}/{n_shards}", flush=True)


def verify_shard(path, length):
    a = np.load(path, mmap_mode="r")
    assert a.shape == (length, 576, 576) and a.dtype == np.float16


def finish():
    n = len(pd.read_parquet(OUT / "manifest.parquet"))
    for start in range(0, n, SHARD_SIZE):
        verify_shard(
            OUT / f"shard-{start // SHARD_SIZE:04}.npy", min(SHARD_SIZE, n - start)
        )
    json_write(
        OUT / "completion.json",
        dict(
            status="complete",
            slices=n,
            teachers=15,
            provenance_sha256=digest(OUT / "provenance.json"),
            shard_size=SHARD_SIZE,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["prepare", "bind", "export", "finish"])
    phase = parser.parse_args().phase
    if phase == "prepare":
        print(prepare())
    elif phase == "bind":
        bind_export()
    elif phase == "export":
        export(int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"]))
    else:
        finish()
