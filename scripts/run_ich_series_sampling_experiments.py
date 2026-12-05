#!/usr/bin/env python
"""Queue independently initialized 50/75/100-epoch MaxViT series-sampling runs.

Uses two GPUs per run, sequentially. Stops on any training/export failure.
Example: .venv/bin/python scripts/run_ich_series_sampling_experiments.py
Change the positive-bin probability with --positive-probability 0.75.
"""

import argparse
from datetime import datetime, timezone
import json
import hashlib
import pickle
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
CONFIG = "rsna_ich_maxvit_tiny_series_sampling"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=CONFIG)
    parser.add_argument("--epochs", type=int, nargs="+", default=[50, 75, 100])
    parser.add_argument("--positive-probability", type=float, default=0.5)
    parser.add_argument("--validation-every", type=int, default=5)
    parser.add_argument("--tag", default="20261107")
    parser.add_argument("--after-queue", type=Path, help="Wait for this existing queue to finish training and exports")
    parser.add_argument("--after-result", type=Path, help="Also wait for the preceding queue's post-training result file")
    parser.add_argument("--export-only", type=Path)
    args = parser.parse_args()
    if args.after_result and not args.after_queue:
        parser.error("--after-result requires --after-queue")
    if args.export_only:
        saved_config = args.export_only / "config.pkl"
        if saved_config.is_file() and "ICH_SPLITS" not in os.environ:
            with saved_config.open("rb") as stream:
                os.environ["ICH_SPLITS"] = pickle.load(stream)["annotations_file"]
        from export_ich_checkpoint_predictions import export_both

        inference_args = argparse.Namespace(
            device="cuda:0", batch_size=64, num_workers=4
        )
        export_both(args.config, args.export_only, inference_args)
        return
    if not 0 <= args.positive_probability <= 1:
        parser.error("positive-probability must be in [0,1]")
    if any(e <= 0 or e % args.validation_every for e in args.epochs):
        parser.error(
            "Epoch budgets must be positive multiples of validation-every so every run has a final validation."
        )
    out = ROOT / "logs" / f"series_sampling_{args.tag}"
    out.mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ,
        PYTHONUNBUFFERED="1",
        NCCL_SOCKET_IFNAME="lo",
        CUDA_VISIBLE_DEVICES="0,1",
        # Avoid kernel compaction stalls when workers allocate 512x512 CT batches.
        NUMPY_MADVISE_HUGEPAGE="0",
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
    )
    env.setdefault("ICH_SPLITS", str(ROOT / "data/folds/rsna_ich_fixed_val_v6.csv"))
    if args.config == "rsna_ich_convnext_tiny_s16_interp_context":
        interpolation = {
            "rsna_ich_fixed_val_stacks_v2.csv": "rsna_ich_interp5mm_stacks_v2.parquet",
            "rsna_ich_fixed_val_v6.csv": "rsna_ich_interp5mm_v6.parquet",
            "rsna_ich_fixed_val_v5.csv": "rsna_ich_interp5mm_v5.parquet",
            "rsna_ich_fixed_val_v4.csv": "rsna_ich_interp5mm_v4.parquet",
            "rsna_ich_fixed_val_v3.csv": "rsna_ich_interp5mm_v3.parquet",
        }.get(Path(env["ICH_SPLITS"]).name)
        if interpolation:
            env.setdefault("ICH_INTERPOLATION_MANIFEST", str(ROOT / "data/folds" / interpolation))
    with open(env["ICH_SPLITS"], "rb") as stream:
        split_digest = hashlib.file_digest(stream, "sha256").hexdigest()
    records = []
    for epochs in args.epochs:
        name = f"series_e{epochs:03d}_p{args.positive_probability:g}_seed88_{args.tag}"
        run_dir = ROOT / "experiments" / args.config / name
        if run_dir.exists():
            raise FileExistsError(f"Refusing to overwrite {run_dir}")
        command = [
            sys.executable,
            "-m",
            "skp.train",
            args.config,
            "--run_id",
            name,
            "--accelerator",
            "cuda",
            "--devices",
            "2",
            "--strategy",
            "ddp",
            "--precision",
            "bf16-mixed",
            "--check_val_every_n_epoch",
            str(args.validation_every),
            "--num_epochs",
            str(epochs),
            "--series_positive_slice_probability",
            str(args.positive_probability),
        ]
        records.append(
            dict(
                epochs=epochs,
                run_id=name,
                run_dir=str(run_dir),
                command=command,
                positive_bin_probability=args.positive_probability,
                annotations_file=env["ICH_SPLITS"],
                annotations_sha256=split_digest,
                status="queued",
            )
        )

    def save():
        tmp = out / "queue.tmp.json"
        tmp.write_text(json.dumps(records, indent=2))
        tmp.replace(out / "queue.json")

    if args.after_queue:
        if not args.after_queue.is_file() or args.after_queue.resolve() == (out / "queue.json").resolve():
            parser.error("--after-queue requires a distinct existing queue.json")
        for record in records:
            record["after_queue"] = str(args.after_queue.resolve())
            if args.after_result:
                record["after_result"] = str(args.after_result.resolve())
    save()
    if args.after_queue:
        print(f"Waiting for {args.after_queue} to complete", flush=True)
        while True:
            predecessor = json.loads(args.after_queue.read_text())
            if predecessor and all(job["status"] == "complete" for job in predecessor):
                if args.after_result is None or args.after_result.is_file():
                    break
            if not predecessor or any(job["status"] not in {"queued", "training", "exporting_validation", "complete"} for job in predecessor):
                for record in records:
                    record.update(status="blocked", error="Preceding queue did not complete")
                save()
                raise RuntimeError(f"Preceding queue did not complete: {args.after_queue}")
            time.sleep(30)
    for record in records:
        record.update(
            status="training", started_utc=datetime.now(timezone.utc).isoformat()
        )
        save()
        print("TRAIN", record["run_id"], flush=True)
        try:
            with (out / f"{record['run_id']}.log").open("w") as log:
                subprocess.run(
                    record["command"],
                    cwd=ROOT,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            record["status"] = "exporting_validation"
            save()
            with (out / f"{record['run_id']}-export.log").open("w") as log:
                subprocess.run(
                    [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        "--config",
                        args.config,
                        "--export-only",
                        record["run_dir"],
                    ],
                    cwd=ROOT,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            record.update(
                status="complete", finished_utc=datetime.now(timezone.utc).isoformat()
            )
            save()
        except BaseException as error:
            record.update(status="failed", error=str(error))
            save()
            raise
    print("All requested experiments and validation exports completed.", flush=True)


if __name__ == "__main__":
    main()
