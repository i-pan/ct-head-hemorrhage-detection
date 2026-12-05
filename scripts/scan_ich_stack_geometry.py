"""Read the slice geometry of every SOP in an RSNA split, including excluded studies."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import pydicom

TAGS = [
    "ImageOrientationPatient",
    "ImagePositionPatient",
    "PixelSpacing",
    "Rows",
    "Columns",
    "AcquisitionNumber",
    "InstanceNumber",
    "AcquisitionTime",
    "FrameOfReferenceUID",
]


def read_series(job):
    root, series, paths = job
    rows = []
    for path in paths:
        p = Path(path)
        sop = p.stem.split("_", 1)[1]
        native = root.joinpath(*p.parts[-4:-1], sop + ".dcm")
        d = pydicom.dcmread(
            native if native.is_file() else root / (sop + ".dcm"),
            stop_before_pixels=True,
            specific_tags=TAGS,
        )
        numbers = [
            float(v)
            for key, n in (
                ("ImageOrientationPatient", 6),
                ("ImagePositionPatient", 3),
                ("PixelSpacing", 2),
            )
            for v in d.get(key, [float("nan")] * n)
        ]
        rows.append(
            (
                series,
                sop,
                *numbers,
                d.Rows,
                d.Columns,
                *[str(d.get(key, "")) for key in TAGS[5:]],
            )
        )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dicoms", required=True, type=Path)
    parser.add_argument("--splits", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    df = pd.read_csv(args.splits, usecols=["series_id", "slice_path"])
    jobs = [(args.dicoms, s, g.slice_path.tolist()) for s, g in df.groupby("series_id")]
    with ProcessPoolExecutor(args.workers) as pool:
        data = [
            r for series in pool.map(read_series, jobs, chunksize=12) for r in series
        ]
    names = "series_id sop rx ry rz cx cy cz x y z dy dx height width acquisition instance time frame".split()
    result = pd.DataFrame(data, columns=names)
    assert len(result) == len(df) and result.sop.is_unique
    result.to_parquet(args.output, index=False)
