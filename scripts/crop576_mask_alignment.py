"""Audit 2026 NIfTI masks on native RSNA SOPs without changing targets."""

from collections import defaultdict
import hashlib

import cv2
import nibabel as nib
import numpy as np
from scipy.ndimage import map_coordinates
from skp.toolbox.rsna2026_geometry import native_plane_coordinates, project_mask_plane


def signature(a):
    return hashlib.sha256(np.ascontiguousarray(a[3::16, 7::16], dtype="<f4")).digest()


def run(job, *, release, png):
    patient, release_study, listed_series, study, series, frame, slope, offset = job
    name = f"{patient}_{release_study}.nii.gz"
    image = nib.load(release / "volumes" / name)
    seg = nib.load(release / "masks" / name)
    assert seg.shape == image.shape and np.allclose(
        seg.affine, image.affine, atol=1e-4, rtol=0
    )
    vol = np.asanyarray(image.dataobj)
    mask = np.asanyarray(seg.dataobj)
    assert np.isin(mask, [0, 1, 2, 3]).all()
    mask = mask.astype(np.uint8, copy=False)
    has_iph, has_ivh = np.any(mask == 1), np.any(mask == 2)
    heights, widths, depth = vol.shape
    lookup = defaultdict(list)
    for z in range(depth):
        lookup[signature(vol[:, :, z].T)].append(z)
    records = []
    for row in frame.itertuples(index=False):
        native = (
            cv2.imread(str(png / row.slice_path), cv2.IMREAD_UNCHANGED).astype(
                np.float32
            )
            * slope
            + offset
        )
        assert native.shape == (row.height, row.width)
        origin, step = native_plane_coordinates(image.affine, row)
        center = origin + step @ np.array([(row.width - 1) / 2, (row.height - 1) / 2])
        exact = [
            k
            for k in lookup[signature(native)]
            if np.array_equal(native, vol[:, :, k].T)
        ]
        status = "geometry"
        if len(exact) == 1:
            k = exact[0]
            sample = mask[:, :, k].T
            status = "exact"
            best_shift = 0
            corr = 1.0
            mae = 0.0
            coverage = 1.0
            margin = np.nan
        else:
            # Compare soft-tissue-window structure inside the acquired anatomy.
            yy, xx = np.mgrid[5 : row.height : 8, 3 : row.width : 8]
            pos = origin[:, None] + step @ np.stack([xx.ravel(), yy.ravel()])
            truth = native[yy, xx].ravel()
            valid = (truth > -40) & (truth < 150)
            for axis, limit in enumerate(vol.shape):
                valid &= (pos[axis] >= -0.001) & (pos[axis] <= limit - 1 + 0.001)
            xyz = pos[:, valid]

            def similarity(shift):
                coords = xyz.copy()
                coords[2] += shift
                if coords.shape[1] < 30:
                    return (np.nan, np.nan)
                hu = map_coordinates(
                    vol,
                    coords,
                    order=1,
                    mode="nearest",
                    prefilter=False,
                    output=np.float32,
                )
                v = np.clip(truth[valid], -40, 150)
                w = np.clip(hu, -40, 150)
                if min(v.std(), w.std()) < 1e-4:
                    return (np.nan, np.nan)
                return (np.corrcoef(v, w)[0, 1], np.abs(v - w).mean())

            corr, mae = similarity(0)
            scores = [similarity(k)[0] for k in [-1, 0, 1]]
            best_shift = np.nanargmax(scores) - 1 if np.isfinite(scores).any() else 99
            margin = corr - max(scores[0], scores[2])
            # Project the categorical mask to native pixel centers with nearest neighbor.
            sample, coverage = project_mask_plane(mask, native.shape, origin, step)
            k = int(np.floor(center[2] + 0.5))
            if len(exact) > 1:
                status = "ambiguous_exact"
        ct = np.bincount(sample.ravel(), minlength=4)
        records.append(
            dict(
                release_study=release_study,
                listed_series=listed_series,
                source_series=series,
                source_sop=row.sop,
                study=study,
                k=k,
                depth=depth,
                origin_i=origin[0],
                origin_j=origin[1],
                origin_k=origin[2],
                center_k=center[2],
                inplane_z_span=abs(step[2, 0]) * (row.width - 1)
                + abs(step[2, 1]) * (row.height - 1),
                status=status,
                corr=corr,
                mae=mae,
                best_shift=best_shift,
                margin=margin,
                coverage=coverage,
                volume_iph=has_iph,
                volume_ivh=has_ivh,
                iph_pixels=ct[1],
                ivh_pixels=ct[2],
                edema_pixels=ct[3],
            )
        )
    if listed_series != series:
        assert len(records) == depth and all(r["status"] == "exact" for r in records)
        assert set(r["k"] for r in records) == set(range(depth))
    return records
