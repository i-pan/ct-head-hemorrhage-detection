"""Physical stack membership for axial ICH context, independent of bleed labels."""

import numpy as np
import pandas as pd


def tracks_on_grid(distance):
    """Return geometry-only tracks and confidence; indices refer to sorted native planes."""
    n = len(distance)
    gaps = np.diff(distance)
    suspect = np.zeros(n, bool)
    # Coincident levels are ambiguous even in a short overlap.
    same = np.flatnonzero(gaps < 0.01)
    suspect[same] = suspect[same + 1] = True
    pitches = []
    for period in (2, 3, 4):
        if len(gaps) < 2 * period:
            continue
        # Repeated unequal gaps beyond coordinate rounding. A single change
        # from a thin posterior-fossa slab to a 5 mm slab is insufficient.
        windows = np.lib.stride_tricks.sliding_window_view(gaps, 2 * period)
        first, second = np.hsplit(windows, 2)
        matches = (np.abs(first - second).max(axis=1) <= 0.015) & (
            np.ptp(first, axis=1) >= 0.15
        )
        for i in np.flatnonzero(matches):
            pitch = (first[i].sum() + second[i].sum()) / 2
            if 0.25 < pitch <= 6.1 and np.min(first[i]) < 0.8 * np.max(first[i]):
                pitches.append(round(pitch, 2))
                suspect[i : i + 2 * period + 1] = True
    if not suspect.any():
        return [(np.arange(n), "native")]
    delta = distance[None, :] - distance[:, None]
    for candidate in sorted(set(pitches)):
        # Estimate the repeat interval from native coordinates before applying
        # tolerance. Never break an ambiguous edge using SOP order or labels.
        observed = delta[np.abs(delta - candidate) <= 0.012]
        if not len(observed):
            continue
        pitch = np.median(observed)
        for tol in (0.0025, 0.006, 0.012):
            start, end = np.where(np.abs(delta - pitch) < tol)
            if len(set(start)) != len(start) or len(set(end)) != len(end):
                continue
            following = dict(zip(start, end))
            tracks = []
            for j in sorted(set(range(n)) - set(end)):
                track = [j]
                while track[-1] in following:
                    track.append(following[track[-1]])
                tracks.append(np.asarray(track))
            if not 2 <= len(tracks) <= 4 or min(map(len, tracks)) < 3:
                continue
            # Every track must overlap another. Disconnected fragments at the
            # same lattice phase cannot be asserted to be different acquisitions.
            phase = np.array([distance[t[0]] for t in tracks])
            phase_diff = np.abs(
                (phase[:, None] - phase + pitch / 2) % pitch - pitch / 2
            )
            np.fill_diagonal(phase_diff, np.inf)
            if phase_diff.min() <= 2 * tol:
                continue
            # Two phases half a pitch apart can be one genuine thin slab.
            # Likewise, an inferior and superior slab may belong to a single
            # acquisition, connected by an additional run spanning the junction.
            if any(np.any(np.abs(phase_diff - pitch / k) < 0.025) for k in (2, 3, 4)):
                continue
            common_extent = min(distance[t[-1]] for t in tracks) - max(
                distance[t[0]] for t in tracks
            )
            if common_extent >= 1.8 * pitch:
                return [(t, "resolved_grids") for t in tracks]
    # Exact/ambiguous overlap: isolate suspect SOPs. Keep contiguous unaffected
    # portions as their own runs so a missing neighbor becomes the usual zero pad.
    pieces = []
    for i in range(n):
        if i == 0 or suspect[i] or suspect[i - 1]:
            pieces.append([])
        pieces[-1].append(i)
    return [
        (np.asarray(piece), "unresolved" if suspect[piece].any() else "outside_overlap")
        for piece in pieces
    ]


GEOMETRY = "rx ry rz cx cy cz dx dy width height".split()


def separated_parts(data):
    """Return (planes, resolution, grid) for each stack of a multi-stack series."""
    data = data.copy()
    if not np.isfinite(data[[*GEOMETRY, "x", "y", "z"]].to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite DICOM geometry")
    normals = np.cross(
        data[["rx", "ry", "rz"]].to_numpy(dtype=float),
        data[["cx", "cy", "cz"]].to_numpy(dtype=float),
    )
    if np.any(np.abs(normals[:, 2]) < 1e-6):
        raise ValueError("Expected axial slice normals")
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    normals *= np.sign(normals[:, 2:3])
    data["mm"] = (data[["x", "y", "z"]].to_numpy() * normals).sum(axis=1)
    # Use a shared normal for comparing anatomical coverage across orientations.
    reference = (
        pd.DataFrame(normals)
        .groupby(data.series_id.to_numpy())
        .transform("first")
        .to_numpy()
    )
    centers = (
        data[["x", "y", "z"]].to_numpy()
        + data[["rx", "ry", "rz"]].to_numpy()
        * ((data.width - 1) * data.dx / 2).to_numpy()[:, None]
        + data[["cx", "cy", "cz"]].to_numpy()
        * ((data.height - 1) * data.dy / 2).to_numpy()[:, None]
    )
    data["reference_mm"] = (centers * reference).sum(axis=1)
    data["grid"] = data[GEOMETRY].round(4).groupby(GEOMETRY, sort=False).ngroup()
    data["origin"] = data.groupby(["x", "y"], sort=False).ngroup()
    # Distinct fixed in-plane origins distinguish shifted acquisitions. Smooth
    # per-slice origin drift in an oblique acquisition is not an acquisition ID.
    groups = data.groupby(["series_id", "grid"])
    data.loc[groups.origin.transform("nunique") > 4, "origin"] = -1
    data["grid"] = data.groupby(["series_id", "grid", "origin"], sort=False).ngroup()
    data.sort_values(["series_id", "grid", "mm", "sop"], inplace=True)
    result = []
    for _, s in data.groupby("series_id", sort=False):
        dist = s.mm.to_numpy()
        if (
            s.grid.iat[0] == s.grid.iat[-1]
            and len(dist) > 1
            and np.ptp(np.diff(dist)) < 0.15
            and np.min(np.diff(dist)) >= 0.01
        ):
            continue
        parts = []
        for grid, g in s.groupby("grid", sort=False):
            for indices, kind in tracks_on_grid(g.mm.to_numpy()):
                parts.append((g.iloc[indices], kind, grid))
        if len(parts) > 1:
            result.extend(parts)
    return result
