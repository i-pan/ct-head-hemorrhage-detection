"""Keep one complete series per verified native-HU multiset in an RSNA split."""

import hashlib

import pandas as pd

RANK = {"excluded_bhsd": 0, "test": 1, "val": 2, "train": 3}


def whole_series(native, pairs):
    """Fingerprint only fully covered native series. Repeated planes count separately."""
    images = pd.concat(
        [
            pairs[[f"series_{side}", f"sop_{side}", "hash"]].set_axis(
                ["series_id", "sop", "hash"], axis=1
            )
            for side in ("a", "b")
        ],
        ignore_index=True,
    ).drop_duplicates()
    if not native.sop.is_unique or not images.sop.is_unique:
        raise ValueError("Expected one native row and one image hash per SOP")
    matches = images.merge(native, on=["series_id", "sop"], validate="1:1")
    if len(matches) != len(images):
        raise ValueError("The pixel-match evidence references an unknown native SOP")
    native_count = native.groupby("series_id").size()
    signatures = {}
    for sid, g in matches.groupby("series_id"):
        if len(g) == native_count[sid]:
            signatures.setdefault(tuple(sorted(g["hash"])), []).append(sid)
    groups = []
    for hashes, members in signatures.items():
        if len(members) > 1:
            digest = hashlib.sha256(bytes.fromhex("".join(hashes))).hexdigest()
            groups.extend((sid, digest, len(hashes)) for sid in sorted(members))
    return pd.DataFrame(groups, columns=["series_id", "series_hash", "native_slices"])


def deduplicate(split, groups, pairs):
    if not split.slice_path.is_unique or not groups.series_id.is_unique:
        raise ValueError("Repeated split rows or duplicate group assignments")
    members = split.loc[
        split.series_id.isin(groups.series_id), ["series_id", "slice_path", "split"]
    ].copy()
    members["sop"] = members.slice_path.str.extract(r"_(ID_[^/]+)\.png$")
    if members.sop.isna().any() or not members.sop.is_unique:
        raise ValueError("Invalid SOPs in candidate series")
    expected = pd.concat(
        [
            pairs[[f"series_{s}", f"sop_{s}"]].set_axis(["series_id", "sop"], axis=1)
            for s in ("a", "b")
        ]
    ).drop_duplicates()
    observed = (
        members[["series_id", "sop"]]
        .sort_values(["series_id", "sop"])
        .reset_index(drop=True)
    )
    expected = (
        expected[expected.series_id.isin(members.series_id)]
        .sort_values(["series_id", "sop"])
        .reset_index(drop=True)
    )
    if not observed.equals(expected):
        raise ValueError(
            "A candidate series has partial or changed native SOP coverage"
        )
    counts = members.groupby("series_id").size()
    partitions = (
        members[["series_id", "split"]].drop_duplicates().set_index("series_id").split
    )
    if not partitions.index.is_unique or not partitions.isin(RANK).all():
        raise ValueError("Expected one known partition per series")
    decisions = []
    for digest, g in groups.groupby("series_hash", sort=True):
        candidates = []
        for r in g.itertuples():
            if r.series_id in partitions:
                if counts[r.series_id] != r.native_slices:
                    raise ValueError("Mismatch in full native series size")
                part = partitions[r.series_id]
                if r.bhsd_anchor and part != "excluded_bhsd":
                    raise ValueError(
                        "A directly matched BHSD series entered an eligible split"
                    )
            elif r.bhsd_anchor:
                # Some manifests omit excluded BHSD rows. The teacher copy still exists.
                part = "excluded_bhsd"
            else:
                continue
            candidates.append((RANK[part], not r.bhsd_anchor, r.series_id, part))
        if not candidates:
            continue
        keep = min(candidates)
        for candidate in sorted(candidates):
            if candidate != keep:
                decisions.append(
                    (
                        digest,
                        keep[2],
                        keep[3],
                        candidate[2],
                        candidate[3],
                        int(counts[candidate[2]]),
                    )
                )
    decisions = pd.DataFrame(
        decisions,
        columns=[
            "series_hash",
            "keep_series",
            "keep_split",
            "remove_series",
            "remove_split",
            "removed_slices",
        ],
    )
    return split.loc[~split.series_id.isin(decisions.remove_series)].copy(), decisions
