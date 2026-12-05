"""Score the locked rectangular ensemble and compare complete pipelines on the same patients."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit, logsumexp
from sklearn.metrics import roc_auc_score
from predict_ich_rect_ensemble import OUT, LABELS
from skp.toolbox.ich_rect_teachers import ROOT, WORK, CONFIGS, digest

ALT = ROOT / "diagnostics/auxiliary_w025_test_lse025_20261112"
PRIOR = json.loads((ROOT / "release/ich_alt/subtype_evaluation.json").read_text())
T = 0.25
KEYS = ["patient_id", "series_uid", "slice_path", *LABELS]


def series_table(frame, z):
    assert len(z) == len(frame) and np.isfinite(z).all() and frame.slice_path.is_unique
    assert frame.groupby("series_uid").patient_id.nunique().eq(1).all()
    rows = []
    for uid, idx in frame.groupby("series_uid", sort=True).indices.items():
        group = z[idx]
        gold = frame.iloc[idx][LABELS].to_numpy()
        logits = T * (logsumexp(group / T, axis=0) - np.log(len(idx)))
        rows.append(
            [
                uid,
                frame.iloc[idx[0]].patient_id,
                len(idx),
                gold[:, -1].sum(),
                *gold.max(0),
                *logits,
                group[:, -1].max(),
            ]
        )
    return pd.DataFrame(
        rows,
        columns=[
            "series_uid",
            "patient_id",
            "n_slices",
            "n_pos_slices",
            *LABELS,
            *[f"logit_{c}" for c in LABELS],
            "max_any_logit",
        ],
    ).set_index("series_uid")


def measures(y, z):
    y = np.asarray(y, dtype=float)
    z = np.asarray(z, dtype=float)
    assert np.isin(y, [0, 1]).all() and y.min() != y.max()
    p = expit(z)
    bucket = np.minimum((p * 10).astype(int), 9)
    ece = sum(abs((p[bucket == i] - y[bucket == i]).sum()) for i in range(10)) / len(y)
    return dict(
        n=len(y),
        positives=int(y.sum()),
        auc=roc_auc_score(y, z),
        brier=np.mean((p - y) ** 2),
        logloss=np.mean(np.logaddexp(0, z) - y * z),
        ece_10_equal_width=ece,
    )


def op(table, threshold):
    p = expit(table.logit_any.to_numpy())
    gold = table["any"].astype(bool).to_numpy()
    pred = p >= threshold
    return dict(
        threshold=float(threshold),
        sensitivity=float(pred[gold].mean()),
        specificity=float((~pred[~gold]).mean()),
        tp=int(pred[gold].sum()),
        fn=int((~pred[gold]).sum()),
        fp=int(pred[~gold].sum()),
        tn=int((~pred[~gold]).sum()),
    )


def metrics(frame, z, series):
    return dict(
        series=len(series),
        patients=series.patient_id.nunique(),
        slices=len(frame),
        per_label={
            c: dict(
                slice=measures(frame[c], z[:, i]),
                series=measures(series[c], series[f"logit_{c}"]),
            )
            for i, c in enumerate(LABELS)
        },
        any_at_05=op(series, 0.5),
        max_series_any=measures(series["any"], series.max_any_logit),
    )


def historical_test():
    frame = None
    arrays = []
    for family, source in PRIOR["source_predictions"].items():
        path = ALT / f"{family}_manifest.csv"
        assert digest(path) == source["manifest_sha256"]
        m = pd.read_csv(path, usecols=KEYS)
        shards = []
        for rank, sha in enumerate(source["archive_sha256"]):
            path = ALT / f"{family}_rank{rank}.npz"
            assert digest(path) == sha
            with np.load(path) as a:
                shards.append({k: a[k] for k in ("indices", "logits", "targets")})
        idx = np.concatenate([a["indices"] for a in shards])
        order = np.argsort(idx)
        np.testing.assert_array_equal(idx[order], np.arange(len(m)))
        np.testing.assert_array_equal(
            np.concatenate([a["targets"] for a in shards])[order], m[LABELS]
        )
        if arrays:
            pd.testing.assert_frame_equal(frame, m)
        frame = m
        arrays.append(np.concatenate([a["logits"] for a in shards])[order])
    return frame, np.mean(arrays, axis=0, dtype=np.float64)


def historical_validation():
    # Use original saved validation logits in their recorded series-index order.
    # Group membership is cross-checked against the historical fixed split and archived scores.
    from importlib import import_module
    from skp.datasets.rsna_ich_2p5d import Dataset

    arrays = []
    for family, source in PRIOR["source_predictions"].items():
        meta = json.loads((ALT / f"{family}_provenance.json").read_text())
        assert meta["checkpoint_sha256"] == source["checkpoint_sha256"]
        cfg = import_module("skp.configs." + meta["config"]).cfg.__deepcopy__()
        cfg.annotations_file = str(ROOT / "data/folds/rsna_ich_fixed_val_splits.csv")
        if not arrays:
            ds = Dataset(cfg, "val")
            frame = ds.df[KEYS]
            groups = frame.series_uid.map(ds.series_index).to_numpy()
        path = Path(meta["checkpoint"]).parents[2] / "validation_predictions_final.npz"
        assert digest(path) == meta["archive_sha256"]
        with np.load(path) as a:
            np.testing.assert_array_equal(a["groups"], groups)
            np.testing.assert_array_equal(a["targets"], frame[LABELS])
            arrays.append(a["logits"])
    return frame, np.mean(arrays, axis=0, dtype=np.float64)


def threshold95(series):
    # Most permissive threshold with <=5% false positives in validation; exclude boundary ties.
    neg = np.sort(expit(series.loc[series["any"] == 0, "logit_any"].to_numpy()))[::-1]
    return np.nextafter(neg[len(neg) // 20], np.inf)


def paired_intervals(current, previous):
    y = current["any"].to_numpy()
    z = current.logit_any.to_numpy()
    alt = previous.logit_any.to_numpy()
    _, patients = np.unique(current.patient_id, return_inverse=True)
    rng = np.random.default_rng(88)
    pairs = []
    n = int(patients.max() + 1)
    for _ in range(2000):
        w = np.bincount(rng.integers(0, n, n), minlength=n)[patients]
        if w[y == 1].sum() == 0 or w[y == 0].sum() == 0:
            continue
        auc = roc_auc_score(y, z, sample_weight=w) - roc_auc_score(
            y, alt, sample_weight=w
        )
        brier = np.average((expit(z) - y) ** 2 - (expit(alt) - y) ** 2, weights=w)
        ll = np.average(
            np.logaddexp(0, z) - y * z - np.logaddexp(0, alt) + y * alt, weights=w
        )
        pairs.append([auc, brier, ll])
    return dict(
        zip(
            ["auc", "brier", "logloss"],
            np.quantile(pairs, [0.025, 0.975], axis=0).T.tolist(),
        )
    )


def main(validation_only=False):
    donors_path = ROOT / "data/bhsd/bhsd_segmentation_slices.csv"
    assert digest(donors_path) == PRIOR["teacher_manifest_sha256"]
    old_donors = set(pd.read_csv(donors_path, usecols=["patient_id"]).patient_id)
    new_donors = set(
        pd.read_parquet(WORK / "donors.parquet", columns=["patient_id"]).patient_id
    )
    results = dict(
        protocol=dict(
            pooling="equal mean of final raw student slice logits; normalized LSE T=0.25 per class then sigmoid",
            calibration="none",
            operating_point="95% specificity on matched teacher-disjoint validation; frozen for test",
            comparison="same series, each pipeline's native slice population and original binary labels",
            positive_burden="fraction of retained anatomy-eligible all-centers slices labeled any-positive in the rectangular pipeline",
            uncertainty="paired patient-cluster percentile bootstrap, 2000 draws, seed 88",
            limitation="retrospective previously evaluated RSNA test; primary retains all anatomy-eligible stacks. Reference-label-selected V7 stack exclusions are a sensitivity analysis only.",
        ),
        published_alt_weights_revision=json.loads(
            (ROOT / "release/ich_alt/receipt.json").read_text()
        )["weights_revision"],
        historical_teacher_manifest_sha256=PRIOR["teacher_manifest_sha256"],
        cohorts={},
        inputs={},
    )
    val_thresholds = {}
    validation_patients = set()
    for split in ["val"] if validation_only else ["val", "test"]:
        folder = OUT / split
        receipt = json.loads((folder / "completion.json").read_text())
        assert receipt["labels"] == LABELS and set(receipt["models"]) == set(CONFIGS)
        assert (
            digest(folder / "slice_logits.npz") == receipt["logits_sha256"]
            and digest(folder / "slices.parquet") == receipt["manifest_sha256"]
        )
        results["inputs"][split] = {
            k: receipt[k]
            for k in [
                "split_sha256",
                "crop_sha256",
                "donor_sha256",
                "logits_sha256",
                "manifest_sha256",
            ]
        }
        results["inputs"][split]["final_checkpoints"] = {
            key: meta["checkpoint_sha256"] for key, meta in receipt["models"].items()
        }
        if split == "test":
            assert (
                results["inputs"]["val"]["final_checkpoints"]
                == results["inputs"]["test"]["final_checkpoints"]
            )
        frame = pd.read_parquet(folder / "slices.parquet")
        assert set(frame.patient_id).isdisjoint(new_donors)
        with np.load(folder / "slice_logits.npz") as archive:
            scores = {k: archive[k] for k in CONFIGS}
        curated_frame = frame
        curated_z = np.mean(list(scores.values()), axis=0, dtype=np.float64)
        patch_folder = OUT / ("all_centers_" + split)
        extra = json.loads((patch_folder / "completion.json").read_text())
        assert (
            extra["models"] == receipt["models"]
            and extra["crop_sha256"] == receipt["crop_sha256"]
        )
        assert digest(patch_folder / "slices.parquet") == extra["manifest_sha256"]
        assert digest(patch_folder / "slice_logits.npz") == extra["logits_sha256"]
        results["inputs"][split]["all_centers_correction"] = dict(
            split_sha256=extra["split_sha256"],
            logits_sha256=extra["logits_sha256"],
            manifest_sha256=extra["manifest_sha256"],
        )
        changed = pd.read_parquet(patch_folder / "slices.parquet")
        unaffected = ~frame.series_uid.isin(changed.series_uid)
        frame = pd.concat([frame[unaffected], changed], ignore_index=True)
        expected = pd.read_parquet(patch_folder / "expected_all_centers.parquet")
        assert frame.slice_path.is_unique and set(frame.slice_path) == set(
            expected.slice_path
        )
        assert set(frame.patient_id).isdisjoint(new_donors)
        with np.load(patch_folder / "slice_logits.npz") as archive:
            scores = {
                k: np.concatenate([scores[k][unaffected], archive[k]]) for k in CONFIGS
            }
        z = np.mean(list(scores.values()), axis=0, dtype=np.float64)
        reduced = {
            k: series_table(frame, zz.astype(np.float64)) for k, zz in scores.items()
        }
        old_frame, old_z = (
            historical_validation() if split == "val" else historical_test()
        )
        for name, f in [("rectangular", frame), ("alt", old_frame)]:
            assert f.groupby("series_uid").patient_id.nunique().eq(1).all(), name
        ensemble = series_table(frame, z)
        old = series_table(old_frame, old_z)
        assert ensemble.index.equals(old.index)
        pd.testing.assert_series_equal(ensemble.patient_id, old.patient_id)
        if split == "test":
            gold = (
                pd.read_csv(ALT / "test_series_predictions.csv")
                .set_index("series_uid")
                .loc[old.index]
            )
            np.testing.assert_allclose(old.logit_any, gold.logit, rtol=0, atol=1e-12)
        else:
            chk = pd.read_csv(
                ROOT
                / "diagnostics/auxiliary_w025_pooling_20261112/oof_series_scores.csv"
            )
            col = [
                k
                for k in chk
                if k.split(" mean slice logits")[0].count("+") == 2
                and k.endswith(" mean slice logits | 0.25 | raw")
            ]
            assert len(col) == 1
            np.testing.assert_array_equal(old.patient_id, chk.patient)
            np.testing.assert_allclose(
                expit(old.logit_any), chk[col[0]], atol=1e-7, rtol=1e-7
            )
        common = ensemble.index[~ensemble.patient_id.isin(old_donors | new_donors)]
        es = ensemble.loc[common]
        if split == "val":
            validation_patients = set(es.patient_id)
        else:
            assert validation_patients.isdisjoint(es.patient_id)
        os = old.loc[common]
        np.testing.assert_array_equal(es[LABELS], os[LABELS])
        if split == "val":
            val_thresholds = {
                k: threshold95(s) for k, s in [("rectangular", es), ("alt", os)]
            }
            # Training dashboard reported slice-max for the individual square members.
            sq = []
            for info in receipt["models"].values():
                path = (
                    Path(info["checkpoint"]).parents[2]
                    / "validation_predictions_final.npz"
                )
                assert digest(path) == info["archive_sha256"]
                with np.load(path) as a:
                    np.testing.assert_array_equal(a["targets"], curated_frame[LABELS])
                    sq.append(a["logits"])
            sz = np.mean(sq, axis=0, dtype=np.float64)
            results["v7_validation_canvas_comparison"] = {
                k: metrics(curated_frame, zz, series_table(curated_frame, zz))
                for k, zz in [("square", sz), ("rectangular", curated_z)]
            }
        cf = curated_frame.series_uid.isin(common)
        curated_series = series_table(curated_frame, curated_z).loc[common]
        np.testing.assert_array_equal(es[LABELS], curated_series[LABELS])
        cohort = {
            "curated_stack_sensitivity_analysis": metrics(
                curated_frame[cf], curated_z[cf], curated_series
            ),
            "extra_slices_in_all_centers": int(
                es.n_slices.sum() - curated_series.n_slices.sum()
            ),
        }
        for name, f, zz, ss in [
            ("rectangular", frame, z, es),
            ("alt", old_frame, old_z, os),
        ]:
            ix = f.series_uid.isin(common).to_numpy()
            cohort[name] = metrics(f.loc[ix], zz[ix], ss)
            cohort[name]["validation_threshold_operating_point"] = op(
                ss, val_thresholds[name]
            )
            bins = [(0, 0.10), (0.10, 0.25), (0.25, 0.50), (0.50, 1.0)]
            ratio = es.n_pos_slices / es.n_slices
            small = {}
            for lo, hi in bins:
                use = (ratio > lo) & (ratio <= hi)
                hits = (expit(ss.loc[use, "logit_any"]) >= val_thresholds[name]).sum()
                small[f"({lo}, {hi}]"] = dict(
                    n=int(use.sum()),
                    hits=int(hits),
                    sensitivity=hits / use.sum() if use.any() else None,
                )
            cohort[name]["positive_burden"] = small
        # Identical SOP denominator for a direct slice-level comparison as well.
        new_s = frame[frame.series_uid.isin(common)]
        shared = old_frame.set_index("slice_path").index.get_indexer(new_s.slice_path)
        assert (shared >= 0).all() and old_frame.slice_path.is_unique
        np.testing.assert_array_equal(new_s[LABELS], old_frame.iloc[shared][LABELS])
        np.testing.assert_array_equal(
            new_s.series_uid, old_frame.iloc[shared].series_uid
        )
        cohort["shared_sop_alt_slice_metrics"] = {
            c: measures(new_s[c], old_z[shared, i]) for i, c in enumerate(LABELS)
        }
        cohort["members"] = {
            k: {c: measures(es[c], series.loc[common, f"logit_{c}"]) for c in LABELS}
            for k, series in reduced.items()
        }
        if split == "test":
            pub = PRIOR["cohorts"]["teacher_disjoint"]
            assert len(os) == pub["series"] and cohort["alt"]["slices"] == pub["slices"]
            for c in LABELS:
                for level in ["series", "slice"]:
                    for key in ["auc", "brier", "logloss"]:
                        np.testing.assert_allclose(
                            cohort["alt"]["per_label"][c][level][key],
                            pub["metrics"][c][level][key],
                            atol=1e-12,
                        )
            cohort["paired_any_delta_95ci"] = paired_intervals(es, os)
        rows = []
        for approach in ("rectangular", "alt"):
            for label, levels in cohort[approach]["per_label"].items():
                for level, values in levels.items():
                    rows.append(
                        dict(model=approach, label=label, level=level, **values)
                    )
        pd.DataFrame(rows).to_csv(folder / "classification_metrics.csv", index=False)
        (folder / "summary.json").write_text(
            json.dumps(cohort, indent=2, allow_nan=False) + "\n"
        )
        results["cohorts"][split] = cohort
        es.add_prefix("rect_").join(os.add_prefix("alt_")).to_csv(
            folder / "paired_series.csv"
        )
    if validation_only:
        return
    (OUT / "metrics.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
    print("Verified saved release evidence; wrote", OUT / "metrics.json", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation-only", action="store_true")
    main(parser.parse_args().validation_only)
