from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_wine
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import benchmark as b

ROOT = Path(__file__).parent / "results"


def test_same_disjoint_folds():
    x, y = load_wine(return_X_y=True)
    valid_rows = []
    for train, valid in b.partitions(x, y):
        assert set(train).isdisjoint(valid)
        assert len(train) + len(valid) == len(x)
        assert set(y[valid]) == set(y)
        valid_rows.extend(valid)
    assert sorted(valid_rows) == list(range(178))


def test_scaling_is_inside_pipeline():
    for name in [b.REFERENCE, "5-nearest neighbors"]:
        model = b.candidates()[name]
        assert isinstance(model, Pipeline)
        assert isinstance(model[0], StandardScaler)
        assert not hasattr(model[0], "mean_")


def test_stored_predictions_and_metrics():
    data = pd.read_csv(ROOT / "predictions.csv")
    folds = pd.read_csv(ROOT / "folds.csv").set_index(["model", "fold"])
    x, y = load_wine(return_X_y=True)
    expected = b.partitions(x, y)
    assert len(data) == 178*6 and len(folds) == 30
    assert set(data.model) == set(b.candidates())
    for key, group in data.groupby(["model", "fold"]):
        train, valid = expected[key[1]-1]
        assert sorted(group.row) == sorted(valid)
        np.testing.assert_array_equal(y[group.row], group.actual)
        p = group[["p0","p1","p2"]].to_numpy()
        np.testing.assert_allclose(p.sum(axis=1), 1)
        np.testing.assert_array_equal(p.argmax(axis=1), group.predicted)
        if key[0] == "Prior baseline":
            np.testing.assert_allclose(p[0], np.bincount(y[train])/len(train))
        row = folds.loc[key]
        assert row.accuracy == pytest.approx((group.actual == group.predicted).mean())
        assert row.macro_f1 == pytest.approx(f1_score(group.actual, group.predicted, average="macro"))
        assert row.auc == pytest.approx(roc_auc_score(group.actual, p, multi_class="ovr"))
    summary = pd.read_csv(ROOT / "summary.csv", index_col=0).sort_index()
    groups = folds.groupby(level=0)
    for metric, field in [("macro_f1","f1_mean"),("accuracy","accuracy_mean"),("auc","auc_mean")]:
        np.testing.assert_allclose(summary[field], groups[metric].mean())
    np.testing.assert_allclose(summary.f1_sd, groups.macro_f1.std())


def test_fresh_run(tmp_path):
    b.run(tmp_path)
    assert (tmp_path / "diagnostics.png").stat().st_size > 10000
    imp = pd.read_csv(tmp_path / "importance.csv")
    assert set(imp.feature) == set(load_wine().feature_names)
    scores = pd.read_csv(tmp_path / "summary.csv", index_col=0)
    assert len(scores) == 6 and scores.loc[b.REFERENCE, "f1_mean"] > .90
    assert scores.loc["Prior baseline", "auc_mean"] == pytest.approx(.5)
