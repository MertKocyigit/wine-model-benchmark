"""Compare six pre-specified classifiers on identical out-of-fold samples."""
import argparse
import json
import platform
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.datasets import load_wine
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42
FOLDS = 5
REFERENCE = "Logistic regression"


def candidates():
    return {
        "Prior baseline": DummyClassifier(strategy="prior"),
        REFERENCE: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "5-nearest neighbors": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "Gaussian naive Bayes": GaussianNB(),
        "Decision tree": DecisionTreeClassifier(random_state=SEED),
        "Random forest": RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=1),
    }


def partitions(x, y):
    return list(StratifiedKFold(FOLDS, shuffle=True, random_state=SEED).split(x, y))


def evaluate():
    wine = load_wine()
    x, y = wine.data, wine.target
    splits = partitions(x, y)
    metrics, samples, effects = [], [], []
    for name, estimator in candidates().items():
        for fold, (train, valid) in enumerate(splits, 1):
            model = clone(estimator).fit(x[train], y[train])
            scores = model.predict_proba(x[valid])
            pred = model.classes_[scores.argmax(axis=1)]
            metrics.append(dict(model=name, fold=fold, accuracy=accuracy_score(y[valid], pred),
                                macro_f1=f1_score(y[valid], pred, average="macro", zero_division=0),
                                auc=roc_auc_score(y[valid], scores, multi_class="ovr", average="macro")))
            for i, idx in enumerate(valid):
                samples.append(dict(model=name, fold=fold, row=idx, actual=y[idx], predicted=pred[i],
                                    p0=scores[i, 0], p1=scores[i, 1], p2=scores[i, 2]))
            if name == REFERENCE:
                perm = permutation_importance(model, x[valid], y[valid], scoring="f1_macro",
                                              n_repeats=10, random_state=SEED+fold)
                effects.append(perm.importances_mean)
    folds = pd.DataFrame(metrics)
    summary = folds.groupby("model").agg(
        f1_mean=("macro_f1", "mean"), f1_sd=("macro_f1", "std"),
        accuracy_mean=("accuracy", "mean"), auc_mean=("auc", "mean")
    ).sort_values("f1_mean", ascending=False)
    importance = pd.DataFrame({"feature": wine.feature_names, "mean_drop": np.mean(effects, axis=0),
                               "fold_sd": np.std(effects, axis=0, ddof=1)}).sort_values("mean_drop")
    return summary, folds, pd.DataFrame(samples), importance


def plot(predictions, importance, output):
    fig, (roc, bars) = plt.subplots(1, 2, figsize=(12, 5))
    fig.subplots_adjust(left=.07, right=.97, wspace=.62, top=.75, bottom=.17)
    fig.text(.07,.90,"Wine recognition   /   Logistic regression", size=18, weight="bold", color="#173347")
    fig.text(.07,.83,"Held-out predictions from five stratified folds   ·   178 samples   ·   13 features", color="#456577")
    data = predictions[predictions.model == REFERENCE]
    roc.plot([0, 1], [0, 1], "--", color="#98aeba")
    for i, color in enumerate(["#00796B", "#BC4B2D", "#314882"]):
        fpr, tpr, _ = roc_curve(data.actual == i, data[f"p{i}"])
        roc.step(fpr, tpr, where="post", label=f"Class {i}", color=color, lw=2, alpha=.85)
    roc.set(xlabel="False positive rate", ylabel="True positive rate", title="One class vs the other two")
    roc.legend(frameon=False, loc="lower right")
    top = importance.tail(7)
    bars.barh(top.feature.str.replace("od280/od315_of_diluted_wines", "OD280/OD315").str.replace("_"," "),
              top.mean_drop, xerr=top.fold_sd, color="#097B71", ecolor="#173347", capsize=3)
    bars.axvline(0, color="#173347", lw=.9)
    bars.set(xlabel="Mean decrease in macro F1 ± fold SD", title="Seven largest permutation effects")
    for ax in (roc, bars):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=9)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    summary, folds, pred, importance = evaluate()
    summary.to_csv(out / "summary.csv")
    for filename, data in [("folds", folds), ("predictions", pred), ("importance", importance)]:
        data.to_csv(out / f"{filename}.csv", index=False)
    plot(pred, importance, out / "diagnostics.png")
    metadata = dict(seed=SEED, folds=FOLDS, python=platform.python_version(),
                    numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__)
    (out / "environment.json").write_text(json.dumps(metadata, indent=2)+"\n", encoding="utf8")
    print(summary.round(4).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("results"))
    run(parser.parse_args().output)
