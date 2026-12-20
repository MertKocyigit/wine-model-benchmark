# Wine recognition · Comparing six classifiers

Can a simple scaled linear model compete with ensembles on a small three-class problem? On this split, logistic regression produced the highest mean macro F1. The gap of 0.0045 to the random forest is small relative to the fold-to-fold variation. A larger independent dataset would be needed to establish an advantage.

## Results

Mean of five validation scores. Macro F1 gives each class equal weight. The last column averages one-vs-rest AUC across classes within each fold, then across folds.

| Model | Macro F1 | Fold SD | Accuracy | ROC AUC |
| --- | ---: | ---: | ---: | ---: |
| Logistic regression | 0.9829 | 0.0156 | 0.9833 | 1.0000 |
| Random forest | 0.9784 | 0.0219 | 0.9775 | 0.9988 |
| Gaussian naive Bayes | 0.9732 | 0.0265 | 0.9719 | 0.9987 |
| 5-nearest neighbors | 0.9721 | 0.0200 | 0.9717 | 0.9955 |
| Decision tree | 0.8960 | 0.0404 | 0.8932 | 0.9193 |
| Class prior baseline | 0.1901 | 0.0058 | 0.3990 | 0.5000 |

[Fold scores](results/folds.csv) · [Out-of-fold probabilities](results/predictions.csv) · [Summary](results/summary.csv) · [Execution environment](results/environment.json)

## Design

The [UCI Wine dataset](https://archive.ics.uci.edu/dataset/109/wine) ships with scikit-learn. The target identifies one of three cultivars. The input has 13 chemical measurements across 178 samples. No downloads or private data are needed.

- Use the same five stratified folds for every estimator, shuffled with seed 42.
- Fit the scaler inside the training fold for logistic regression and nearest neighbors. The other estimators use the original units.
- Fit the class prior on training labels only. Leave all hyperparameters fixed. Use macro F1 for the comparison.
- Pool the held-out probabilities for the diagnostic curves below. A perfect within-fold ranking can coexist with mistakes under the largest-probability decision rule. The pooled curves combine scores from different fitted models.
- For the logistic regression diagnostic, shuffle one validation column ten times per fold. Report the mean decrease in macro F1 and the standard deviation of the five mean decreases.

![Out-of-fold ROC curves and permutation importance for logistic regression](results/diagnostics.png)

Shuffling proline had the largest average effect, reducing macro F1 by about 0.0705. Correlated features may substitute for one another. These [importance values](results/importance.csv) describe model dependence and cannot establish causality.

The folds share training observations. Their standard deviations describe variability across splits. They are unsuitable as independent confidence intervals. No separate test set was used after model comparison.

## Run locally

Use Python 3.12 or 3.13 from the repository root.

```bash
python -m venv .venv
# PowerShell: .\.venv\Scripts\Activate.ps1
# macOS and Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
```

Run `python benchmark.py --output local-results` to reproduce the experiment without changing the published files. The tests check the stored predictions independently and run a fresh comparison.
