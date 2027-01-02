"""LogisticGAM under scikit-learn cross-validation.

cross_val_score scores the classifier with the ROC AUC across
stratified folds; cross_val_predict collects out-of-fold probabilities
for the ROC curve, so the figure reflects generalization, not the
training fit. The band is the central 95% of the per-fold ROC curves.

    python examples/sklearn_classification.py
    # writes docs/figures/sklearn_roc.png
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.base import clone
from sklearn.metrics import roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score

from origam import LogisticGAM, f, s
from origam.datasets import default

plt.style.use(Path(__file__).with_name("origam.mplstyle"))

X, y = default()
gam = LogisticGAM(f(0) + s(1, n_splines=10) + s(2, n_splines=10))

# 1. ROC AUC across stratified folds
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
auc = cross_val_score(gam, X, y, cv=cv, scoring="roc_auc")
print("ROC AUC per fold:", np.round(auc, 3))

# 2. out-of-fold probabilities, then the ROC curve
p = cross_val_predict(gam, X, y, cv=cv, method="predict_proba")[:, 1]
fpr, tpr, _ = roc_curve(y, p)

# 3. per-fold ROC curves: the central 95% band across folds
mean_fpr = np.linspace(0, 1, 100)
fold_tprs = []
for train, test in cv.split(X, y):
    fold = clone(gam).fit(X[train], y[train])
    fpr_f, tpr_f, _ = roc_curve(y[test], fold.predict_proba(X[test])[:, 1])
    fold_tprs.append(np.interp(mean_fpr, fpr_f, tpr_f))
low, high = np.percentile(fold_tprs, [2.5, 97.5], axis=0)

fig, ax = plt.subplots(figsize=(5, 5))
ax.fill_between(
    mean_fpr,
    low,
    high,
    color="#2a9d8f",
    alpha=0.25,
    lw=0,
    label="95% of folds",
)
ax.plot(fpr, tpr, label=f"out-of-fold ROC (mean AUC {auc.mean():.3f})")
ax.plot([0, 1], [0, 1], color="red")
ax.set_title("Default: ROC under cross-validation")
ax.set_xlabel("false positive rate")
ax.set_ylabel("true positive rate")
ax.legend()
fig.tight_layout()
fig.savefig("docs/figures/sklearn_roc.png", dpi=130)
print("wrote docs/figures/sklearn_roc.png")
