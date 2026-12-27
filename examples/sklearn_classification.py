"""LogisticGAM under scikit-learn cross-validation.

cross_val_score scores the classifier with the ROC AUC across
stratified folds; cross_val_predict collects out-of-fold probabilities
for the ROC curve, so the figure reflects generalization, not the
training fit.

    python examples/sklearn_classification.py
    # writes docs/figures/sklearn_roc.png
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.model_selection import cross_val_score

from origam import LogisticGAM, f, s
from origam.datasets import default

X, y = default()
gam = LogisticGAM(f(0) + s(1, n_splines=10) + s(2, n_splines=10))

# 1. ROC AUC across stratified folds
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
auc = cross_val_score(gam, X, y, cv=cv, scoring="roc_auc")
print("ROC AUC per fold:", np.round(auc, 3))

# 2. out-of-fold probabilities, then the ROC curve
p = cross_val_predict(gam, X, y, cv=cv, method="predict_proba")[:, 1]
fpr, tpr, _ = roc_curve(y, p)
fig, ax = plt.subplots(figsize=(5, 5))
ax.plot(fpr, tpr, label=f"out-of-fold ROC (mean AUC {auc.mean():.3f})")
ax.plot([0, 1], [0, 1], color="red")
ax.set_title("Default: ROC under cross-validation")
ax.set_xlabel("false positive rate")
ax.set_ylabel("true positive rate")
ax.legend()
fig.tight_layout()
fig.savefig("docs/figures/sklearn_roc.png", dpi=130)
print("wrote docs/figures/sklearn_roc.png")
