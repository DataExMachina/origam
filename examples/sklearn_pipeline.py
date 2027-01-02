"""origam estimators inside a scikit-learn pipeline.

Pipeline plugs StandardScaler and LinearGAM together, GridSearchCV
tunes the smoothing strength through the ``gam__lam`` route, and
cross_val_score scores the best pipeline with R-squared across folds.
The scaler demonstrates the plumbing: B-splines are scale-adaptive, so
it changes nothing statistically. The error bars are the 95% confidence
interval of the observed mean in each decile.

    python examples/sklearn_pipeline.py
    # writes docs/figures/sklearn_pipeline_fit.png
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from origam import LinearGAM, s

plt.style.use(Path(__file__).with_name("origam.mplstyle"))

# 1. the diabetes regression data (442 samples, 10 features)
X, y = load_diabetes(return_X_y=True)

# 2. one smooth term per feature
terms = s(0, n_splines=12)
for i in range(1, X.shape[1]):
    terms = terms + s(i, n_splines=12)

# 3. pipeline: scaler + GAM, tuned through the gam__lam route
pipe = Pipeline([("scale", StandardScaler()), ("gam", LinearGAM(terms))])
grid = GridSearchCV(pipe, {"gam__lam": [0.1, 1.0, 10.0, 100.0]}, cv=5)
grid.fit(X, y)
print("best lam:", grid.best_params_["gam__lam"])

# 4. R-squared of the best pipeline across folds
scores = cross_val_score(grid.best_estimator_, X, y, cv=5, scoring="r2")
print("cross-validated R2 per fold:", np.round(scores, 3))

# 5. observed vs predicted, binned by predicted decile
y_fit = grid.predict(X)
edges = np.quantile(y_fit, np.linspace(0, 1, 11))
idx = np.digitize(y_fit, edges[1:-1])
pred = np.array([y_fit[idx == b].mean() for b in range(10)])
obs = np.array([y[idx == b].mean() for b in range(10)])

# the 95% confidence interval of the observed mean in each decile
n = np.array([(idx == b).sum() for b in range(10)])
sd = np.array([y[idx == b].std(ddof=1) for b in range(10)])
obs_err = 1.96 * sd / np.sqrt(n)

fig, ax = plt.subplots(figsize=(5, 5))
ax.scatter(pred, obs)
ax.errorbar(
    pred,
    obs,
    yerr=obs_err,
    fmt="none",
    ecolor="#9aa4b2",
    capsize=3,
    label="observed 95% CI",
)
lo = float(min(pred.min(), obs.min()))
hi = float(max(pred.max(), obs.max()))
ax.plot([lo, hi], [lo, hi], color="red")
ax.set_title("Diabetes: observed vs predicted")
ax.set_xlabel("mean predicted score in decile")
ax.set_ylabel("mean observed score in decile")
ax.legend()
fig.tight_layout()
fig.savefig("docs/figures/sklearn_pipeline_fit.png", dpi=130)
print("wrote docs/figures/sklearn_pipeline_fit.png")
