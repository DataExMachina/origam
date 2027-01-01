"""Basic regression example using origam.

Generate synthetic nonlinear data, fit a GAM, predict on a fine grid,
and plot the fit and its 95% confidence band against the data and the
true curve. Run it with:

    python examples/basic_gam_regression.py
    # writes docs/figures/basic_gam_fit.png
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from origam import LinearGAM, s

plt.style.use(Path(__file__).with_name("origam.mplstyle"))

# 1. generate synthetic nonlinear data
rng = np.random.default_rng(0)
X = np.linspace(0, 5, 100)
y = np.sin(X) + rng.normal(scale=0.2, size=100)
X = X.reshape(-1, 1)

# 2. fit a GAM: one smooth term s(0) on the single feature
gam = LinearGAM(s(0, n_splines=20)).fit(X, y)

# 3. predict on a fine grid, with the uncertainty of the curve
X_pred = np.linspace(0, 5, 200).reshape(-1, 1)
y_pred = gam.predict(X_pred)
low, high = gam.confidence_intervals(X_pred, width=0.95).T

# 4. plot the fit against the data and the true curve
fig, ax = plt.subplots()
ax.plot(X_pred, np.sin(X_pred), color="#c7ccd6", lw=7, label="true curve, sin(x)")
ax.scatter(X, y, s=20, color="#9aa4b2", label="data")
ax.fill_between(
    X_pred[:, 0], low, high, color="#2a9d8f", alpha=0.25, lw=0, label="95% band"
)
ax.plot(X_pred, y_pred, color="#2a9d8f", label="GAM fit")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.legend()
fig.savefig("docs/figures/basic_gam_fit.png")
print("wrote docs/figures/basic_gam_fit.png")
