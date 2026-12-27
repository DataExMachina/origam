"""Basic regression example using origam.

Generate synthetic nonlinear data, fit a GAM, predict on a fine grid,
and plot the fit against the data. Run it with:

    python examples/basic_gam_regression.py
    # writes docs/figures/basic_gam_fit.png
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from origam import LinearGAM, s

# 1. generate synthetic nonlinear data
rng = np.random.default_rng(0)
X = np.linspace(0, 5, 100)
y = np.sin(X) + rng.normal(scale=0.2, size=100)
X = X.reshape(-1, 1)

# 2. fit a GAM: one smooth term s(0) on the single feature
gam = LinearGAM(s(0, n_splines=20)).fit(X, y)

# 3. predict on a fine grid
X_pred = np.linspace(0, 5, 200).reshape(-1, 1)
y_pred = gam.predict(X_pred)

# 4. plot the fit against the data
fig, ax = plt.subplots(figsize=(7, 4))
ax.scatter(X, y, alpha=0.6, label="Data")
ax.plot(X_pred, y_pred, color="red", label="GAM fit")
ax.set_title("Basic GAM regression with origam")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.legend()
fig.tight_layout()
fig.savefig("docs/figures/basic_gam_fit.png", dpi=130)
print("wrote docs/figures/basic_gam_fit.png")
