"""Linear model vs GAM on a curved relationship — the hero figure.

A straight line cannot bend. On data whose true effect rises, peaks and
then falls, ordinary linear regression misses the shape and explains a
quarter of the variation, while a GAM recovers it with a single smooth
term and stays just as readable — one curve you can point at. Run it
with:

    python examples/linear_vs_gam.py
    # writes docs/figures/linear_vs_gam.png
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from origam import LinearGAM, l, s

plt.style.use(Path(__file__).with_name("origam.mplstyle"))


def true_effect(x):
    """A big peak with a later dip: no single slope can represent it."""
    return 8.0 * np.exp(-0.5 * ((x - 4.0) / 1.6) ** 2) - 3.0 * np.exp(
        -0.5 * ((x - 8.2) / 0.9) ** 2
    )


# 1. a curved, non-monotone relationship
rng = np.random.default_rng(1)
x = np.linspace(0, 10, 180)
y = true_effect(x) + rng.normal(scale=0.7, size=180)
X = x.reshape(-1, 1)

# 2. two models on the same data: a plain linear term, and one smooth
linear = LinearGAM(l(0)).fit(X, y)
gam = LinearGAM(s(0, n_splines=20)).fit(X, y)


def r2(model):
    resid = y - model.predict(X)
    return 1.0 - resid @ resid / ((y - y.mean()) @ (y - y.mean()))


# 3. side by side: same data, same axes, different model
grid = np.linspace(0, 10, 400).reshape(-1, 1)
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True)
for ax, model, name, color in (
    (axes[0], linear, "Linear model", "#d1495b"),
    (axes[1], gam, "GAM", "#2a9d8f"),
):
    ax.plot(grid, true_effect(grid), color="#c7ccd6", lw=7, label="true effect")
    ax.scatter(x, y, s=12, color="#9aa4b2", alpha=0.8, zorder=2)
    ax.plot(grid, model.predict(grid), color=color, label="fit")
    ax.set_title(f"{name}, R² = {r2(model):.2f}")
    ax.set_xlabel("feature x")
    ax.legend()
axes[0].set_ylabel("outcome y")
fig.savefig("docs/figures/linear_vs_gam.png")
print("wrote docs/figures/linear_vs_gam.png")
