"""Linear model vs GAM on a curved relationship — the hero figure.

A straight line cannot bend. On data whose true effect rises, peaks and
then falls, ordinary linear regression is nearly flat and explains
almost nothing of the variation, while a GAM recovers the shape with a
single smooth term and stays just as readable — one curve you can point
at. Run it with:

    python examples/linear_vs_gam.py
    # writes docs/figures/linear_vs_gam.png
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from origam import LinearGAM, l, s

# 1. a curved, non-monotone relationship: a big peak with a later dip -
#    the kind of effect a single slope cannot represent
rng = np.random.default_rng(1)
n = 180
x = np.linspace(0, 10, n)
true = 8.0 * np.exp(-0.5 * ((x - 4.0) / 1.6) ** 2) - 3.0 * np.exp(
    -0.5 * ((x - 8.2) / 0.9) ** 2
)
y = true + rng.normal(scale=0.7, size=n)
X = x.reshape(-1, 1)

grid = np.linspace(0, 10, 400).reshape(-1, 1)
true_grid = 8.0 * np.exp(-0.5 * ((grid[:, 0] - 4.0) / 1.6) ** 2) - 3.0 * np.exp(
    -0.5 * ((grid[:, 0] - 8.2) / 0.9) ** 2
)


def r2(model):
    resid = y - model.predict(X)
    return 1.0 - resid @ resid / ((y - y.mean()) @ (y - y.mean()))


# 2. two models on the same data: a plain linear term, and one smooth
linear = LinearGAM(l(0)).fit(X, y)
gam = LinearGAM(s(0, n_splines=20)).fit(X, y)

# 3. side-by-side: same data, same axes, different model
plt.rcParams.update({"font.size": 12, "axes.titlesize": 13})
fig, (ax_lin, ax_gam) = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
data_c, true_c, lin_c, gam_c = "#9aa4b2", "#c7ccd6", "#d1495b", "#2a9d8f"

for ax in (ax_lin, ax_gam):
    ax.scatter(x, y, s=16, color=data_c, alpha=0.8, label="data", zorder=2)
    ax.plot(grid, true_grid, color=true_c, lw=6, label="true effect", zorder=1)
    ax.set_xlabel("feature x")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

ax_lin.plot(grid, linear.predict(grid), color=lin_c, lw=2.5, label="linear fit")
ax_lin.set_title(f"Linear model — one straight slope  (R² = {r2(linear):.2f})")
ax_lin.set_ylabel("outcome y")
ax_lin.legend(loc="upper right", frameon=False, fontsize=10)

ax_gam.plot(grid, gam.predict(grid), color=gam_c, lw=2.5, label="GAM fit")
ax_gam.set_title(f"GAM — a learned smooth curve  (R² = {r2(gam):.2f})")
ax_gam.legend(loc="upper right", frameon=False, fontsize=10)

fig.suptitle(
    "The same data, two models: a straight line cannot bend — a GAM can",
    fontsize=14,
    y=1.02,
)
fig.tight_layout()
fig.savefig("docs/figures/linear_vs_gam.png", dpi=130, bbox_inches="tight")
print(
    f"wrote docs/figures/linear_vs_gam.png  (linear R²={r2(linear):.2f},"
    f" GAM R²={r2(gam):.2f})"
)
