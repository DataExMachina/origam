"""The ISLR `Wage` dataset (the 2003-2009 Mid-Atlantic survey): a GAM
for wage.

year and age enter as smooth terms, education as a factor term. The
figures show each smooth's partial dependence and the predicted vs
observed wages.

    python examples/wage_gam.py
    # writes docs/figures/wage_pdep.png and docs/figures/wage_fit.png
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from origam import LinearGAM, f, s
from origam.datasets import wage

X, y = wage()

gam = LinearGAM(s(0, n_splines=12) + s(1, n_splines=8) + f(2)).fit(X, y)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, term, label in ((axes[0], 0, "year"), (axes[1], 1, "age")):
    grid = gam.generate_X_grid(term)
    pdep = gam.partial_dependence(term, grid)
    ax.plot(grid[:, term], pdep)
    ax.set_xlabel(label)
    ax.set_ylabel("partial contribution to wage")
fig.tight_layout()
fig.savefig("docs/figures/wage_pdep.png", dpi=130)
print("wrote docs/figures/wage_pdep.png")

# 5. predicted vs observed wages
y_fit = gam.predict(X)
fig, ax = plt.subplots(figsize=(5, 5))
ax.scatter(y, y_fit, alpha=0.3)
lo, hi = float(y.min()), float(y.max())
ax.plot([lo, hi], [lo, hi], color="red")
ax.set_title("Wage: predicted vs observed")
ax.set_xlabel("observed wage")
ax.set_ylabel("predicted wage")
fig.tight_layout()
fig.savefig("docs/figures/wage_fit.png", dpi=130)
print("wrote docs/figures/wage_fit.png")
