"""The ISLR `Wage` dataset (the 2003-2009 Mid-Atlantic survey): a GAM
for wage.

year and age enter as smooth terms, education as a factor term. The
figures show each smooth's partial dependence and the observed vs
predicted wages, binned by predicted-wage decile.

    python examples/wage_gam.py
    # writes docs/figures/wage_pdep.png and docs/figures/wage_fit.png
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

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

# 5. observed vs predicted wages, by decile of predicted wage
y_fit = gam.predict(X)
edges = np.quantile(y_fit, np.linspace(0, 1, 11))
idx = np.digitize(y_fit, edges[1:-1])
pred = np.array([y_fit[idx == b].mean() for b in range(10)])
obs = np.array([y[idx == b].mean() for b in range(10)])
fig, ax = plt.subplots(figsize=(5, 5))
ax.scatter(pred, obs)
lo = float(min(pred.min(), obs.min()))
hi = float(max(pred.max(), obs.max()))
ax.plot([lo, hi], [lo, hi], color="red")
ax.set_title("Wage: observed vs predicted, by decile")
ax.set_xlabel("mean predicted wage in decile")
ax.set_ylabel("mean observed wage in decile")
fig.tight_layout()
fig.savefig("docs/figures/wage_fit.png", dpi=130)
print("wrote docs/figures/wage_fit.png")
