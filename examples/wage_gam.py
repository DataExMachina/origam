"""The ISLR `Wage` dataset (the 2003-2009 Mid-Atlantic survey): a GAM
for wage.

year and age enter as smooth terms, education as a factor term. The
figures show the effect of each term with its 95% confidence interval,
and the observed vs predicted wages, binned by predicted-wage decile.

    python examples/wage_gam.py
    # writes docs/figures/wage_pdep.png and docs/figures/wage_fit.png
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from origam import LinearGAM, f, s
from origam.datasets import wage

plt.style.use(Path(__file__).with_name("origam.mplstyle"))
green, grey = "#2a9d8f", "#9aa4b2"

X, y = wage()

# the survey has seven years: five splines are enough for a trend
gam = LinearGAM(s(0, n_splines=5) + s(1, n_splines=8) + f(2)).fit(X, y)

# 1. the three effects, on one scale: 0 is the average wage
fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.3), sharey=True)
for ax, term, name in ((axes[0], 0, "Year"), (axes[1], 1, "Age")):
    grid = gam.generate_X_grid(term)
    effect, interval = gam.partial_dependence(term, grid, width=0.95)
    ax.fill_between(grid[:, term], *interval.T, color=green, alpha=0.25, lw=0)
    ax.plot(grid[:, term], effect, color=green)
    ax.set_title(name)
axes[0].set_xticks([2004, 2006, 2008])
axes[1].set_xticks([20, 40, 60, 80])

levels = ["no HS", "HS", "some coll.", "college", "advanced"]
grid = np.zeros((5, 3))
grid[:, 2] = np.arange(5)
effect, interval = gam.partial_dependence(2, grid, width=0.95)
axes[2].vlines(grid[:, 2], *interval.T, color=green, lw=6, alpha=0.3)
axes[2].scatter(grid[:, 2], effect, s=45, color=green, zorder=3)
axes[2].set_xticks(grid[:, 2], levels, rotation=40, ha="right")
axes[2].set_xlim(-0.5, 4.5)
axes[2].set_title("Education")

for ax in axes:
    ax.axhline(0, color=grey, lw=1, zorder=0)
axes[0].set_ylabel("effect on the wage ($1,000s)")
fig.savefig("docs/figures/wage_pdep.png")
print("wrote docs/figures/wage_pdep.png")

# 2. observed vs predicted wages, by decile of predicted wage
y_fit = gam.predict(X)
decile = np.digitize(y_fit, np.quantile(y_fit, np.linspace(0, 1, 11))[1:-1])
groups = [y[decile == d] for d in range(10)]
predicted = np.array([y_fit[decile == d].mean() for d in range(10)])
observed = np.array([group.mean() for group in groups])
margin = 1.96 * np.array([group.std(ddof=1) / len(group) ** 0.5 for group in groups])

fig, ax = plt.subplots()
ax.axline((110, 110), slope=1, color=grey, lw=1.5, label="observed = predicted")
ax.vlines(predicted, observed - margin, observed + margin, color=green, lw=6, alpha=0.3)
ax.scatter(
    predicted,
    observed,
    s=45,
    color=green,
    zorder=3,
    label="decile, with its 95% margin",
)
ax.set_xlabel("mean predicted wage ($1,000s)")
ax.set_ylabel("mean observed wage ($1,000s)")
ax.legend()
fig.savefig("docs/figures/wage_fit.png")
print("wrote docs/figures/wage_fit.png")
