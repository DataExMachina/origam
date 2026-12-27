"""The default dataset: credit-default classification with a GAM.

LogisticGAM fits the probability of default from the student flag,
the credit card balance, and income. The figures show the partial
dependence in probability units (the fork's `probability=True`,
https://github.com/dswah/pyGAM/issues/426) and the estimated
probability density by class.

    python examples/default_gam.py
    # writes docs/figures/default_pdep.png and docs/figures/default_fit.png
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde

from origam import LogisticGAM, f, s
from origam.datasets import default

X, y = default()
gam = LogisticGAM(f(0) + s(1, n_splines=10) + s(2, n_splines=10)).fit(X, y)

fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
for ax, term, label in (
    (axes[0], 0, "student"),
    (axes[1], 1, "balance"),
    (axes[2], 2, "income"),
):
    grid = gam.generate_X_grid(term)
    pdep = gam.partial_dependence(term, grid, probability=True)
    ax.plot(grid[:, term], pdep)
    ax.set_xlabel(label)
    ax.set_ylabel("default probability")
fig.tight_layout()
fig.savefig("docs/figures/default_pdep.png", dpi=130)
print("wrote docs/figures/default_pdep.png")

# 5. estimated probability density by class
p = gam.predict_proba(X)[:, 1]
grid = np.linspace(0, 1, 200)
fig, ax = plt.subplots(figsize=(7, 4))
for label, mask in (("no default", y == 0), ("default", y == 1)):
    density = gaussian_kde(p[mask])(grid)
    ax.plot(grid, density, label=label)
    ax.fill_between(grid, density, alpha=0.2)
ax.set_title("Default: estimated probability by class")
ax.set_xlabel("predicted P(default)")
ax.set_ylabel("density")
ax.legend()
fig.tight_layout()
fig.savefig("docs/figures/default_fit.png", dpi=130)
print("wrote docs/figures/default_fit.png")
