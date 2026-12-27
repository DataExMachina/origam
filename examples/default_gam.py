"""The default dataset: credit-default classification with a GAM.

LogisticGAM fits the probability of default from the student flag,
the credit card balance, and income. The figures show the partial
dependence in probability units (the fork's `probability=True`,
https://github.com/dswah/pyGAM/issues/426) and the predicted
probability distribution by outcome.

    python examples/default_gam.py
    # writes docs/figures/default_pdep.png and docs/figures/default_fit.png
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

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

# 5. predicted probability by outcome
p = gam.predict_proba(X)[:, 1]
fig, ax = plt.subplots(figsize=(6, 4))
ax.hist(p[y == 0], bins=40, alpha=0.5, label="no default", density=True)
ax.hist(p[y == 1], bins=40, alpha=0.5, label="default", density=True)
ax.set_title("Default: predicted probability by outcome")
ax.set_xlabel("predicted default probability")
ax.set_ylabel("density")
ax.legend()
fig.tight_layout()
fig.savefig("docs/figures/default_fit.png", dpi=130)
print("wrote docs/figures/default_fit.png")
