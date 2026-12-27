"""The chicago dataset: air pollution and daily deaths (NMMAPS).

PoissonGAM models the daily death counts as smooth functions of time,
temperature, PM10, and ozone — the classic pollution-mortality
specification. The figures show the temperature and PM10 partial
dependence and the observed vs fitted daily deaths over time.

    python examples/chicago_gam.py
    # writes docs/figures/chicago_pdep.png and docs/figures/chicago_fit.png
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from origam import PoissonGAM, s
from origam.datasets import chicago

X, y = chicago()
gam = PoissonGAM(
    s(0, n_splines=12) + s(1, n_splines=12) + s(2, n_splines=10) + s(3, n_splines=10)
).fit(X, y)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, term, label in ((axes[0], 1, "temperature (F)"), (axes[1], 2, "PM10")):
    grid = gam.generate_X_grid(term)
    pdep = gam.partial_dependence(term, grid)
    ax.plot(grid[:, term], pdep)
    ax.set_xlabel(label)
    ax.set_ylabel("partial contribution to deaths")
fig.tight_layout()
fig.savefig("docs/figures/chicago_pdep.png", dpi=130)
print("wrote docs/figures/chicago_pdep.png")

# 5. observed and fitted daily deaths over time
y_fit = gam.predict(X)
fig, ax = plt.subplots(figsize=(10, 4))
ax.scatter(X[:, 0], y, s=6, alpha=0.4, label="observed")
ax.plot(X[:, 0], y_fit, color="red", label="fitted")
ax.set_title("Chicago: daily deaths, observed and fitted")
ax.set_xlabel("day")
ax.set_ylabel("deaths")
ax.legend()
fig.tight_layout()
fig.savefig("docs/figures/chicago_fit.png", dpi=130)
print("wrote docs/figures/chicago_fit.png")
