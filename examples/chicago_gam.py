"""The chicago dataset: air pollution and daily deaths (NMMAPS).

PoissonGAM models the daily death counts as smooth functions of time,
temperature, PM10, and ozone — the classic pollution-mortality
specification. The figure shows the temperature and PM10 partial
dependence.

    python examples/chicago_gam.py
    # writes docs/figures/chicago_pdep.png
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
