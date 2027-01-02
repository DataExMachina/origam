"""The chicago dataset: air pollution and daily deaths (NMMAPS).

PoissonGAM models the daily death counts as smooth functions of time,
temperature, PM10, and ozone — the classic pollution-mortality
specification. The figures show the effects of temperature and PM10
with their 95% confidence bands, and the observed vs fitted daily deaths
over time.

    python examples/chicago_gam.py
    # writes docs/figures/chicago_pdep.png and docs/figures/chicago_fit.png
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from origam import PoissonGAM, s
from origam.datasets import chicago

plt.style.use(Path(__file__).with_name("origam.mplstyle"))
green, grey = "#2a9d8f", "#9aa4b2"

X, y = chicago()
gam = PoissonGAM(
    s(0, n_splines=12) + s(1, n_splines=12) + s(2, n_splines=10) + s(3, n_splines=10)
).fit(X, y)


def percent(effect):
    """An effect on the log scale, as a change in the daily deaths."""
    return 100 * np.expm1(effect)


# 1. two effects on one scale: 0 is the average day
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True)
for ax, term, name, unit in (
    (axes[0], 1, "Temperature", "°F"),
    (axes[1], 2, "PM10", "µg/m³ above or below its trend"),
):
    # without the ten most extreme days: beyond, one or two of them make the curve
    grid = np.tile(np.median(X, axis=0), (200, 1))
    grid[:, term] = np.linspace(*np.quantile(X[:, term], [0.001, 0.999]), 200)
    effect, interval = gam.partial_dependence(term, grid, width=0.95)
    ax.axhline(0, color=grey, lw=1, zorder=0)
    ax.fill_between(grid[:, term], *percent(interval).T, color=green, alpha=0.25, lw=0)
    ax.plot(grid[:, term], percent(effect), color=green)
    ax.set_title(name)
    ax.set_xlabel(unit)
axes[0].set_ylabel("change in daily deaths")
axes[0].yaxis.set_major_formatter("{x:.0f}%")
fig.savefig("docs/figures/chicago_pdep.png")
print("wrote docs/figures/chicago_pdep.png")

# 2. observed and fitted daily deaths over time; day 0.5 is January 1, 1994
dates = np.datetime64("1994-01-01") + np.round(X[:, 0] - 0.5).astype("timedelta64[D]")
fig, ax = plt.subplots()
ax.scatter(dates, y, s=6, color=grey, alpha=0.6, lw=0, label="observed")
ax.plot(dates, gam.predict(X), color=green, lw=0.8, label="fitted")
worst = y.argmax()
ax.scatter(dates[worst], y[worst], s=30, color="#4b5563")
ax.annotate(
    f"July 15, 1995, in the heat wave:\n{y[worst]:.0f} deaths",
    (dates[worst], y[worst]),
    xytext=(-10, 4),
    textcoords="offset points",
    ha="right",
    va="top",
)
ax.set_ylim(0, 430)
ax.set_ylabel("deaths per day")
legend = ax.legend(loc="upper right", markerscale=3)
legend.legend_handles[1].set_linewidth(2.5)
fig.savefig("docs/figures/chicago_fit.png")
print("wrote docs/figures/chicago_fit.png")
