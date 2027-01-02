"""The default dataset: credit-default classification with a GAM.

LogisticGAM fits the probability of default from the student flag,
the credit card balance, and income. The figure shows the predicted
probability against the balance, for students and for the others, with
its 95% confidence band and the default rates observed in the data.

    python examples/default_gam.py
    # writes docs/figures/default_risk.png
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from origam import LogisticGAM, f, s
from origam.datasets import default

plt.style.use(Path(__file__).with_name("origam.mplstyle"))

X, y = default()
gam = LogisticGAM(f(0) + s(1, n_splines=10) + s(2, n_splines=10)).fit(X, y)

balance = np.linspace(0, 2500, 300)
step = 250  # the observed rates are means over steps of $250

fig, ax = plt.subplots()
for flag, name, color, side in (
    (0, "not a student", "#4b5563", -1),
    (1, "student", "#2a9d8f", 1),
):
    group = X[:, 0] == flag
    # the same person at every balance: the median income of the group
    grid = np.column_stack(
        [
            np.full_like(balance, flag),
            balance,
            np.full_like(balance, np.median(X[group, 2])),
        ]
    )
    low, high = gam.confidence_intervals(grid, width=0.95).T
    ax.fill_between(balance, low, high, color=color, alpha=0.25, lw=0)
    risk = gam.predict_proba(grid)[:, 1]
    ax.plot(balance, risk, color=color)
    ax.annotate(
        name,
        (np.interp(0.5, risk, balance), 0.5),
        xytext=(side * 42, 0),
        textcoords="offset points",
        ha="right" if side < 0 else "left",
        va="center",
        fontweight="bold",
    )

    for start in np.arange(0, 2500, step):
        bin_ = group & (X[:, 1] >= start) & (X[:, 1] < start + step)
        if bin_.sum() >= 30:  # a rate over a few people says nothing
            ax.scatter(
                X[bin_, 1].mean(), y[bin_].mean(), s=50, color=color, ec="w", zorder=3
            )

ax.plot([], [], color="#9aa4b2", label="model, with its 95% band")
ax.scatter([], [], s=50, color="#9aa4b2", label="rate observed in the data")
ax.set_xlim(0, 2500)
ax.set_ylim(-0.01, 1.01)
ax.xaxis.set_major_formatter("${x:,.0f}")
ax.yaxis.set_major_formatter(lambda p, _: f"{p:.0%}")
ax.set_xlabel("credit card balance")
ax.set_ylabel("probability of default")
ax.legend(loc="upper left")
fig.savefig("docs/figures/default_risk.png")
print("wrote docs/figures/default_risk.png")
