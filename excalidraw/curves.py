"""The curves of the three drawings, fitted with origam. Writes curves.json.

uv run --no-sync python <this folder>/curves.py    # from the origam repo
"""

import json
from pathlib import Path

import numpy as np

from origam import LinearGAM, f, s
from origam.datasets import wage


def points(x, y):
    return [[round(float(a), 4), round(float(b), 4)] for a, b in zip(x, y)]


curves = {}

# gam-additive: the three effects of the wage example
X, y = wage()
gam = LinearGAM(s(0, n_splines=5) + s(1, n_splines=8) + f(2))
gam.gridsearch(X, y, progress=False)
for term, name in ((0, "year"), (1, "age")):
    grid = gam.generate_X_grid(term, n=200)
    curves[name] = points(grid[:, term], gam.partial_dependence(term, grid))
levels = np.column_stack([np.full(5, 2006.0), np.full(5, 42.0), np.arange(5)])
curves["education"] = points(range(5), gam.partial_dependence(2, levels))

# smoothing-lam: one set of points, three values of lam
rng = np.random.default_rng(3)
x = np.sort(rng.uniform(0, 10, 26))
y = np.sin(0.75 * x) + rng.normal(0, 0.33, 26)
grid = np.linspace(x.min(), x.max(), 400)
search = LinearGAM(s(0, n_splines=18))
search.gridsearch(x[:, None], y, lam=np.logspace(-4, 5, 60), progress=False)
curves["lam_points"] = points(x, y)
for name, lam in (("small", 1e-4), ("right", search.lam[0][0]), ("large", 1e6)):
    fit = LinearGAM(s(0, n_splines=18, lam=lam)).fit(x[:, None], y)
    curves[f"lam_{name}"] = points(grid, fit.predict(grid[:, None]))
    print(f"lam {name}: {lam:.3g}, {fit.statistics_['edof']:.1f} degrees of freedom")

# intervals: 60 points, 3 of them out of the 95% prediction band
rng = np.random.default_rng(7)
x = np.sort(rng.uniform(0, 10, 60))
y = 1.1 * np.sin(0.62 * x) + 0.12 * x + rng.normal(0, 0.36, 60)
gam = LinearGAM(s(0, n_splines=10)).gridsearch(x[:, None], y, progress=False)
low, high = gam.prediction_intervals(x[:, None], width=0.95).T
print(f"{((y < low) | (y > high)).sum()} of 60 points out of the prediction band")
grid = np.linspace(x.min(), x.max(), 120)
curves["band_points"] = points(x, y)
curves["band_mean"] = points(grid, gam.predict(grid[:, None]))
for name, method in (
    ("confidence", gam.confidence_intervals),
    ("prediction", gam.prediction_intervals),
):
    low, high = method(grid[:, None], width=0.95).T
    curves[f"{name}_low"], curves[f"{name}_high"] = (
        points(grid, low),
        points(grid, high),
    )

Path(__file__).with_name("curves.json").write_text(json.dumps(curves) + "\n")
print("wrote curves.json")
