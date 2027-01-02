# origam : `by=` et `fit_fs` ne dépendent plus des unités

Tu travailles à la racine du dépôt `origam`. Fais les PR ci-dessous. Les règles d'`AGENTS.md` s'appliquent.

Point de départ : `main` = `eb0b39d`. Toutes les PR de la version précédente de ce fichier y sont, sauf la 8. Mets d'abord ton `main` local à jour avec `git switch main && git pull --ff-only`. S'il est plus récent, lis les nouveaux commits avant de commencer.

| PR | Branche | But |
|---|---|---|
| 8 | `docs/linux-and-claims` | la doc dit ce que fait le code, et Linux seulement |
| 12 | `fix/by-units` | l'unité de `j` ne change plus `s(i, by=j)` |
| 13 | `fix/small-y` | `fit_fs` marche aussi quand `y` est minuscule |
| 14 | `ci/one-benchmark` | facultative : les mesures n'échouent plus après des fusions rapprochées |

- La PR 8 n'a pas changé. Si elle est commencée, continue-la ; si elle est fusionnée, passe à la suite.
- Les PR 12 et 13 partent de `main` une fois la 8 fusionnée, car elles complètent sa doc et son changelog.
- La PR 14 ne dépend de rien.

Les PR 12, 13 et 14 peuvent avancer en parallèle (une branche et un worktree chacune) et se fusionnent sans conflit dans n'importe quel ordre.

## Règles

1. **Applique les patchs tels quels.** Ils ont été testés sous Linux (Python 3.14, NumPy 2.5, SciPy 1.16), avec et sans le C.
2. **Rouge, puis vert.** Applique le patch des tests, constate l'échec annoncé et commite. Applique ensuite le patch du code, constate le succès et commite.
3. **Arrête-toi à la fin de chaque PR.** Lance la suite complète et attends la relecture. Ne pousse rien et ne fusionne rien sans l'accord du mainteneur.
4. **N'élargis aucune tolérance et ne saute aucun test.** Ces PR ajoutent des tests et n'en modifient aucun. Si un résultat diffère de celui annoncé, arrête-toi et montre la sortie.
5. **N'écris dans un commit ou une doc que des chiffres mesurés dans ta session.** Ceux de ce fichier viennent d'une autre machine. Les textes déjà dans les patchs font exception.
6. Ne commite pas ce fichier.

Suite complète :

```bash
uv run --no-sync pytest origam/tests -q \
    --ignore=origam/tests/test_perf_m3.py --ignore=origam/tests/test_sparse_core.py \
    --ignore=origam/tests/test_gridsearch_memory.py --ignore=origam/tests/test_benchmarks.py
for t in sparse_core perf_m3 benchmarks gridsearch_memory; do
    uv run --no-sync pytest -q origam/tests/test_$t.py
done
```

Compte environ une minute.

**Si ta machine n'est pas sous Linux**, cette commande ne teste que les noyaux NumPy, car le C n'y est pas compilé. Les résultats annoncés pour chaque PR y restent les mêmes. Une fois le commit fait, lance aussi la suite dans un conteneur :

```bash
cat > /tmp/origam-linux.sh <<'SH'
# suite complète du dernier commit, sous Linux et avec les noyaux C
set -e
git archive HEAD | docker run --rm -i -v origam-uv:/root/.cache/uv \
    ghcr.io/astral-sh/uv:python3.13-bookworm bash -ec '
mkdir /w && cd /w && tar x
uv sync -q --locked --all-extras
export OPENBLAS_NUM_THREADS=1 ORIGAM_REQUIRE_NATIVE=1
uv run --no-sync pytest -q origam/tests \
    --ignore=origam/tests/test_perf_m3.py --ignore=origam/tests/test_sparse_core.py \
    --ignore=origam/tests/test_gridsearch_memory.py --ignore=origam/tests/test_benchmarks.py
for t in sparse_core perf_m3 benchmarks gridsearch_memory; do
    uv run --no-sync pytest -q origam/tests/test_$t.py
done'
SH
```

Usage : `bash /tmp/origam-linux.sh`, comme pour la PR 1.

## Préparer les patchs

Si ce fichier est sur le disque, extrais les 6 patchs avec ce script (adapte le chemin) :

```bash
uv run --no-sync python - README-opencode.md <<'PY'
import pathlib, re, sys

text = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8")
out = pathlib.Path("/tmp/origam-patches")
out.mkdir(exist_ok=True)
for name, body in re.findall(r"^````diff (\S+)\n(.*?)^````$", text, flags=re.S | re.M):
    (out / name).write_text(body, encoding="utf-8")
    print(name)
PY
```

Sinon, recopie chaque bloc `diff` dans le fichier nommé juste au-dessus, sans rien changer. Vérifie ta copie avec `git hash-object <fichier>` : le résultat doit commencer par les 12 caractères indiqués. Un écart veut dire que la copie est fausse, donc refais-la.

Pour appliquer un patch :

```bash
git apply --check /tmp/origam-patches/<nom>.patch && git apply /tmp/origam-patches/<nom>.patch
```

Si `--check` refuse un patch dont la copie est bonne, c'est que le code a changé. Reporte alors chaque modification à la main, au même endroit, et dis-le dans ton rapport.

Prépare aussi le script de comparaison, utilisé dans la PR 13 :

```bash
cat > /tmp/origam-oracle.sh <<'SH'
# compare le code courant à celui de main, sur 300 modèles aléatoires
set -e
export OPENBLAS_NUM_THREADS=1
ref=/tmp/origam-ref
out=/tmp/origam-compare
rm -rf $out && mkdir $out
git worktree remove --force $ref 2>/dev/null || true
git worktree add -q --detach $ref "$(git merge-base main HEAD)"
cp origam/_kernels*.so $ref/origam/ 2>/dev/null || true
run() { uv run --no-sync python "$@"; }
run benchmarks/differential.py run $out/ref.npz --path $ref &
run benchmarks/differential.py run $out/new.npz &
# le bruit de main, sur trois ordres des lignes
for k in 1 2 3; do
    sed "s/default_rng(seed).permutation/default_rng([seed, $k]).permutation/" \
        benchmarks/differential.py > $out/noise$k.py
    run $out/noise$k.py run $out/noise$k.npz --path $ref --shuffle &
done
wait
run - $out <<'PY'
import sys

import numpy as np

sys.path.insert(0, "benchmarks")
from differential import difference

out = sys.argv[1]
ref, *noises = (np.load(f"{out}/{n}.npz") for n in ("ref", "noise1", "noise2", "noise3"))
worst = {}
for name in ref.files:
    found = [noise[name] for noise in noises if name in noise.files]
    if found and ref[name].dtype.kind not in "US":
        worst[name] = max(found, key=lambda y: difference(ref[name], y))
np.savez(f"{out}/noise.npz", **worst)
PY
run benchmarks/differential.py compare $out/ref.npz $out/new.npz $out/noise.npz
SH
```

Certains de ces modèles contiennent deux fois la même variable, et `main` lui-même n'y est pas stable quand on change l'ordre des lignes. `differential.py` écarte ces résultats, mais il n'essaie qu'un ordre, ce qui en laisse passer. Le script en essaie trois. Il a pris de trois à cinq minutes sur deux cœurs : donne-lui un délai de dix minutes.

## PR 8 : la doc dit ce que fait le code

Le patch est celui de la version précédente de ce fichier.

- **Page API** : les méthodes de `GAM` n'y figuraient pas, à cause de `members: false`. Il y en a maintenant 21, et la page passe de 2,4 à 0,6 Mo.
- **Phrases fausses** : les intervalles sont fréquentistes, `gridsearch` refuse REML, `fit()` garde `lam`, l'intercept n'est pas pénalisé.
- **Mise en garde** sur l'unité de `j` dans `s(i, by=j)` : la PR 12 la retire.
- **Linux seulement** : README, doc et classifieurs PyPI.
- **Construction stricte** : les 147 avertissements tolérés par `docs.yml` venaient de pandoc, qui prend les `:::` de `api.md` pour des blocs mal fermés, et non du notebook. Ils disparaissent, et la CI échoue maintenant au premier avertissement ou à la première ancre cassée. Il y avait deux ancres cassées.

```bash
git switch -c docs/linux-and-claims main
```

`/tmp/origam-patches/8-code.patch` (`git hash-object` : `a119eb83d3aa`)

````diff 8-code.patch
diff --git a/.github/workflows/docs.yml b/.github/workflows/docs.yml
--- a/.github/workflows/docs.yml
+++ b/.github/workflows/docs.yml
@@ -36,9 +36,6 @@ jobs:
         env:
           NO_MKDOCS_2_WARNING: "1"
-        run: |
-          uv run mkdocs build --site-dir _site 2> build_warnings.txt
-          BUDGET=147
-          echo "mkdocs warnings: $(grep -c WARNING build_warnings.txt) / budget ${BUDGET} (the nbconvert-template divs emitted while converting the quick-start notebook - an upstream artifact, recorded follow-up)"
-          test "$(grep -c WARNING build_warnings.txt)" -le "${BUDGET}"
+        # any warning fails the build
+        run: uv run mkdocs build --strict --site-dir _site

       - uses: actions/upload-pages-artifact@56afc609e74202658d3ffba0e8f6dda462b719fa # v3
diff --git a/CHANGELOG.md b/CHANGELOG.md
--- a/CHANGELOG.md
+++ b/CHANGELOG.md
@@ -10,4 +10,32 @@ fixtures.
 ### Fixed

+- **Linear terms on large features** (bytes, revenue, timestamps, dates
+  written as integers) keep their slope and the intercept. The solver
+  zeroes the directions it takes for singular, and judged them on the raw
+  columns: one large feature was enough to lose the intercept, or its own
+  slope, without a warning.
+- **`l()` no longer depends on the unit or the origin of its feature** (it
+  did in pyGAM too). The penalty was on the raw slope: with 1,500 rows, a
+  rate between 0 and 1% kept 2% of its slope. And a ridge on the intercept
+  flattened a feature that varies little around a large mean: six hours of
+  Unix seconds kept 58% of theirs, even with `lam=0`. The penalty is now on
+  the slope per standard deviation, so every model with an `l()` term moves
+  a little. `l(i, lam=0.6 / X[:, i].var())` gives the former penalty.
+- **`ti()`** fits next to a constrained spline; it raised `IndexError`.
+- **`f()` accepts any codes.** The levels were cut into equal bins of the
+  range of the codes (also in pyGAM): with 0, 1, 2 and 10, the first three
+  categories shared one effect, without a warning. `predict` now refuses
+  a category that the fit has not seen, even between two known codes.
+- **p-values of correlated terms.** A term that the others predicted at 92%
+  or more was reported at 1.0: a slope per year, or two features with a
+  correlation of 0.96. Only an exact combination of the other terms is
+  now untestable.
+- **Cyclic splines** (`basis="cp"`): the penalty goes around the circle. It
+  tied the first coefficients to the wrong ones (also in pyGAM), so the
+  fit depended on where the circle is cut.
+- **`sample`** no longer adds a jitter of 1.5e-8 to every variance: with a
+  year as linear feature, its draws were 13 times too wide.
+- **`load`** raises `FileNotFoundError` on a missing file; it used to say
+  "not a valid archive".
 - **p-values** of a term are now right when two other terms are confounded
   with each other (`s(0) + l(0) + s(1)`): a pseudo-inverse let rounding
@@ -22,6 +50,7 @@ fixtures.
   candidates without a warning, and a refit after
   `set_params(constraints=...)` no longer raises `ValueError`.
-- The minimum versions are now **SciPy 1.15** and NumPy 1.23.5. SciPy 1.11
+- The minimum versions are now **SciPy 1.15** and **NumPy 1.24**. SciPy 1.11
   was accepted but could not fit any model, and 1.12 to 1.14 failed on some.
+  NumPy 1.23.5 multiplies matrices wrongly on recent Xeons.
 - **Standard errors** are now `0.0` instead of `NaN` when an exactly
   confounded coefficient's variance rounds to a negative value (about one
@@ -39,7 +68,8 @@ fixtures.
 ### Changed

-- **Breaking**: binary wheels ship for Linux (x86_64, arm64) only - the
-  C kernels are built and CI-tested on Linux; every other platform
-  installs the pure wheel or from source and runs the NumPy kernels.
+- **Breaking**: Linux (x86_64, arm64) is the only supported platform; the
+  binary wheels, with the C kernels, ship for it alone.
+- `predict` keeps what does not depend on `X` from one call to the next: a
+  row at a time, a model of 8 splines is about five times faster.
 - `gridsearch` computes the full statistics of the winner only, and
   `fit_fs`, `TGAM`, `ZeroInflatedPoissonGAM` and `fit_quantile` evaluate the
@@ -53,11 +83,9 @@ fixtures.
   switch to `design.gram(...)` / `design.dot(...)` (the model matrix is
   still available via `lpmatrix` for prediction-side needs).
-- The documentation build is now **warning-budget-gated**: the numpydoc
-  corrections across `terms`, `origam`, `distributions` and `callbacks`
-  (the empty/`None` parameter sections, the stale `**kwargs` name in
-  `gridsearch`, the 2-space continuations, the mis-documented parameter
-  lists) took the content warnings to zero; the remaining 147 are
-  nbconvert-template divs emitted while converting the quick-start
-  notebook (an upstream artifact), and the CI fails on any new warning.
+- The documentation build is now **strict**: any warning fails the CI. The
+  numpydoc corrections across `terms`, `origam`, `distributions` and
+  `callbacks` (the empty/`None` parameter sections, the stale `**kwargs`
+  name in `gridsearch`, the 2-space continuations, the mis-documented
+  parameter lists) took the content warnings to zero.
 - **Breaking**: the distribution and the import name are now
   **`origam`** (they were `pygam` — upstream's own name, so installing
diff --git a/README.md b/README.md
--- a/README.md
+++ b/README.md
@@ -112,7 +112,6 @@ pip install git+https://github.com/DataExMachina/origam.git
 ```

-Wheels ship for Linux only: on macOS and Windows, install from source and
-run the NumPy kernels — the [platform notes](#wheels-and-kernels-per-platform)
-at the bottom of this page.
+origam supports Linux only (x86_64 and arm64): see the
+[platform notes](#wheels-and-kernels-per-platform) at the bottom of this page.

 Requires Python 3.11–3.15, NumPy ≥ 1.24 and SciPy ≥ 1.15 (Python 3.15
@@ -262,9 +261,9 @@ instructions and contribution guidelines.
 ## Wheels and kernels per platform

-Binary wheels ship for Linux (x86_64, arm64) only, with the C kernels,
-and are attached to GitHub releases when one is published — they are
-not on PyPI yet. On macOS and Windows, install from source (no
-compiler required) and origam runs its NumPy kernels there by
-decision:
+Linux (x86_64, arm64) is the only supported platform: nothing is built or
+tested elsewhere. Its binary wheels carry the C kernels and are attached
+to GitHub releases when one is published — they are not on PyPI yet. An
+install from source compiles the C kernels too, and falls back to the
+NumPy kernels when there is no compiler:

 ```
diff --git a/docs/api.md b/docs/api.md
--- a/docs/api.md
+++ b/docs/api.md
@@ -6,6 +6,4 @@ The docstrings are rendered from the source (numpydoc format).

 ::: origam.origam.GAM
-    options:
-      members: false

 ::: origam.origam.LinearGAM
diff --git a/docs/examples.md b/docs/examples.md
--- a/docs/examples.md
+++ b/docs/examples.md
@@ -13,5 +13,5 @@ p-value caveat repeated in each summary is discussed once in
 | Example | Dataset | Task | Model | n |
 |---|---|---|---|---|
-| [Wage](#wage-regression--islr-wage) | ISLR `Wage` (2003–2009) | regression | `LinearGAM` | 3000 |
+| [Wage](#wage-regression-islr-wage) | ISLR `Wage` (2003–2009) | regression | `LinearGAM` | 3000 |
 | [Credit default](#credit-default-classification) | ISLR `Default` | binary classification | `LogisticGAM` | 10000 |
 | [Chicago](#chicago-pollution-and-mortality-counts) | NMMAPS Chicago (R `gamair`) | count regression | `PoissonGAM` | 4863 |
@@ -141,6 +141,6 @@ Feature Function                  Lambda               Rank         EDoF
 f(0)                              [0.6]                1            1.0          2.51e-03     **
 s(1)                              [0.6]                9            3.5          0.00e+00     ***
-s(2)                              [0.6]                9            4.1          5.12e-01
-intercept                                              1            1.0          1.00e+00
+s(2)                              [0.6]                9            4.1          6.12e-01
+intercept                                              1            1.0          0.00e+00     ***
 ==========================================================================================================
 Significance codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
@@ -210,5 +210,5 @@ s(0)                              [0.6]                11           10.9
 s(1)                              [0.6]                11           10.5         0.00e+00     ***
 s(2)                              [0.6]                9            5.9          0.00e+00     ***
-s(3)                              [0.6]                9            8.4          3.37e-07     ***
+s(3)                              [0.6]                9            8.4          4.35e-07     ***
 intercept                                              1            1.0          0.00e+00     ***
 ==========================================================================================================
diff --git a/docs/index.md b/docs/index.md
--- a/docs/index.md
+++ b/docs/index.md
@@ -92,9 +92,10 @@ Because the effects stay separate and additive, you can plot $f_j$ for
 any feature and read exactly how the model uses it — the partial
 dependence. origam builds these functions from **penalized B-splines**;
-each term's smoothness is estimated from the data (GCV/UBRE gridsearch,
-or REML / Fellner-Schall), and terms can carry shape constraints such as
-monotonicity or concavity. Beyond univariate smooths it also supports
-**linear terms**, **factor terms**, **tensor interactions** (`te()`,
-`ti()`) and **offsets** — and specialized models beyond this equation
+each term's smoothness can be estimated from the data (a GCV/UBRE grid
+search, or the Fellner-Schall update), and terms can carry shape
+constraints such as monotonicity or concavity. Beyond univariate smooths
+it also supports **linear terms**, **factor terms**, **tensor
+interactions** (`te()`, `ti()`) and **offsets** — and specialized models
+beyond this equation
 (zero-inflated counts, quantile and expectile regression, Student-t
 robustness), each replacing the single distribution with its own
@@ -147,8 +148,9 @@ pip install git+https://github.com/DataExMachina/origam.git
 ```

-Requirements: Python 3.11–3.15, NumPy ≥ 1.24 and SciPy ≥ 1.15 (Python
-3.15 uses a separate SciPy range — see `pyproject.toml`). Binary wheels
-with the C kernels ship for Linux (x86_64, arm64); every other platform
-runs the NumPy kernels. The package installs and imports as `origam`. For
+Requirements: Linux (x86_64 or arm64), Python 3.11–3.15, NumPy ≥ 1.24
+and SciPy ≥ 1.15 (Python 3.15 uses a separate SciPy range — see
+`pyproject.toml`). No other platform is built or tested. The C kernels are
+compiled at installation; without a compiler, origam runs its NumPy
+kernels. The package installs and imports as `origam`. For
 development, see
 [CONTRIBUTING.md](https://github.com/DataExMachina/origam/blob/main/CONTRIBUTING.md).
diff --git a/docs/notebooks/quick_start.ipynb b/docs/notebooks/quick_start.ipynb
--- a/docs/notebooks/quick_start.ipynb
+++ b/docs/notebooks/quick_start.ipynb
@@ -292,5 +292,5 @@
       "Feature Function                  Lambda               Rank         EDoF         P > x        Sig. Code   \n",
       "================================= ==================== ============ ============ ============ ============\n",
-      "s(0)                              [100000.]            4            1.0          1.71e-03     **          \n",
+      "s(0)                              [100000.]            4            1.0          3.36e-03     **          \n",
       "s(1)                              [1000.]              19           3.3          1.11e-16     ***         \n",
       "f(2)                              [0.1]                4            4.0          1.11e-16     ***         \n",
diff --git a/docs/usage.md b/docs/usage.md
--- a/docs/usage.md
+++ b/docs/usage.md
@@ -14,7 +14,7 @@ A model is specified as a sum of terms over the feature columns:
 |---|---|
 | `s(i)` | a penalized B-spline smooth of feature `i` |
-| `f(i)` | a factor (categorical) term of feature `i` |
+| `f(i)` | a factor (categorical) term of feature `i`: any numeric codes, but `predict` refuses a category unseen at fit time |
 | `l(i)` | a linear term |
-| `intercept()` | the model intercept as an explicit, penalized term |
+| `intercept()` | the model intercept as an explicit term, never penalized |
 | `te(i, j)` | a full tensor product interaction |
 | `ti(i, j)` | a pure tensor interaction (the main-effect directions excluded, mgcv semantics) |
@@ -28,4 +28,9 @@ gam = LinearGAM(s(0) + l(1) + f(2) + ti(3, 4))
 ```

+Every term has a penalty, `lam=0.6` by default. That of `l(i)` is a ridge on
+the slope per standard deviation: the unit and the origin of the feature play
+no part. That of `s(i, by=j)` still depends on the unit of feature `j`: far
+below 1, it flattens the curve, so rescale such a feature.
+
 ## Shape constraints

@@ -87,4 +92,7 @@ gam.gridsearch(X, y)             # a grid search over the smoothing parameters
 ```

+`fit` keeps the smoothing parameters of the terms; `gridsearch` chooses them
+by GCV (UBRE when the scale is known), or by `objective="AIC"` or `"AICc"`.
+
 The fit statistics land in `gam.statistics_` after fitting: `edof`, `scale`,
 `AIC`, `AICc`, `pseudo_r2`, `GCV`/`UBRE`, and — for Gaussian + identity —
@@ -95,5 +103,5 @@ Two alternatives to the grid search exist as public methods:
 - `gam.fit_fs(X, y)` selects each term's smoothing parameter during the
   fit itself, via the generalized Fellner-Schall update (Wood & Fasiolo
-  2017) — no grid, one pass.
+  2017) — no grid: it refits until the parameters settle.
 - `gam.select_terms(X, y)` performs practical variable selection
   (Marra & Wood 2011): terms whose contribution does not clear their
@@ -106,5 +114,5 @@ Two alternatives to the grid search exist as public methods:
 ```python
 gam.predict(X_new)                       # point predictions
-gam.prediction_intervals(X_new)          # prediction intervals
+gam.prediction_intervals(X_new)          # prediction intervals of a LinearGAM
 gam.confidence_intervals(X_new)          # confidence intervals
 gam.partial_dependence(0, X_grid)        # term 0's partial dependence
@@ -116,5 +124,7 @@ function**; `prediction_intervals` quantify the uncertainty of a **new
 observation** (the mean's uncertainty plus the response noise) — they are
 wider by construction. Use the first to read the model, the second to
-predict.
+predict. The other families have no closed form: they simulate, from refits
+of the training data, with
+`gam.prediction_intervals(X, y, sample_at_X=X_new)`.

 ## Statistical considerations
@@ -122,11 +132,15 @@ predict.
 - **p-values.** The per-term p-values in `summary()` are exact only for
   models with known smoothing parameters. When the smoothing parameters
-  have been estimated from the data (the default — GCV/UBRE gridsearch,
-  `fit_fs`), the p-values are typically too small: treat them as
+  have been estimated from the data (`gridsearch`, `fit_fs`), the
+  p-values are typically too small: treat them as
   indicative, not as formal tests. `summary()` carries the same warning.
-- **REML** is available for Gaussian models with the identity link; the
-  other families use GCV/UBRE.
-- **Intervals** are built from the Bayesian framing of the penalized
-  fit (as in Wood 2006): they are pointwise, not simultaneous.
+  A term that is an exact combination of the others cannot be tested: its
+  p-value is reported as 1.0.
+- **REML** is reported for Gaussian models with the identity link. It is
+  not an objective of `gridsearch`.
+- **Intervals** are pointwise, not simultaneous. They come from the
+  frequentist covariance of the coefficients, which leaves out the
+  smoothing bias: where the curve bends fast, they cover less than their
+  nominal level.

 ## Persistence
diff --git a/docs/why-gams.md b/docs/why-gams.md
--- a/docs/why-gams.md
+++ b/docs/why-gams.md
@@ -50,5 +50,5 @@ of it.
 ![Partial dependence of wage on year and age](figures/wage_pdep.png)

-*From the [wage example](examples.md#wage-regression--islr-wage): the
+*From the [wage example](examples.md#wage-regression-islr-wage): the
 model's learned effect of calendar year and of age on wages. You can
 hand this to a domain expert and have a real conversation — wages rise
@@ -139,5 +139,5 @@ origam is built to make the good case easy:
 - **Shape constraints** (monotonic, convex, concave) when the domain
   demands them.
-- **Automatic smoothing** via GCV/UBRE gridsearch, REML, or the
+- **Automatic smoothing** via a GCV/UBRE grid search or the
   Fellner-Schall update — no manual penalty tuning required.
 - **scikit-learn compatibility** so GAMs drop into pipelines,
diff --git a/mkdocs.yml b/mkdocs.yml
--- a/mkdocs.yml
+++ b/mkdocs.yml
@@ -26,5 +26,7 @@ theme:
 plugins:
   - search
-  - mkdocs-jupyter
+  - mkdocs-jupyter:
+      # not the .md pages: pandoc reads the ::: of api.md as unclosed divs
+      ignore: ["*.md"]
   - mkdocstrings:
       handlers:
@@ -33,5 +35,7 @@ plugins:
           options:
             docstring_style: numpy
-            show_source: true
+            show_source: false
+            show_root_heading: true
+            heading_level: 3

 nav:
@@ -45,4 +49,8 @@ nav:
   - References: references.md

+# with --strict (docs.yml), a link to a missing anchor fails the build
+validation:
+  anchors: warn
+
 # Fail-closed allowlist: everything in docs/ is excluded unless listed.
 # docs/ also holds internal records (identity notes, session recaps, the
diff --git a/origam/origam.py b/origam/origam.py
--- a/origam/origam.py
+++ b/origam/origam.py
@@ -879,5 +879,5 @@ class GAM(Core, MetaTermMixin):
         ----------
         X : array-like of shape (n_samples, m_features)
-          containing the input dataset
+            containing the input dataset

         Returns
@@ -1077,19 +1077,19 @@ class GAM(Core, MetaTermMixin):
         ----------
         X : array-like of shape (n_samples, m_features)
-          containing the input features
+            containing the input features
         y : array-like of shape (n_samples,)
-          containing the target values
+            containing the target values
         weights : array-like of shape (n_samples,), optional
-          containing sample weights
+            containing sample weights
         max_iter : int
-          maximum number of outer FS iterations
+            maximum number of outer FS iterations
         rtol : float
-          relative lambda change below which the loop declares
-          convergence
+            relative lambda change below which the loop declares
+            convergence
         max_lam : float
-          upper limit applied to the update (Wood & Fasiolo 2017:
-          a pre-defined upper limit when the wiggliness is ~ 0)
+            upper limit applied to the update (Wood & Fasiolo 2017:
+            a pre-defined upper limit when the wiggliness is ~ 0)
         min_lam : float
-          lower limit keeping lambda positive
+            lower limit keeping lambda positive

         Returns
@@ -3402,8 +3402,8 @@ class GAM(Core, MetaTermMixin):
         ----------
         X : array-like
-          input data of shape (n_samples, m_features)
+            input data of shape (n_samples, m_features)

         y : array-like
-          label data of shape (n_samples, )
+            label data of shape (n_samples, )

         weights : array-like shape (n_samples, ), optional
@@ -3458,5 +3458,5 @@ class GAM(Core, MetaTermMixin):
             subset on every call.

-        **kwargs
+        **param_grids
             pairs of parameters and iterables of floats, or
             parameters and iterables of iterables of floats.
diff --git a/pyproject.toml b/pyproject.toml
--- a/pyproject.toml
+++ b/pyproject.toml
@@ -14,7 +14,5 @@ classifiers = [
   "Intended Audience :: Science/Research",
   "License :: OSI Approved :: Apache Software License",
-  "Operating System :: MacOS",
-  "Operating System :: Microsoft :: Windows",
-  "Operating System :: Unix",
+  "Operating System :: POSIX :: Linux",
   "Programming Language :: Python",
   "Programming Language :: Python :: 3 :: Only",
````

```bash
NO_MKDOCS_2_WARNING=1 uv run --no-sync mkdocs build -q --strict --site-dir /tmp/origam-site && echo "doc construite"
grep -c 'id="origam.origam.GAM.gridsearch"' /tmp/origam-site/api/index.html
```

Attendu : `doc construite`, puis `1`.

Commit : `docs: say what the code does, and support Linux only`

## PR 12 : l'unité de `j` ne change plus `s(i, by=j)`

### Ce qui se passe

`s(i, by=j)` multiplie une courbe par la variable `j`. Quand `j` change d'unité, les coefficients de la courbe changent en sens inverse, mais ni la pénalité ni les contraintes ne suivaient. C'est le défaut corrigé pour `l()` par la PR 11. pyGAM l'a aussi, et rien n'avertit.

R² de `LinearGAM(s(0, by=1))` par rapport à la vraie courbe, sur 1 500 lignes, avec `j` entre 0,5 et 1,5 :

| `j` | `main` | après la PR |
|---|---|---|
| multipliée par 1 000 | 0,998 | 0,999 |
| telle quelle | 0,999 | 0,999 |
| divisée par 100 | 0,827 | 0,999 |
| divisée par 1 000 | 0,688 | 0,999 |
| divisée par un million | 0,005 | 0,999 |

Avec une contrainte, ce sont les grandes valeurs qui posent problème : quand `j` se compte en milliers, `constraints="monotonic_inc"` n'est plus respecté, là encore sans avertissement.

**Note de conception.** La pénalité, les contraintes et la petite charge numérique sont multipliées par le carré de l'unité de `j`. Ce carré est la moyenne des carrés de ses valeurs non nulles, avec un plafond de 100 fois sa variance.

- Un indicateur 0/1, même rare, a donc une unité de 1, et ses modèles ne bougent pas. L'exception : s'il vaut 1 sur plus de 99 % des lignes.
- Multiplier une courbe par une constante ne change plus rien : `lam` a le même sens avec et sans `by=`.
- Le plafond sert quand `j` est loin de zéro. Sans lui, une interaction avec un prix de 100 ± 3 était trop lissée : sur 3 000 lignes, son erreur quadratique augmentait de 70 à 90 % dans mes essais, contre 3 à 8 % avec le plafond.
- La même règle vaut pour une marge linéaire, comme `te(s(0), l(1))`.
- **Changement visible** : les modèles avec un `by=` numérique ou une marge linéaire bougent. Par exemple, avec `j` uniforme entre 0 et 1, la pénalité est divisée par 3. `lam=0.6 / term.variance_`, lu sur le terme ajusté, redonne la pénalité d'avant.

### Tests

```bash
git switch -c fix/by-units main
```

`/tmp/origam-patches/12-tests.patch` (`git hash-object` : `9e9e95561f53`)

````diff 12-tests.patch
diff --git a/origam/tests/test_by_units.py b/origam/tests/test_by_units.py
new file mode 100644
--- /dev/null
+++ b/origam/tests/test_by_units.py
@@ -0,0 +1,78 @@
+"""``by=`` multiplies a smooth, and its unit must not change the fit.
+
+The penalty, the constraints and the ridge act on the coefficients, which are
+in the inverse unit of the ``by`` variable: the same variable divided by 100
+flattened the curve, and multiplied by 1,000 it broke a monotonic constraint.
+"""
+
+import numpy as np
+import pytest
+
+from origam import LinearGAM, LogisticGAM, l, s, te
+
+N = 1000
+TERMS = {
+    "spline": lambda: s(0, by=2) + s(1),
+    "constrained spline": lambda: s(0, by=2, constraints="monotonic_dec") + s(1),
+    "tensor": lambda: te(0, 1, by=2, n_splines=5),
+    "linear marginal": lambda: te(s(0, n_splines=8), l(2)) + s(1),
+}
+
+
+def _data():
+    rng = np.random.default_rng(0)
+    X = np.column_stack([rng.uniform(size=(N, 2)), rng.uniform(0.5, 1.5, N)])
+    eta = np.sin(6 * X[:, 0]) * X[:, 2] + X[:, 1]
+    return X, eta, rng
+
+
+@pytest.mark.parametrize("unit", [1e-6, 1e3, 1e9])
+@pytest.mark.parametrize("family", [LinearGAM, LogisticGAM])
+@pytest.mark.parametrize("terms", TERMS.values(), ids=TERMS)
+def test_the_unit_of_by_changes_nothing(terms, family, unit):
+    X, eta, rng = _data()
+    if family is LogisticGAM:
+        y = (rng.uniform(size=N) < 1 / (1 + np.exp(-eta))).astype(int)
+    else:
+        y = eta + rng.normal(scale=0.3, size=N)
+
+    def fit(X):
+        # tol: the stopping rule still looks at the raw coefficients
+        gam = family(terms(), tol=1e-6).fit(X, y)
+        return gam.statistics_["edof"], gam.predict_mu(X), gam.confidence_intervals(X)
+
+    edof, mu, ci = fit(X)
+    scaled_edof, scaled_mu, scaled_ci = fit(X * [1, 1, unit])
+    np.testing.assert_allclose(scaled_mu, mu, atol=1e-5)
+    np.testing.assert_allclose(scaled_ci, ci, atol=1e-5)
+    np.testing.assert_allclose(scaled_edof, edof, rtol=1e-5)
+
+
+def test_lam_means_the_same_as_without_by():
+    """Times a constant, a smooth is the same smooth."""
+    X, eta, rng = _data()
+    y = eta + rng.normal(scale=0.3, size=N)
+    X[:, 2] = 7.0
+    plain, by = LinearGAM(s(0)).fit(X, y), LinearGAM(s(0, by=2)).fit(X, y)
+    np.testing.assert_allclose(by.predict(X), plain.predict(X), atol=1e-5)
+    np.testing.assert_allclose(
+        by.statistics_["edof"], plain.statistics_["edof"], rtol=1e-5
+    )
+
+
+def test_what_a_unit_of_by_is():
+    """1 for an indicator, however rare: its rows are as smooth as in s(x). Far
+    from zero, no more than 100 variances: beyond, an interaction is flat."""
+    rng = np.random.default_rng(0)
+    rare = (rng.uniform(size=N) < 0.01).astype(float)
+    price = rng.normal(100, 3, N)
+    for by, squared_unit in [
+        (rare, 1.0),
+        (100 * rare, 1e4),
+        (np.zeros(N), 1.0),
+        (np.full(N, 7.0), 49.0),
+        (price, 100 * price.var()),
+    ]:
+        term = s(0, by=1)
+        term.compile(np.column_stack([rng.uniform(size=N), by]))
+        assert term.variance_ == pytest.approx(squared_unit)
````

```bash
uv run --no-sync pytest -q origam/tests/test_by_units.py
```

Attendu : `26 failed`.

Commit : `test(terms): the unit of by= changes nothing (RED)`

### Code

`/tmp/origam-patches/12-code.patch` (`git hash-object` : `0671cdd0d746`)

````diff 12-code.patch
diff --git a/CHANGELOG.md b/CHANGELOG.md
--- a/CHANGELOG.md
+++ b/CHANGELOG.md
@@ -22,4 +22,11 @@ fixtures.
   the slope per standard deviation, so every model with an `l()` term moves
   a little. `l(i, lam=0.6 / X[:, i].var())` gives the former penalty.
+- **`s(i, by=j)` no longer depends on the unit of `j`** (it did in pyGAM
+  too), and neither does `te(s(i), l(j))`. With `j` divided by 100, the R²
+  of an example fell from 0.999 to 0.83; with `j` in the thousands,
+  `constraints=` no longer held, without a warning. Only the models with a
+  numeric `by=` or a linear marginal move; an indicator (0 or 1) does not,
+  unless it is 1 on more than 99% of the rows. `lam=0.6 / term.variance_`,
+  read on the fitted term, gives the former penalty.
 - **`ti()`** fits next to a constrained spline; it raised `IndexError`.
 - **`f()` accepts any codes.** The levels were cut into equal bins of the
diff --git a/docs/usage.md b/docs/usage.md
--- a/docs/usage.md
+++ b/docs/usage.md
@@ -30,6 +30,7 @@ gam = LinearGAM(s(0) + l(1) + f(2) + ti(3, 4))
 Every term has a penalty, `lam=0.6` by default. That of `l(i)` is a ridge on
 the slope per standard deviation: the unit and the origin of the feature play
-no part. That of `s(i, by=j)` still depends on the unit of feature `j`: far
-below 1, it flattens the curve, so rescale such a feature.
+no part. Nor does the unit of feature `j` in `s(i, by=j)`. But where `j`
+varies little around a large mean, like a price, `s(i) + s(i, by=j)` holds
+nearly the same curve twice: center `j` first.

 ## Shape constraints
diff --git a/origam/origam.py b/origam/origam.py
--- a/origam/origam.py
+++ b/origam/origam.py
@@ -992,19 +992,16 @@ class GAM(Core, MetaTermMixin):
         """What the ridge on the normal equations weighs on each coefficient.

-        A slope counts per standard deviation, like in its penalty. Next to a
-        linear term, the intercept hardly counts: it is the value at zero, as
-        large as the slope times the mean, and a ridge on it drags the slope of
-        a timestamp to zero.
-        """
-        linear = any(isinstance(t, LinearTerm) for t in self.terms)
-        return np.concatenate(
-            [
-                np.full(
-                    t.n_coefs,
-                    EPS if linear and t.isintercept else getattr(t, "variance_", 1.0),
-                )
-                for t in self.terms
+        It is in the units of the features, like the penalties. Next to a term
+        that has a unit, the intercept hardly counts: it is the value at zero,
+        as large as the slope times the mean, and a ridge on it drags the slope
+        of a timestamp to zero.
+        """
+        units = [getattr(t, "variance_", 1.0) for t in self.terms]
+        if any(unit != 1.0 for unit in units):
+            units = [
+                EPS if t.isintercept else unit
+                for t, unit in zip(self.terms, units, strict=True)
             ]
-        )
+        return np.repeat(units, [t.n_coefs for t in self.terms])

     def _P(self):
diff --git a/origam/terms.py b/origam/terms.py
--- a/origam/terms.py
+++ b/origam/terms.py
@@ -430,5 +430,7 @@ class Term(Core):
             total = sp.sparse.csc_array(total)
             total = Z.T.dot(total).dot(Z)
-        return total
+        # on the raw coefficients, the same lam would leave a feature in bytes
+        # alone and flatten a rate
+        return total * getattr(self, "variance_", 1.0)

     def build_constraints(self, coef, constraint_lam, constraint_l2):
@@ -491,5 +493,5 @@ class Term(Core):
             Cs += sp.sparse.diags(constraint_l2 * np.ones(Cs.shape[0]))

-        return Cs
+        return Cs * getattr(self, "variance_", 1.0)


@@ -733,4 +735,22 @@ class Intercept(Term):


+def _squared_unit(z):
+    """The squared unit of a feature that multiplies a smooth, like ``by=``.
+
+    Its mean square over the rows where it is not zero: 1 for an indicator,
+    however rare. So ``lam`` means what it means in ``s(x)``, on the rows that
+    count. At most 100 times its variance: far from zero, the mean square is so
+    much larger that it would flatten an interaction.
+    """
+    z = z.astype(float)
+    rows = np.count_nonzero(z)
+    if not rows:
+        return 1.0
+    total = z @ z
+    if np.ptp(z) > 0:
+        total = min(total, 100 * len(z) * np.var(z))
+    return float(total / rows)
+
+
 class LinearTerm(Term):
     """Creates an instance of a LinearTerm.
@@ -847,14 +867,4 @@ class LinearTerm(Term):
         return self

-    def build_penalties(self, verbose=False):
-        """The penalty of the term, on the slope per standard deviation.
-
-        On the raw slope, the same lam would leave a feature in bytes alone
-        and flatten a rate.
-        """
-        return super().build_penalties(verbose=verbose) * getattr(
-            self, "variance_", 1.0
-        )
-
     def build_columns(self, X, verbose=False):
         """Construct the model matrix columns for the term.
@@ -958,4 +968,8 @@ class SplineTerm(Term):
         >>> x0 * f(x2)

+        Its unit plays no part: ``lam`` means what it means without ``by``.
+        When it varies little around a large mean and the model also has
+        ``s(feature)``, center it, or the two terms compete.
+
     by_dtype : {'numeric', 'factor'}, optional, default='numeric'

@@ -1207,4 +1221,8 @@ class SplineTerm(Term):
             )

+        self.variance_ = 1.0
+        if self.by is not None and self.by_dtype == "numeric":
+            self.variance_ = _squared_unit(dense_col(X[:, self.by]))
+
         if not hasattr(self, "edge_knots_"):
             self.edge_knots_ = gen_edge_knots(
@@ -1942,4 +1960,13 @@ class TensorTerm(SplineTerm, MetaTermMixin):
                 f"by variable requires feature {self.by}, but X has only {X.shape[1]} dimensions"
             )
+
+        # a linear marginal multiplies the other ones, like by=
+        self.variance_ = 1.0
+        if self.by is not None:
+            self.variance_ *= _squared_unit(dense_col(X[:, self.by]))
+        for t in self._terms:
+            if isinstance(t, LinearTerm):
+                self.variance_ *= _squared_unit(dense_col(X[:, t.feature]))
+                t.variance_ = 1.0
         return self

@@ -2069,5 +2096,5 @@ class TensorTerm(SplineTerm, MetaTermMixin):
             # kron penalty conjugated into the reduced space
             P = Z.T.dot(P).dot(Z)
-        return P
+        return P * getattr(self, "variance_", 1.0)

     def _build_marginal_penalties(self, i):
@@ -2124,5 +2151,5 @@ class TensorTerm(SplineTerm, MetaTermMixin):
         if Z is not None:
             C = Z.T.dot(C).dot(Z)
-        return C.tocsc()
+        return C.tocsc() * getattr(self, "variance_", 1.0)

     def _build_marginal_constraints(self, i, coef, constraint_lam, constraint_l2):
````

Attendu avec la même commande : `26 passed`.

La comparaison `origam-oracle.sh` signalerait ici des écarts sur les 71 modèles qui ont un `by=` numérique, parmi les 300. Dans le domaine des données, leurs prédictions bougent au plus de 1,1 % pour le modèle médian et de 19 % pour le pire. Les 229 autres modèles sont identiques, au bit près.

Commit : `fix(terms): penalties, constraints and ridge in the unit of by=`

## PR 13 : `fit_fs` marche aussi quand `y` est minuscule

### Ce qui se passe

`fit_fs` juge qu'un terme est plat en le comparant à un seuil fixe. Quand `y` est de l'ordre de 1e-6, tous les termes passent dessous : `lam` part à son maximum, et le modèle rendu est presque plat, sans avertissement. Sur un exemple, le R² tombe de 0,88 à 0,47 quand `y` est divisé par un million.

Le seuil suit maintenant la variance de `y`. `TGAM` avait un seuil fixe du même genre dans sa règle d'arrêt : sur un tel `y`, il s'arrêtait trop tôt et son échelle était trop grande de 7 %.

**Changement visible** : sur un petit `y`, `TGAM` avertit maintenant « TGAM scale alternation did not converge ». Il le fait déjà dans les unités courantes, presque à chaque ajustement ; c'est expliqué dans « À la main ».

### Tests

```bash
git switch -c fix/small-y main
```

`/tmp/origam-patches/13-tests.patch` (`git hash-object` : `caee8fb91bc2`)

````diff 13-tests.patch
diff --git a/origam/tests/test_x3_reml.py b/origam/tests/test_x3_reml.py
--- a/origam/tests/test_x3_reml.py
+++ b/origam/tests/test_x3_reml.py
@@ -152,4 +152,15 @@ def test_fs_leaves_unpenalized_terms_unchanged():


+@pytest.mark.parametrize("unit", [1e-12, 1e-6, 1e6])
+def test_fs_does_not_depend_on_the_unit_of_y(unit):
+    """A term was taken for flat below an absolute threshold: with y around
+    1e-6, fit_fs set every lam to its maximum and returned a flat model."""
+    X, y = _signal_fixture()
+    gam = LinearGAM(s(0)).fit_fs(X, y)
+    scaled = LinearGAM(s(0)).fit_fs(X, y * unit)
+    np.testing.assert_allclose(scaled.terms[0].lam, gam.terms[0].lam, rtol=1e-6)
+    np.testing.assert_allclose(scaled.predict(X) / unit, gam.predict(X), atol=1e-6)
+
+
 def test_reml_reduces_to_classic_gaussian_reml_for_all_fixed():
     """RED-0 (closed form): a model with only unpenalized terms at
diff --git a/origam/tests/test_x9_tdist.py b/origam/tests/test_x9_tdist.py
--- a/origam/tests/test_x9_tdist.py
+++ b/origam/tests/test_x9_tdist.py
@@ -70,4 +70,14 @@ def test_tdist_degenerate_constant_y():


+def test_tdist_scale_does_not_depend_on_the_unit_of_y():
+    """The scale is iterated until it settles, relative to itself: with y
+    around 1e-6, the loop stopped at once and the scale was 7% too large."""
+    X, y, _, _ = _contaminated_fixture()
+    gam, scaled = TGAM(s(0)).fit(X, y), TGAM(s(0)).fit(X, y * 1e-9)
+    np.testing.assert_allclose(
+        scaled.statistics_["scale"] / 1e-9, gam.statistics_["scale"], rtol=1e-6
+    )
+
+
 def test_tdist_gaussian_limit():
     """RED-3: with df = 1e5 the robust weights -> 1 and the fit matches
````

```bash
uv run --no-sync pytest -q origam/tests/test_x3_reml.py origam/tests/test_x9_tdist.py
```

Attendu : `3 failed, 19 passed`.

Commit : `test(fit): fit_fs and TGAM do not depend on the unit of y (RED)`

### Code

`/tmp/origam-patches/13-code.patch` (`git hash-object` : `00dbc579a369`)

````diff 13-code.patch
diff --git a/CHANGELOG.md b/CHANGELOG.md
--- a/CHANGELOG.md
+++ b/CHANGELOG.md
@@ -38,4 +38,7 @@ fixtures.
 - **`load`** raises `FileNotFoundError` on a missing file; it used to say
   "not a valid archive".
+- **`fit_fs`** no longer returns a flat model when `y` is tiny (around
+  1e-6): the threshold under which a term counts as flat was absolute. So was
+  the stopping rule of `TGAM`, and its scale was 7% too large there.
 - **p-values** of a term are now right when two other terms are confounded
   with each other (`s(0) + l(0) + s(1)`): a pseudo-inverse let rounding
diff --git a/origam/origam.py b/origam/origam.py
--- a/origam/origam.py
+++ b/origam/origam.py
@@ -1139,4 +1139,6 @@ class GAM(Core, MetaTermMixin):
             w = np.asarray(weights, dtype=float).ravel()
         N = design.gram(w)[0]
+        # what a flat term is compared to, in the unit of y
+        spread = np.cov(np.asarray(y, dtype=float).ravel(), aweights=w, ddof=0)
         self.fs_n_iter_ = 0
         for _ in range(max_iter):
@@ -1173,5 +1175,5 @@ class GAM(Core, MetaTermMixin):
                 block = slice(offsets[j], offsets[j + 1])
                 betaSb = float(coef[block] @ (S_j @ coef[block]))
-                if betaSb <= 1e-12 * max(1.0, phi * rank_j):
+                if betaSb <= 1e-12 * max(spread, phi * rank_j):
                     updates.append((j, [max_lam]))
                     continue
@@ -4747,5 +4749,5 @@ class TGAM(DistributionParamMixin, GAM):
                 super(TGAM, self).fit(X, y, weights=weights, _modelmat=design)
                 sigma = self.distribution.scale
-                if prev is not None and abs(sigma - prev) <= 1e-6 * max(1.0, sigma):
+                if prev is not None and abs(sigma - prev) <= 1e-6 * sigma:
                     break
                 prev = sigma
````

Attendu avec la même commande : `22 passed`. Puis :

```bash
bash /tmp/origam-oracle.sh
```

Attendu : `0 failure(s)`.

Commit : `fix(fit): thresholds of fit_fs and TGAM in the unit of y`

## PR 14, facultative : une seule mesure à la fois

Le workflow « Benchmarks vs pyGAM » a échoué après les fusions #62, #65, #66 et #67. Le code n'y est pour rien : la mesure passe, et c'est l'étape qui pousse vers `bot/benchmarks` qui échoue. Une mesure dure de 7 à 20 minutes. Quand deux fusions se suivent de plus près, deux exécutions poussent sur la même branche, et la seconde est refusée.

Le patch n'en laisse tourner qu'une à la fois. Si plusieurs fusions attendent, seule la dernière est mesurée.

```bash
git switch -c ci/one-benchmark main
```

`/tmp/origam-patches/14-code.patch` (`git hash-object` : `d440b3dcd206`)

````diff 14-code.patch
diff --git a/.github/workflows/benchmarks.yml b/.github/workflows/benchmarks.yml
--- a/.github/workflows/benchmarks.yml
+++ b/.github/workflows/benchmarks.yml
@@ -17,4 +17,9 @@ on:
   workflow_dispatch:

+# one run at a time: two runs would push to the same branch, and the second
+# push is refused. Of the merges that wait, only the last one is measured.
+concurrency:
+  group: benchmarks
+
 jobs:
   track:
````

Il n'y a pas de test : le résultat se verra à la prochaine série de fusions.

Commit : `ci(bench): one measurement at a time`

## Pour finir

```bash
git worktree remove --force /tmp/origam-ref
```

Une fois toutes les PR fusionnées, la suite complète doit donner 765 tests réussis et 1 ignoré, avec et sans le C (`ORIGAM_DISABLE_NATIVE=1`). Hors Linux, où le C n'est pas compilé, ce sera 747 et 2 ignorés.

Rends un rapport avec, pour chaque PR : la sortie rouge, la sortie verte, le total de la suite complète, le résultat de la comparaison (PR 13) et tout écart avec ce qui est annoncé ici.

## À la main, par le mainteneur

L'agent ne fait rien de cette partie.

1. **Publication.** Le workflow « Publish to PyPI » n'a jamais tourné. Une fois `main` à jour, lance `gh workflow run pypi.yml` : hors d'une release, il construit et teste tout sans rien publier.
2. **PR déjà ouvertes.** La 29 (exemples scikit-learn) et la 69 (mesures du bot) se fusionnent sans conflit.
3. **Trois décisions.**
   - *`TGAM`.* Il s'arrête à 10 passes et avertit presque à chaque ajustement : 119 fois sur 120 dans mes essais. L'erreur qui reste est faible (0,8 % au plus sur l'échelle, 0,13 % sur les prédictions), mais un avertissement permanent ne sert plus à rien. Avec une limite de 50 passes, tous convergeaient, pour un tiers de temps en plus.
   - *Intervalles de confiance.* À 95 %, ils couvrent 93,0 % sur un sinus et 88,7 % sur une bosse étroite. La covariance bayésienne, celle de mgcv, donnerait 95,8 % et 91,4 %. Le changement déplace toutes les bornes, donc mieux vaut le décider avant la 1.0.0.
   - *Wheel sans C.* `pypi.yml` publie aussi un wheel `py3-none-any`. Sur une plateforme non prévue, pip l'installerait en silence, et les calculs seraient 1,5 à 4 fois plus lents. Linux seul étant pris en charge, tu peux le retirer.
4. **Une limite qui reste, comme dans pyGAM.** `InvGaussGAM`, ou une loi normale avec un lien log, lisse plus ou moins selon l'unité de `y`. Avec `y` multiplié par 1 000, `InvGaussGAM` passe de 28 à 8 degrés de liberté. Un `gridsearch` sur une grille large, comme `lam=np.logspace(-7, 7, 29)`, retrouve à peu près le même lissage.
