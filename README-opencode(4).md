# origam : des bandes par terme justes, et des archives sûres

Tu travailles à la racine du dépôt `origam`. Fais les trois PR ci-dessous. Les règles d'`AGENTS.md` s'appliquent.

Point de départ : `main` = `a2ff69b`. Mets d'abord ton `main` local à jour avec `git switch main && git pull --ff-only`. S'il est plus récent, lis les nouveaux commits avant de commencer.

| PR | Branche | But |
|---|---|---|
| 15 | `fix/term-bands` | les bandes de `partial_dependence` ne viennent plus d'une charge numérique |
| 16 | `fix/archives` | un modèle relu se resauve, et un `save` raté ne détruit rien |
| 17 | `docs/intervals` | la doc et le changelog disent ce que fait le code |

La PR 15 est la plus urgente. Les trois sont indépendantes : elles peuvent avancer en parallèle (une branche et un worktree chacune) et se fusionnent sans conflit dans n'importe quel ordre.

## Règles

1. **Applique les patchs tels quels.** Ils ont été testés sous Linux (Python 3.14, NumPy 2.5, SciPy 1.16), avec et sans le C.
2. **Rouge, puis vert.** Applique le patch des tests, constate l'échec annoncé et commite. Applique ensuite le patch du code, constate le succès et commite.
3. **Arrête-toi à la fin de chaque PR.** Lance la suite complète et attends la relecture. Ne pousse rien et ne fusionne rien sans l'accord du mainteneur.
4. **N'élargis aucune tolérance, ne saute aucun test et ne réenregistre aucune référence**, sauf les deux indiquées dans la PR 15. Si un résultat diffère de celui annoncé, arrête-toi et montre la sortie.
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

Si ce fichier est sur le disque, extrais les 5 patchs avec ce script (adapte le chemin) :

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

## PR 15 : les bandes par terme ne viennent plus d'une charge numérique

### Ce qui se passe

Depuis la PR 77, les intervalles viennent de la covariance bayésienne `(X'WX + S)^-1`. C'est la bonne formule : sur la prédiction, et terme par terme quand les termes ne se recouvrent pas, les erreurs standard égalent celles de mgcv à 0,5 % près.

Mais `S` ne contient pas que les pénalités. Il contient aussi deux charges qui ne servent qu'au calcul : 1,5e-8 sur tous les coefficients, et 1e-3 sur une spline dont la contrainte est active. Or certaines directions n'ont rien d'autre pour les retenir :

- le niveau d'une spline contrainte, qui se confond avec l'intercept, car ces splines ne sont pas centrées ;
- la droite que `s(0)` et `te(0, 1)` peuvent dessiner toutes les deux.

Leur variance vaut alors 1 / charge, et elle passe tout entière dans la bande du terme. Largeur médiane de la bande à 95 % du premier terme, sur 2 000 lignes :

| Modèle | avant la PR 77 | `main` | après la PR 15 |
|---|---|---|---|
| `LinearGAM`, `s(0)` croissante + `s(1)` | 0,14 | 13 | 0,17 |
| `PoissonGAM`, `s(0)` croissante + `s(1)` + `f(3)` | 0,13 | 28 | 0,13 |
| `LinearGAM`, `s(0) + te(0, 1)` | 0,17 | 895 | 0,71 |
| `LinearGAM`, `s(0) + s(1) + f(3)` | 0,10 | 0,11 | 0,11 |

Dans une prédiction, ces directions s'annulent : ses intervalles sont justes sur `main` et ne bougent pas.

**Note de conception.** Une charge n'est pas une information sur la courbe. Une direction dont plus de la moitié de la précision vient des charges est donc tenue fixe, comme le faisait l'ancienne covariance. Les pénalités et les contraintes gardent leur rôle : dans un trou des données, la bande s'élargit toujours, comme dans mgcv. Pour `s(0) + te(0, 1)`, la bande d'un terme valait 884 fois celle de mgcv ; elle est maintenant entre 0,5 et 1,2 fois.

Sur 300 modèles aléatoires, seul `se` change, dans 67 d'entre eux.

### Tests

```bash
git switch -c fix/term-bands main
```

`/tmp/origam-patches/15-tests.patch` (`git hash-object` : `89ae25b4bfa5`)

````diff 15-tests.patch
diff --git a/origam/tests/test_term_bands.py b/origam/tests/test_term_bands.py
new file mode 100644
--- /dev/null
+++ b/origam/tests/test_term_bands.py
@@ -0,0 +1,97 @@
+"""The interval of a term does not come from a numerical load.
+
+Two loads keep the normal equations regular: a ridge of 1.5e-8, and 1e-3 on
+the coefficients of a term whose constraint is active. Some directions have
+nothing else to hold them: the level of a constrained spline against the
+intercept, the straight line that s(0) and te(0, 1) can both draw. Read as a
+prior, the load gave them a variance of 1 / load, and the intervals of
+`partial_dependence` were a hundred to several thousand times too wide.
+"""
+
+import numpy as np
+import pytest
+from scipy import stats
+
+from origam import LinearGAM, LogisticGAM, PoissonGAM, s, te
+
+
+def _data(family, n=1000):
+    rng = np.random.default_rng(0)
+    X = rng.uniform(size=(n, 2))
+    eta = 2 * np.sqrt(X[:, 0]) + np.sin(5 * X[:, 1])
+    if family is LinearGAM:
+        return X, eta + rng.normal(scale=0.3, size=n)
+    if family is PoissonGAM:
+        return X, rng.poisson(np.exp(eta))
+    return X, (rng.uniform(size=n) < 1 / (1 + np.exp(-eta))).astype(float)
+
+
+def _width(gam, term=0):
+    """Median width of the 95% interval of one term."""
+    grid = gam.generate_X_grid(term=term, n=50)
+    _, band = gam.partial_dependence(term=term, X=grid, width=0.95)
+    return np.median(np.diff(band))
+
+
+def _posterior_se(gam, X):
+    """Of the prediction: x'(X'X + P + C + S)^-1 x scale^2, from scratch."""
+    B = gam.lpmatrix(X).toarray()
+    A = B.T @ B + (gam._P() + gam._C()).toarray()
+    A += np.diag(gam._ridge()) * np.sqrt(np.finfo(float).eps)
+    variance = np.einsum("ij,ji->i", B, np.linalg.solve(A, B.T))
+    return np.sqrt(variance) * gam.statistics_["scale"]
+
+
+@pytest.mark.parametrize("constraint", ["monotonic_inc", "concave"])
+@pytest.mark.parametrize("family", [LinearGAM, PoissonGAM, LogisticGAM])
+def test_a_constraint_does_not_widen_the_interval(family, constraint):
+    """The data already rise and bend that way: the constraint adds little."""
+    X, y = _data(family)
+    free = family(s(0) + s(1)).fit(X, y)
+    held = family(s(0, constraints=constraint) + s(1)).fit(X, y)
+    assert 0.3 < _width(held) / _width(free) < 2
+
+
+def test_the_load_of_a_constraint_does_not_matter():
+    """It is there for the solver: a hundred times less moves nothing."""
+    X, y = _data(LinearGAM)
+    widths = []
+    for load in (1e-3, 1e-5):
+        gam = LinearGAM(s(0, constraints="monotonic_inc") + s(1))
+        gam._constraint_l2 = load
+        widths.append(_width(gam.fit(X, y)))
+    assert widths[1] == pytest.approx(widths[0], rel=1e-2)
+
+
+@pytest.mark.parametrize("term", [0, 1])
+def test_nested_terms_keep_usable_intervals(term):
+    """The data cannot split a main effect between s(0) and te(0, 1). The
+    interval says so: wider than without te(), but on the scale of the curve."""
+    X, y = _data(LinearGAM)
+    alone = _width(LinearGAM(s(0) + s(1)).fit(X, y))
+    assert _width(LinearGAM(s(0) + te(0, 1)).fit(X, y), term) < 10 * alone
+
+
+@pytest.mark.parametrize(
+    "terms",
+    [s(0, constraints="monotonic_inc") + s(1), s(0) + te(0, 1), s(0) + s(1)],
+    ids=["constrained", "nested", "plain"],
+)
+def test_the_interval_of_the_prediction_is_the_posterior(terms):
+    """What the loads hold cancels out in a prediction: nothing is lost."""
+    X, y = _data(LinearGAM)
+    gam = LinearGAM(terms, tol=1e-10).fit(X, y)
+    width = np.diff(gam.confidence_intervals(X, width=0.95))[:, 0]
+    q = stats.t.ppf(0.975, df=len(y) - gam.statistics_["edof"])
+    np.testing.assert_allclose(width, 2 * q * _posterior_se(gam, X), rtol=1e-5)
+
+
+def test_a_gap_in_the_data_still_widens_the_interval():
+    """Inside a gap the penalty alone holds the curve. That is a belief: the
+    interval widens there, as in mgcv."""
+    X, y = _data(LinearGAM)
+    gap = (X[:, 0] > 0.35) & (X[:, 0] < 0.65)
+    gam = LinearGAM(s(0) + s(1)).fit(X[~gap], y[~gap])
+    grid = np.array([[0.2, 0.5], [0.5, 0.5]])
+    beside, inside = np.diff(gam.confidence_intervals(grid))[:, 0]
+    assert inside > 5 * beside
````

```bash
uv run --no-sync pytest -q origam/tests/test_term_bands.py
```

Attendu : `9 failed, 4 passed`.

Commit : `test(stats): the interval of a term does not come from a load (RED)`

### Code

`/tmp/origam-patches/15-code.patch` (`git hash-object` : `3db46cd7022a`)

````diff 15-code.patch
diff --git a/origam/origam.py b/origam/origam.py
--- a/origam/origam.py
+++ b/origam/origam.py
@@ -1005,4 +1005,19 @@ class GAM(Core, MetaTermMixin):
         return np.repeat(units, [t.n_coefs for t in self.terms])

+    def _loads(self, coef, load):
+        """The part of the penalty that only keeps the solve regular.
+
+        The ridge, `load` on the coefficients of a term whose constraint is
+        active at `coef`, and what _cholesky() had to add to it. None of them
+        says anything about the curve, unlike the penalties and constraints.
+        """
+        ridge = self._ridge() * np.sqrt(EPS) + (self._constraint_l2 - load)
+        loads = sp.sparse.diags(ridge).tocsc()
+        if self.terms.hasconstraint:
+            # next to a vanishing weight on the constraints, their load is left
+            tiny = np.finfo(float).tiny
+            loads = loads + self.terms.build_constraints(coef, tiny, load)
+        return loads
+
     def _P(self):
         """
@@ -1471,6 +1486,9 @@ class GAM(Core, MetaTermMixin):
         return self._stats_from_R(R, n_rows, m, E)

-    def _stats_from_R(self, R, n_rows, m, E):
-        """SVD tail of `_stats_from_blocks`: R'R is the weighted Gram matrix."""
+    def _stats_from_R(self, R, n_rows, m, E, loads=None):
+        """SVD tail of `_stats_from_blocks`: R'R is the weighted Gram matrix.
+
+        `loads` is the part of E'E that is there for the solver only.
+        """
         if not np.isfinite(R).all():
             raise ValueError("QR decomposition produced NaN or Inf. Check X data.")
@@ -1503,4 +1521,14 @@ class GAM(Core, MetaTermMixin):
         cov_base = A1.dot(A1.T)
         wald_base = A1.dot(U1.T.dot(U1)).dot(A1.T)
+        # A load is not a belief. In a direction that nothing else holds (the
+        # level of a constrained spline against the intercept, the straight
+        # line that s(0) and te(0, 1) can both draw), the posterior variance
+        # would be 1 / load, thousands of times that of the fit, and all of it
+        # would go to the intervals of the terms. Such a direction is held
+        # fixed, as the sandwich does; it cancels out in a prediction.
+        if loads is not None and loads.multiply(cov_base).sum() > 0.5:
+            share, Q = np.linalg.eigh(A1.T.dot(loads.dot(A1)))
+            A1 = A1.dot(Q[:, share < 0.5])
+            cov_base = A1.dot(A1.T)
         return edof_per_coef, cov_base, wald_base, self._term_confound_bases(R)

@@ -1613,4 +1641,5 @@ class GAM(Core, MetaTermMixin):
         # which _C() reads on the next iteration (legacy ordering)
         constrained = self.terms.hasconstraint
+        loaded_at = self.coef_, self._constraint_l2
         if not constrained:
             E = self._cholesky(S + P, sparse=False, verbose=self.verbose)
@@ -1623,4 +1652,5 @@ class GAM(Core, MetaTermMixin):
             # recompute penalties/constraints when constraints are present
             if constrained:
+                loaded_at = self.coef_, self._constraint_l2
                 P = self._P()
                 C = self._C()
@@ -1702,4 +1732,5 @@ class GAM(Core, MetaTermMixin):
             "gram": N,
             "E": E,
+            "loaded_at": loaded_at,
             "mask": mask,
         }
@@ -1787,5 +1818,9 @@ class GAM(Core, MetaTermMixin):
         R = self._final_r()
         edof_per_coef, cov_base, wald_base, confound_bases = self._stats_from_R(
-            R, int(st["mask"].sum()), R.shape[1], st["E"]
+            R,
+            int(st["mask"].sum()),
+            R.shape[1],
+            st["E"],
+            loads=self._loads(*st["loaded_at"]),
         )
         # ExpectileGAM also passes the REML gate, but its working weights are
diff --git a/origam/tests/golden/archives/manifest.json b/origam/tests/golden/archives/manifest.json
--- a/origam/tests/golden/archives/manifest.json
+++ b/origam/tests/golden/archives/manifest.json
@@ -693,5 +693,5 @@
           "deviance": 1e-09,
           "gcv_ubre": 1e-09,
-          "se": 1e-06,
+          "se": 1e-07,
           "ci": 1e-07
         }
diff --git a/origam/tests/golden_harness.py b/origam/tests/golden_harness.py
--- a/origam/tests/golden_harness.py
+++ b/origam/tests/golden_harness.py
@@ -123,11 +123,4 @@ _SCENARIO_TOLERANCE_OVERRIDES = {
         "edof_per_coef": 1e-8,
     },
-    # the posterior covariance amplifies the tail directions more than
-    # the sandwich did: the C-vs-NumPy se drift of the constraint
-    # endpoint moved from the solver-noise floor (1e-7) to a measured
-    # 2.9e-7 (every other scenario stays at the floor)
-    "poisson_monotonic_dec": {
-        "se": 1e-6,
-    },
 }

````

Attendu avec la même commande : `13 passed`.

Deux références contiennent le défaut, parce que la PR 77 les a réenregistrées avec lui : le plus grand `se` y vaut 3,7 et 7,1 au lieu de 0,63 et 1,03. Remplace ce seul tableau, dans ces deux fichiers :

```bash
uv run --no-sync python - <<'PY'
import numpy as np

from origam.tests import golden_harness as h

for scenario in h.SCENARIOS:
    if scenario["constraints"]:
        path = h.ARCHIVE_DIR / f"{scenario['name']}.npz"
        with np.load(path) as archive:
            arrays = dict(archive)
        gam, grid, _ = h._fit_scenario(scenario)
        arrays["se"] = h._capture(gam, grid)["se"]
        np.savez(path, **arrays)
        print(path.name, round(float(arrays["se"].max()), 2))
PY
uv run --no-sync pytest -q origam/tests/test_golden_outputs.py
```

Attendu : `linear_monotonic_inc.npz 0.63`, `poisson_monotonic_dec.npz 1.03`, puis `3 passed`.

Le patch remet aussi à 1e-7 la tolérance que la PR 77 avait élargie. L'écart entre le C et NumPy qu'elle couvrait venait du même défaut : il tombe de 3e-7 à 7e-12 au plus.

Commit : `fix(stats): a direction that only a load holds has no variance`

## PR 16 : des archives sûres

### Ce qui se passe

Trois défauts de `save`, tous reproduits :

- Un modèle relu depuis une archive d'avant la PR 77, puis resauvé, donne un fichier que `load` refuse. `save` ne signale rien.
- Un modèle « pickle » d'avant la PR 77 ne se sauve plus : `AttributeError`.
- `save` vide le fichier avant d'écrire. S'il échoue, le modèle qui s'y trouvait est perdu. Ce défaut est plus ancien.

Les deux premiers viennent de `stat__wald_cov`. Cette covariance ne sert qu'aux p-values, calculées à la fin de l'ajustement : un modèle relu ne s'en sert jamais. Elle sort donc de l'archive, et les fichiers déjà abîmés redeviennent lisibles. Pour le troisième, l'archive est d'abord construite en mémoire.

### Tests

```bash
git switch -c fix/archives main
```

`/tmp/origam-patches/16-tests.patch` (`git hash-object` : `e09a98fd0c77`)

````diff 16-tests.patch
diff --git a/origam/tests/test_persistence.py b/origam/tests/test_persistence.py
--- a/origam/tests/test_persistence.py
+++ b/origam/tests/test_persistence.py
@@ -2,4 +2,5 @@

 import json
+from copy import deepcopy

 import numpy as np
@@ -66,2 +67,46 @@ def test_load_wrong_class_raises(fitted_linear, tmp_path):
     with pytest.raises(ValueError, match="LinearGAM"):
         PoissonGAM.load(path)
+
+
+def _saved_without_wald_cov(gam, path):
+    """What save() wrote before the intervals got their own covariance."""
+    gam.save(path)
+    with np.load(path) as data:
+        arrays = {k: data[k] for k in data.files if k != "stat__wald_cov"}
+    with open(path, "wb") as fh:
+        np.savez(fh, **arrays)
+
+
+def test_a_model_from_an_older_archive_can_be_saved_again(fitted_linear, tmp_path):
+    """save() wrote an archive that load() refused: a None among the arrays."""
+    gam, X, _ = fitted_linear
+    _saved_without_wald_cov(gam, tmp_path / "old.gam")
+    LinearGAM.load(tmp_path / "old.gam").save(tmp_path / "again.gam")
+    again = LinearGAM.load(tmp_path / "again.gam")
+    np.testing.assert_array_equal(
+        again.confidence_intervals(X), gam.confidence_intervals(X)
+    )
+
+
+def test_an_older_pickled_model_can_be_saved(fitted_linear, tmp_path):
+    """Such a model has no covariance for the tests: save() must not need it."""
+    gam, X, _ = fitted_linear
+    state = {k: v for k, v in gam.__dict__.items() if k != "_wald_cov"}
+    old = LinearGAM()
+    old.__dict__ = state
+    old.save(tmp_path / "old.gam")
+    loaded = LinearGAM.load(tmp_path / "old.gam")
+    np.testing.assert_array_equal(loaded.predict(X), gam.predict(X))
+
+
+def test_a_failed_save_keeps_the_previous_archive(fitted_linear, tmp_path):
+    """save() emptied the file first: an error cost the model already there."""
+    gam, _, _ = fitted_linear
+    path = tmp_path / "model.gam"
+    gam.save(path)
+    before = path.read_bytes()
+    broken = deepcopy(gam)
+    del broken.statistics_["se"]
+    with pytest.raises(KeyError):
+        broken.save(path)
+    assert path.read_bytes() == before
````

```bash
uv run --no-sync pytest -q origam/tests/test_persistence.py
```

Attendu : `3 failed, 5 passed`.

Commit : `test(save): older models save again, a failed save destroys nothing (RED)`

### Code

`/tmp/origam-patches/16-code.patch` (`git hash-object` : `e6b4b8388a82`)

````diff 16-code.patch
diff --git a/origam/origam.py b/origam/origam.py
--- a/origam/origam.py
+++ b/origam/origam.py
@@ -3,4 +3,5 @@
 import html
 import importlib.metadata
+import io
 import json
 import numbers
@@ -2238,6 +2239,6 @@ class GAM(Core, MetaTermMixin):
         self.statistics_["scale"] = self.distribution.scale
         self.statistics_["cov"] = cov_base * self.distribution.scale**2
-        # the frequentist sandwich, for the coefficient Wald tests only
-        # (the loaded pre-2.0 archives fall back to the posterior)
+        # the frequentist sandwich, for the Wald tests of the terms only: they
+        # run at the end of the fit, so save() leaves it out
         self._wald_cov = (
             wald_base * self.distribution.scale**2
@@ -2659,10 +2660,5 @@ class GAM(Core, MetaTermMixin):

         idxs = self.terms.get_coef_indices(term_i)
-        cov = getattr(self, "_wald_cov", None)
-        if cov is None:
-            # an archive saved before the two covariances were separated:
-            # the posterior is the only one it carries
-            cov = self.statistics_["cov"]
-        cov = cov[idxs][:, idxs]
+        cov = self._wald_cov[idxs][:, idxs]
         coef = self.coef_[idxs]
         Z = self.statistics_["confound_bases"][term_i]
@@ -4176,14 +4172,16 @@ class GAM(Core, MetaTermMixin):
         }

+        # in memory first: an error must not cost the archive already there
+        archive = io.BytesIO()
+        np.savez(
+            archive,
+            meta=np.array(json.dumps(meta)),
+            coef_=self.coef_,
+            stat__edof_per_coef=self.statistics_["edof_per_coef"],
+            stat__cov=self.statistics_["cov"],
+            stat__se=self.statistics_["se"],
+        )
         with open(path, "wb") as fh:
-            np.savez(
-                fh,
-                meta=np.array(json.dumps(meta)),
-                coef_=self.coef_,
-                stat__edof_per_coef=self.statistics_["edof_per_coef"],
-                stat__cov=self.statistics_["cov"],
-                stat__wald_cov=self._wald_cov,
-                stat__se=self.statistics_["se"],
-            )
+            fh.write(archive.getbuffer())

     @classmethod
@@ -4217,5 +4215,4 @@ class GAM(Core, MetaTermMixin):
                         "edof_per_coef": data["stat__edof_per_coef"],
                         "cov": data["stat__cov"],
-                        "wald_cov": data.get("stat__wald_cov"),
                         "se": data["stat__se"],
                     }
@@ -4300,7 +4297,4 @@ class GAM(Core, MetaTermMixin):
             gam.classes_ = np.asarray(classes_meta)
         gam.statistics_ = {**statistics_meta, **stats_arrays}
-        # the frequentist sandwich stays private: pre-2.0 archives carry
-        # none, and their p-values fall back to the posterior
-        gam._wald_cov = gam.statistics_.pop("wald_cov", None)
         gam.logs_ = defaultdict(list)
         return gam
````

Attendu avec la même commande : `8 passed`.

Commit : `fix(save): keep the Wald covariance out of the archive, write it at once`

## PR 17 : la doc dit ce que fait le code

- `docs/usage.md` affirme encore que les intervalles sont fréquentistes.
- La docstring de `TGAM.fit` parle encore de 10 passes.
- Dans `CHANGELOG.md`, l'entrée de la PR 77 a gardé les `+` d'un diff collé au début de ses 9 lignes.
- Il manque au changelog les 50 passes de `TGAM` et l'avertissement à l'import sans le C.

```bash
git switch -c docs/intervals main
```

`/tmp/origam-patches/17-code.patch` (`git hash-object` : `7ad3342f5500`)

````diff 17-code.patch
diff --git a/CHANGELOG.md b/CHANGELOG.md
--- a/CHANGELOG.md
+++ b/CHANGELOG.md
@@ -45,13 +45,19 @@ fixtures.
 - **`load`** raises `FileNotFoundError` on a missing file; it used to say
   "not a valid archive".
-+- **Breaking**: the coefficient covariance behind `statistics_["cov"]`,
-+  `se` and the confidence/prediction intervals is now the **Bayesian
-+  posterior variance** `(X'WX + S)^-1 scale^2`, as in mgcv (Wood 2006
-+  section 4.8) - the frequentist sandwich left out the smoothing bias
-+  and undercovered at nominal 95% wherever the penalty bites. Every
-+  interval bound moves. The p-values keep the frequentist Wald
-+  statistic (validated against exact OLS at `lam=0` and against the
-+  mgcv oracle at matched edof); a new `stat__wald_cov` entry carries it
-+  through the archives.
+- **`save`** leaves the existing archive alone when it fails: it used to
+  empty it first.
+- **Breaking**: the coefficient covariance behind `statistics_["cov"]`,
+  `se` and the confidence/prediction intervals is now the **Bayesian
+  posterior variance** `(X'WX + S)^-1 scale^2`, as in mgcv (Wood 2006
+  section 4.8) - the frequentist sandwich left out the smoothing bias
+  and undercovered at nominal 95% wherever the penalty bites. Every
+  interval bound moves. A direction that only a numerical load holds, such
+  as the level of a constrained spline against the intercept, is held fixed.
+  The p-values keep the frequentist Wald statistic (validated against exact
+  OLS at `lam=0` and against the mgcv oracle at matched edof). A model saved
+  before this change keeps its former intervals: refit it to get the new
+  ones.
+- **`TGAM`** alternates the scale and the mean for up to 50 passes. It
+  stopped at 10, before settling, and warned on almost every fit.
 - **`fit_fs`** no longer returns a flat model when `y` is tiny (around
   1e-6): the threshold under which a term counts as flat was absolute. So was
@@ -89,4 +95,6 @@ fixtures.
 - **Breaking**: Linux (x86_64, arm64) is the only supported platform; the
   binary wheels, with the C kernels, ship for it alone.
+- Importing origam without its C kernels warns that the NumPy ones, which
+  are slower, take over. `ORIGAM_DISABLE_NATIVE=1` chooses them silently.
 - `predict` keeps what does not depend on `X` from one call to the next: a
   row at a time, a model of 8 splines is about five times faster.
diff --git a/docs/usage.md b/docs/usage.md
--- a/docs/usage.md
+++ b/docs/usage.md
@@ -141,7 +141,8 @@ of the training data, with
   not an objective of `gridsearch`.
 - **Intervals** are pointwise, not simultaneous. They come from the
-  frequentist covariance of the coefficients, which leaves out the
-  smoothing bias: where the curve bends fast, they cover less than their
-  nominal level.
+  Bayesian posterior covariance of the coefficients, as in mgcv: it allows
+  for the smoothing bias, so that an interval covers about its nominal level
+  on average over the curve. Where the curve bends fast, it still covers
+  less.

 ## Persistence
diff --git a/origam/origam.py b/origam/origam.py
--- a/origam/origam.py
+++ b/origam/origam.py
@@ -2206,6 +2206,9 @@ class GAM(Core, MetaTermMixin):
             contains the spline basis for each feature evaluated at the input
         cov_base : array of shape (m, m)
-            scale-free frequentist covariance of the coefficients,
-            (V d^-1 U1'U1 d^-1 V') from the stable optimizer
+            scale-free posterior covariance of the coefficients, V d^-2 V'
+            from the stable optimizer: the intervals
+        wald_base : array of shape (m, m)
+            their scale-free frequentist covariance, V d^-1 U1'U1 d^-1 V':
+            the p-values
         weights : array-like shape (n_samples, ) or None, default: None
             containing sample weights
@@ -4752,5 +4755,5 @@ class TGAM(DistributionParamMixin, GAM):
         (Lange, Little and Taylor 1989): each PIRLS pass re-estimates
         the scale from the new mean fit; iterate until the relative
-        scale change drops below 1e-6, with a hard cap of 10 passes
+        scale change drops below 1e-6, with a hard cap of 50 passes
         (a warning is issued on exhaustion, mirroring the PIRLS
         convention).
````

```bash
NO_MKDOCS_2_WARNING=1 uv run --no-sync mkdocs build -q --strict --site-dir /tmp/origam-site && echo "doc construite"
grep -c "Bayesian posterior covariance" /tmp/origam-site/usage/index.html
```

Attendu : `doc construite`, puis `1`.

Commit : `docs: Bayesian intervals, 50 passes of TGAM, and a clean changelog`

## Pour finir

Une fois les trois PR fusionnées, la suite complète doit donner 786 tests réussis et 2 ignorés, avec et sans le C (`ORIGAM_DISABLE_NATIVE=1`). Hors Linux, où le C n'est pas compilé, ce sera 768 et 3 ignorés.

Rends un rapport avec, pour chaque PR : la sortie rouge, la sortie verte, le total de la suite complète et tout écart avec ce qui est annoncé ici.

## À la main, par le mainteneur

L'agent ne fait rien de cette partie.

1. **Publication.** L'essai à blanc du 31 décembre a réussi, mais il date d'avant les PR 74 à 77. Une fois ces trois PR fusionnées, relance `gh workflow run pypi.yml`.
2. **Modèles déjà sauvegardés.** Ceux d'avant la PR 77 gardent leurs anciens intervalles, plus étroits. Réajuste-les pour avoir les nouveaux.
3. **PR déjà ouvertes.** La 29 (exemples scikit-learn) et la 69 (mesures du bot) se fusionnent sans conflit.
4. **Une règle à ajouter à `AGENTS.md`, si tu es d'accord.** La PR 77 a réenregistré les 17 références d'un coup, alors que le fichier dit « reproduced, not regenerated ». Deux d'entre elles ont ainsi figé le défaut, et la suite est restée verte. Je propose : « When an output has to move, replace that output alone, scenario by scenario, and explain every jump. »
