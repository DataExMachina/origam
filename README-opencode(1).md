# origam : des résultats justes en production, sous Linux

Tu travailles à la racine du dépôt `origam`. Fais les PR ci-dessous. Les règles d'`AGENTS.md` s'appliquent.

Point de départ : `main` = `c0b45fe` (PR 58 fusionnée). Mets d'abord ton `main` local à jour avec `git switch main && git pull --ff-only`. S'il est plus récent, lis les nouveaux commits avant de commencer.

| PR | Branche | But |
|---|---|---|
| 1 | `fix/feature-units` | une variable linéaire de grande échelle garde sa pente et la constante |
| 2 | `fix/factor-codes` | un effet par catégorie, quels que soient les codes |
| 3 | `fix/confounded-p-values` | plus de p-value à 1,0 pour un effet évident |
| 4 | `fix/cyclic-penalty` | la pénalité des splines cycliques fait le tour du cercle |
| 5 | `fix/numpy-floor` | NumPy 1.24 au minimum |
| 6 | `perf/online-predict` | prédire une ligne cinq fois plus vite |
| 7 | `fix/load-errors` | des messages d'erreur justes |
| 8 | `docs/linux-and-claims` | la doc dit ce que fait le code, et Linux seulement |
| 9 | `bench/medians` | facultative : des tableaux de performance en médianes |

Les PR 1 et 2 passent en premier : elles corrigent des prédictions fausses, rendues sans avertissement.

Les PR 1 à 7 et la PR 9 sont indépendantes. Elles partent toutes de `main`, peuvent avancer en parallèle (une branche et un worktree chacune) et se fusionnent sans conflit dans n'importe quel ordre. La PR 8 vient après les PR 1 à 7.

## Règles

1. **Applique les patchs tels quels.** Ils ont été testés sous Linux (Python 3.13, NumPy 2.5, SciPy 1.16), avec et sans le C.
2. **Rouge, puis vert.** Applique le patch des tests, constate l'échec annoncé et commite. Applique ensuite le patch du code, constate le succès et commite.
3. **Arrête-toi à la fin de chaque PR.** Lance la suite complète et attends la relecture. Ne pousse rien et ne fusionne rien sans l'accord du mainteneur.
4. **N'élargis aucune tolérance et ne saute aucun test.** Les PR 3, 4 et 7 modifient chacune un test existant ; la raison est donnée à chaque fois. Si un résultat diffère de celui annoncé, arrête-toi et montre la sortie.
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

**Si ta machine n'est pas sous Linux**, cette commande ne teste que les noyaux NumPy, car le C n'y est pas compilé. Les résultats annoncés pour chaque PR restent les mêmes (vérifié sous Linux sans le C, pas sur un Mac). Une fois le commit fait, lance aussi la suite dans un conteneur :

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

Usage : `bash /tmp/origam-linux.sh`. Les commandes lancées dans le conteneur ont été testées, l'appel à Docker lui-même ne l'a pas été.

## Préparer les patchs

Si ce fichier est sur le disque, extrais les 16 patchs avec ce script (adapte le chemin) :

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

Prépare aussi le script de comparaison, utilisé dans les PR 1, 2 et 6 :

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

## PR 1 : l'unité d'une variable ne change plus le résultat

### Ce qui se passe

Le solveur annule les directions qu'il juge singulières. Il en juge sur les colonnes brutes : à côté d'une variable en octets, la constante paraît nulle et disparaît sans avertissement. Le défaut date de `bc36e58` (masque des petites valeurs singulières, #25). pyGAM ne l'a pas.

R² de `LinearGAM(l(0))` face à la droite des moindres carrés, pour `y = 5 + 2z` plus un bruit :

| Variable | origam | pyGAM 0.12 |
|---|---|---|
| octets, de 0 à 1e9 | −17,8 | 1,00 |
| horodatage en secondes, sur un an | 0,11 | 1,00 |
| montant, de 1e8 à 2e8 | 0,04 | 1,00 |

Toutes les familles sont touchées. Sur 300 modèles tirés au hasard, avec des variables réalistes (octets, dates, montants, comptes, âges), `main` s'écarte de pyGAM de plus de 10 % (ou échoue) 111 fois. Après le correctif, il en reste 4, dont 2 où pyGAM échoue aussi. La comparaison interne ne pouvait pas le voir : elle ne confronte origam qu'à ses propres versions, sur des variables entre 0 et 1.

Le correctif ramène les colonnes à la même norme avant de juger. Il règle deux défauts voisins :

- Le point de départ d'un GLM lève `LinAlgError` quand deux horodatages sont égaux.
- `sample()` ajoute 1,5e-8 à chaque variance. Pour une année, ses tirages sont 13 fois trop dispersés (pyGAM aussi).

### Tests

```bash
git switch -c fix/feature-units main
```

`/tmp/origam-patches/1-tests.patch` (`git hash-object` : `6495fc7f10a1`)

````diff 1-tests.patch
diff --git a/origam/tests/test_feature_units.py b/origam/tests/test_feature_units.py
new file mode 100644
--- /dev/null
+++ b/origam/tests/test_feature_units.py
@@ -0,0 +1,95 @@
+"""A linear feature may come in any unit: bytes, euros, a year, a timestamp.
+
+The solver zeroes the directions it takes for singular. It used to judge them
+on the raw columns: next to a feature in bytes, the intercept looked singular
+and was dropped without a word (an R2 of -15 instead of 0.79 below).
+"""
+
+import numpy as np
+import pytest
+
+from origam import GammaGAM, LinearGAM, LogisticGAM, PoissonGAM, f, l, s
+
+N = 1500
+
+
+def respond(family, rng, eta):
+    if family is LogisticGAM:
+        return (rng.uniform(size=N) < 1 / (1 + np.exp(3 - 2 * eta))).astype(int)
+    if family is PoissonGAM:
+        return rng.poisson(np.exp(eta / 1.5))
+    if family is GammaGAM:
+        return np.exp(eta / 2) * rng.gamma(5, 0.2, N)
+    return eta + rng.normal(scale=0.3, size=N)
+
+
+@pytest.mark.parametrize("unit", [1e9, 1e18])
+@pytest.mark.parametrize("family", [LinearGAM, LogisticGAM, PoissonGAM, GammaGAM])
+def test_the_unit_of_a_linear_feature_changes_nothing(family, unit):
+    rng = np.random.default_rng(4)
+    x, u, k = rng.uniform(1, 3, N), rng.uniform(size=N), rng.integers(0, 3, N)
+    y = respond(family, rng, 0.6 * x + np.sin(6 * u) + 0.2 * k)
+
+    def fit(x):
+        # lam=0: the penalty of l() is the only thing that has a unit
+        terms = l(0, lam=0) + s(1, n_splines=8) + f(2)
+        X = np.column_stack([x, u, k])
+        gam = family(terms).fit(X, y)
+        return gam, gam.predict_mu(X), gam.confidence_intervals(X)
+
+    gam, mu, ci = fit(x)
+    scaled, scaled_mu, scaled_ci = fit(x * unit)
+    np.testing.assert_allclose(scaled_mu, mu, rtol=1e-5)
+    np.testing.assert_allclose(scaled_ci, ci, rtol=1e-5)
+    np.testing.assert_allclose(
+        scaled.statistics_["edof"], gam.statistics_["edof"], rtol=1e-6
+    )
+    np.testing.assert_allclose(
+        scaled.statistics_["p_values"], gam.statistics_["p_values"], atol=1e-6
+    )
+
+
+@pytest.mark.parametrize(
+    "low, width",
+    [(0, 1e9), (1e8, 1e8), (1.7e9, 3.15e7), (1.7e18, 3.15e16)],
+    ids=["bytes", "revenue", "unix seconds", "unix nanoseconds"],
+)
+def test_linear_term_is_the_least_squares_line(low, width):
+    rng = np.random.default_rng(1)
+    z = rng.uniform(size=N)
+    y = 5 + 2 * z + rng.normal(scale=0.3, size=N)
+    line = np.polynomial.Polynomial.fit(z, y, 1)(z)
+    X = (low + width * z)[:, None]
+    np.testing.assert_allclose(LinearGAM(l(0)).fit(X, y).predict(X), line, atol=1e-4)
+
+
+def test_glm_starts_with_two_equal_timestamps():
+    """created_at == updated_at: the starting point raised LinAlgError."""
+    rng = np.random.default_rng(0)
+    u, stamp = rng.uniform(size=N), 1.7e9 + rng.uniform(0, 3e7, N)
+    y = respond(LogisticGAM, rng, 1.5 + np.sin(6 * u))
+    X = np.column_stack([u, stamp, stamp])
+    gam = LogisticGAM(s(0, by=1, n_splines=8) + s(0, by=2, n_splines=8)).fit(X, y)
+    assert gam.score(X, y) > 0.7
+
+
+@pytest.mark.parametrize("low, width", [(0, 1), (2000, 20), (2e4, 6e4)])
+def test_sample_spreads_like_the_standard_error(low, width):
+    """A jitter of 1.5e-8 on every variance gave a year draws 13 times too wide."""
+    rng = np.random.default_rng(4)
+    z, u = rng.uniform(size=N), rng.uniform(size=N)
+    y = 2 * z + np.sin(6 * u) + rng.normal(scale=0.3, size=N)
+    X = np.column_stack([low + width * z, u])
+    gam = LinearGAM(l(0) + s(1, n_splines=8)).fit(X, y)
+    draws = gam.sample(
+        X,
+        y,
+        quantity="mu",
+        sample_at_X=X[:40],
+        n_draws=2000,
+        n_bootstraps=1,
+        random_state=0,
+    )
+    low_ci, high_ci = gam.confidence_intervals(X[:40], width=0.95).T
+    ratio = draws.std(axis=0) / ((high_ci - low_ci) / (2 * 1.96))
+    np.testing.assert_allclose(ratio, 1.0, atol=0.1)
diff --git a/origam/tests/test_sparse_core.py b/origam/tests/test_sparse_core.py
--- a/origam/tests/test_sparse_core.py
+++ b/origam/tests/test_sparse_core.py
@@ -92,4 +92,13 @@ def test_solve_matches_legacy_svd_oracle():


+def test_solve_does_not_depend_on_the_units():
+    """Features in other units: the same solution, in the inverse units. The
+    raw spectrum then spans 36 decades, and the mask used to eat most of it."""
+    *_, A, rhs = _gam_like_system(seed=3)
+    units = 10.0 ** np.linspace(-9, 9, len(rhs))
+    coef = solve_normal_equations(A * units * units[:, None], rhs * units)
+    assert np.allclose(coef * units, solve_normal_equations(A, rhs), rtol=1e-5)
+
+
 def test_near_degenerate_with_ridge_matches_oracle():
     """A rank-deficient design with the production sqrt(EPS) ridge (the
````

```bash
uv run --no-sync pytest -q origam/tests/test_feature_units.py origam/tests/test_sparse_core.py
```

Attendu : `16 failed, 11 passed`.

Commit : `test(solver): the unit of a linear feature changes nothing (RED)`

### Code

`/tmp/origam-patches/1-code.patch` (`git hash-object` : `a576721ba27d`)

````diff 1-code.patch
diff --git a/origam/origam.py b/origam/origam.py
--- a/origam/origam.py
+++ b/origam/origam.py
@@ -1323,5 +1323,7 @@ class GAM(Core, MetaTermMixin):
         # solve the linear problem
         N, rhs = modelmat.gram(np.ones(len(y)), y_)
-        return np.linalg.solve(load_diagonal(N), rhs)
+        N = load_diagonal(N)
+        coef = solve_normal_equations(N, rhs)
+        return np.linalg.solve(N, rhs) if coef is None else coef

     def _legacy_coef(self, E, W, mm, z, mask, m, n):
@@ -1338,6 +1340,8 @@ class GAM(Core, MetaTermMixin):
         min_n_m = np.min([m, n, mask.sum()])

-        # SVD
-        U, d, Vt = np.linalg.svd(np.vstack([R, E]), full_matrices=False)
+        # SVD of unit columns: the cutoff must not depend on the features' units
+        stacked = np.vstack([R, E])
+        units = np.linalg.norm(stacked, axis=0)
+        U, d, Vt = np.linalg.svd(stacked / units, full_matrices=False)
         # invert, zeroing near-singular values (mgcv-style cutoff, #25)
         d_inv = _mask_small_singular_values(d)
@@ -1349,5 +1353,5 @@ class GAM(Core, MetaTermMixin):
         # update coefficients: coef = (V d^-1) U1' (Q' z), applied
         # on the fly (#575)
-        A1 = Vt_c.T * d_inv_c
+        A1 = Vt_c.T * d_inv_c / units[:, None]
         pseudo_data = W.dot(z)  # the legacy path consumes W z
         return A1.dot(U1.T.dot(Q.T.dot(pseudo_data))).flatten()
@@ -1436,11 +1440,19 @@ class GAM(Core, MetaTermMixin):

         # SVD
-        U, d, Vt = np.linalg.svd(np.vstack([R, E]), full_matrices=False)
+        stacked = np.vstack([R, E])
+        U, d, Vt = np.linalg.svd(stacked, full_matrices=False)
+        edof_per_coef = _edof_per_coef_from_svd(U[:n_effective, :], Vt.T)
         # invert, zeroing near-singular values (mgcv-style cutoff, #25)
         d_inv = _mask_small_singular_values(d)
+        units = np.ones(m)
+        if not d_inv.all():
+            # the unit of a feature (bytes, a timestamp) widens the spectrum
+            # without making anything singular: judge again on unit columns
+            units = np.linalg.norm(stacked, axis=0)
+            U, d, Vt = np.linalg.svd(stacked / units, full_matrices=False)
+            d_inv = _mask_small_singular_values(d)

         U1 = U[:n_effective, :n_effective]
-        A1 = Vt[:n_effective].T * d_inv[:n_effective]
-        edof_per_coef = _edof_per_coef_from_svd(U[:n_effective, :], Vt.T)
+        A1 = Vt[:n_effective].T * d_inv[:n_effective] / units[:, None]
         cov_base = A1.dot(U1.T.dot(U1)).dot(A1.T)
         return edof_per_coef, cov_base, self._term_confound_bases(R)
@@ -3946,5 +3958,5 @@ class GAM(Core, MetaTermMixin):
         mu = self.predict_mu(X)  # Wood pg. 198 step 1
         coef_bootstraps = [self.coef_]
-        cov_bootstraps = [load_diagonal(self.statistics_["cov"])]
+        cov_bootstraps = [self.statistics_["cov"]]

         for _ in range(n_bootstraps - 1):  # Wood pg. 198 step 2
@@ -3984,8 +3996,5 @@ class GAM(Core, MetaTermMixin):

             coef_bootstraps.append(gam.coef_)
-
-            cov = load_diagonal(gam.statistics_["cov"])
-
-            cov_bootstraps.append(cov)
+            cov_bootstraps.append(gam.statistics_["cov"])
         return coef_bootstraps, cov_bootstraps

@@ -4013,9 +4022,13 @@ class GAM(Core, MetaTermMixin):

         for bootstrap, draw_indices in bootstrap_index_to_draw_indices.items():
-            coef_draws[draw_indices] = np.random.multivariate_normal(
-                coef_bootstraps[bootstrap],
-                cov_bootstraps[bootstrap],
-                size=len(draw_indices),
+            # drawn in units of the standard errors: an absolute jitter on the
+            # diagonal swamps the variance of a slope per year or per byte
+            cov = cov_bootstraps[bootstrap]
+            se = np.sqrt(np.diag(cov).clip(0.0))
+            se[se == 0.0] = 1.0
+            draws = np.random.multivariate_normal(
+                np.zeros(len(se)), cov / se / se[:, None], size=len(draw_indices)
             )
+            coef_draws[draw_indices] = coef_bootstraps[bootstrap] + draws * se

         return coef_draws
diff --git a/origam/sparse_core.py b/origam/sparse_core.py
--- a/origam/sparse_core.py
+++ b/origam/sparse_core.py
@@ -7,5 +7,6 @@ penalized matrix ``A = N + penalty`` is factored with a symmetric
 eigendecomposition, and the solve applies the #25 singular-value mask
 translated to the eigenvalue cutoff (``lambda <= lambda_max * EPS``,
-equivalent to the legacy ``d <= d.max() * sqrt(EPS)`` rule). No n×m
+equivalent to the legacy ``d <= d.max() * sqrt(EPS)`` rule), once ``A``
+is scaled to a unit diagonal: the units of the features play no part. No n×m
 dense array is materialized in the iteration loop; only m×m work
 remains.
@@ -61,5 +62,5 @@ def solve_normal_equations(A, rhs):
         ``None`` for non-finite inputs, a non-finite spectrum, a
         non-positive spectrum, or a genuinely indefinite matrix
-        (min << -lambda_max*EPS) - the caller falls back to the legacy
+        (min < -m*lambda_max*EPS) - the caller falls back to the legacy
         dense path, whose cholesky owns the l2-escalation semantics.
         Rank-deficient systems are solved with the masked
@@ -71,11 +72,15 @@ def solve_normal_equations(A, rhs):
         return None

+    # unit diagonal: whether a direction is singular must not depend on the
+    # units of the features (a linear term in bytes would hide the intercept)
+    d = np.sqrt(np.clip(np.diag(A_dense), 0.0, None))
+    d[d == 0.0] = 1.0
     try:
-        lam, V = np.linalg.eigh(A_dense)
+        lam, V = np.linalg.eigh(A_dense / d / d[:, None])
     except np.linalg.LinAlgError:
         return None
     if not np.isfinite(lam).all() or lam.max() <= 0:
         return None
-    if lam.min() < -lam.max() * EPS:
+    if lam.min() < -lam.max() * EPS * len(lam):
         # genuinely indefinite: eps-noise negatives are handled by the
         # mask below, worse is not this module's contract
@@ -91,5 +96,5 @@ def solve_normal_equations(A, rhs):
     np.divide(1.0, lam, out=lam_inv, where=lam > cutoff)

-    coef = V @ (lam_inv * (V.T @ rhs))
+    coef = V @ (lam_inv * (V.T @ (rhs / d))) / d
     if not np.isfinite(coef).all():
         return None
````

Attendu avec la même commande : `27 passed`. Puis :

```bash
bash /tmp/origam-oracle.sh
```

Attendu : `0 failure(s)`. Les modèles aux variables ordinaires ne bougent pas.

Commit :

```text
fix(solver): judge singular directions on unit columns

The mask of bc36e58 (#25) was applied to the raw columns: next to a feature
in bytes or a timestamp, the intercept or the slope looked singular and was
dropped without a warning.
```

## PR 2 : un effet par catégorie, quels que soient les codes

### Ce qui se passe

`f()` découpe l'intervalle des codes en autant de tranches égales qu'il y a de niveaux. Des codes qui ne se suivent pas tombent donc dans la même tranche, sans avertissement. pyGAM a le même défaut.

- Codes 0, 1, 2 et 10, vraies moyennes 10, 15, 25 et 5 : origam prédit 16,9 pour les trois premiers.
- Codes 0 à 9 sans le 7, comme dans un pli de validation croisée : les niveaux 4 et 5, de moyennes 1 et 12, reçoivent tous les deux 7.
- Ajusté sur 0, 1 et 3, le modèle lit la catégorie inconnue 2 comme la 1.

Le correctif garde la liste des niveaux et donne une colonne à chacun. **Changement visible** : `predict` lève `ValueError` sur une catégorie jamais vue, même située entre deux codes connus. Une archive enregistrée avant ce correctif se relit comme avant.

### Tests

```bash
git switch -c fix/factor-codes main
```

`/tmp/origam-patches/2-tests.patch` (`git hash-object` : `0348fee8f58e`)

````diff 2-tests.patch
diff --git a/origam/tests/test_factor_codes.py b/origam/tests/test_factor_codes.py
new file mode 100644
--- /dev/null
+++ b/origam/tests/test_factor_codes.py
@@ -0,0 +1,100 @@
+"""Category codes are names: they need not follow each other.
+
+The range of the codes used to be cut into as many equal bins as there are
+levels. With the codes 0, 1, 2 and 10, the first three shared a bin, hence one
+effect: 16.9 for true means of 10, 15 and 25, without a warning.
+"""
+
+import json
+import pickle
+
+import numpy as np
+import pytest
+
+from origam import LinearGAM, f, s, te
+
+MEANS = np.array([10.0, 15.0, 25.0, 5.0])
+
+
+def data(codes, n=800):
+    """The same four groups, whatever they are called."""
+    rng = np.random.default_rng(0)
+    group = rng.integers(0, 4, n)
+    X = np.column_stack([rng.uniform(size=n), np.asarray(codes, dtype=float)[group]])
+    return X, MEANS[group] + rng.normal(size=n)
+
+
+GAPS = [
+    [0, 1, 2, 10],
+    [1, 2, 3, 100],
+    [38, 69, 74, 75],
+    [-1, 0, 7, 8],
+    [0.5, 1, 1.5, 9],
+]
+
+
+@pytest.mark.parametrize("codes", GAPS, ids=str)
+def test_the_codes_play_no_part_in_the_fit(codes):
+    X, y = data([0, 1, 2, 3])
+    expected = LinearGAM(f(1) + s(0, n_splines=6)).fit(X, y).predict(X)
+    X, y = data(codes)
+    gam = LinearGAM(f(1) + s(0, n_splines=6)).fit(X, y)
+    np.testing.assert_allclose(gam.predict(X), expected)
+    np.testing.assert_allclose(gam.lpmatrix(X) @ gam.coef_, expected)
+    groups = [gam.predict(X)[X[:, 1] == code].mean() for code in codes]
+    np.testing.assert_allclose(groups, MEANS, atol=0.3)
+
+
+def test_the_codes_play_no_part_in_a_tensor():
+    terms = te(s(0, n_splines=5), f(1))
+    X, y = data([0, 1, 2, 3])
+    expected = LinearGAM(terms).fit(X, y).predict(X)
+    X, y = data([2, 3, 5, 20])
+    np.testing.assert_allclose(LinearGAM(terms).fit(X, y).predict(X), expected)
+
+
+@pytest.mark.parametrize("code", [2, 1.4, 5])
+@pytest.mark.parametrize("terms", [f(1), te(s(0, n_splines=5), f(1))], ids=str)
+def test_an_unseen_category_is_refused(terms, code):
+    """2 was read as 1, the category that shared its bin."""
+    X, y = data([0, 1, 3, 10])
+    gam = LinearGAM(terms).fit(X, y)
+    new = np.array([[0.5, code]])
+    for method in (gam.predict, gam.confidence_intervals, gam.lpmatrix):
+        with pytest.raises(ValueError, match=rf"unseen at fit time: \[{float(code)}\]"):
+            method(new)
+
+
+def test_a_plot_may_fall_between_two_categories():
+    X, y = data([0, 1, 3, 10])
+    gam = LinearGAM(f(1)).fit(X, y)
+    curve = gam.partial_dependence(0, gam.generate_X_grid(0, n=400))
+    levels = gam.partial_dependence(0, np.array([[0, c] for c in (0, 1, 3, 10)]))
+    np.testing.assert_allclose(np.unique(curve.round(9)), np.unique(levels.round(9)))
+
+
+def test_the_levels_are_saved(tmp_path):
+    X, y = data([1, 2, 3, 100])
+    gam = LinearGAM(f(1)).fit(X, y)
+    gam.save(tmp_path / "model.npz")
+    for copy in (
+        LinearGAM.load(tmp_path / "model.npz"),
+        pickle.loads(pickle.dumps(gam)),
+    ):
+        np.testing.assert_array_equal(copy.predict(X), gam.predict(X))
+        with pytest.raises(ValueError, match="unseen"):
+            copy.predict([[0.5, 50]])
+
+
+def test_an_archive_without_levels_still_loads(tmp_path):
+    """Saved before the levels were kept: read with the bins of its fit."""
+    X, y = data([0, 1, 2, 3])
+    gam = LinearGAM(f(1)).fit(X, y)
+    gam.save(tmp_path / "new.npz")
+    with np.load(tmp_path / "new.npz") as archive:
+        arrays = dict(archive)
+    meta = json.loads(str(arrays["meta"]))
+    assert meta["term_knots"][0].pop("levels") == [0, 1, 2, 3]
+    np.savez(tmp_path / "old.npz", **{**arrays, "meta": np.array(json.dumps(meta))})
+    old = LinearGAM.load(tmp_path / "old.npz")
+    np.testing.assert_allclose(old.predict(X), gam.predict(X))
````

```bash
uv run --no-sync pytest -q origam/tests/test_factor_codes.py
```

Attendu : `15 failed`.

Commit : `test(terms): category codes need not follow each other (RED)`

### Code

`/tmp/origam-patches/2-code.patch` (`git hash-object` : `126f8b4336ce`)

````diff 2-code.patch
diff --git a/origam/origam.py b/origam/origam.py
--- a/origam/origam.py
+++ b/origam/origam.py
@@ -126,5 +126,5 @@ def _collect_knots(terms):
     recursively.

-    n_splines is data-derived for factor terms (the level count) and
+    n_splines and the levels are data-derived for factor terms and
     must be restored for the coefficient layout to match the saved
     coefficients.
@@ -137,4 +137,5 @@ def _collect_knots(terms):
             knots = getattr(term, "edge_knots_", None)
             n_splines = getattr(term, "n_splines", None)
+            levels = getattr(term, "levels_", None)
             state.append(
                 {
@@ -143,4 +144,5 @@ def _collect_knots(terms):
                     ),
                     "n_splines": None if n_splines is None else int(n_splines),
+                    "levels": None if levels is None else levels.tolist(),
                 }
             )
@@ -289,4 +291,6 @@ def _restore_knots(terms, state):
             if knots.get("n_splines") is not None:
                 term.n_splines = int(knots["n_splines"])
+            if knots.get("levels") is not None:
+                term.levels_ = np.asarray(knots["levels"], dtype=float)
         elif knots is not None:
             term.edge_knots_ = np.asarray(knots)
@@ -832,4 +836,5 @@ class GAM(Core, MetaTermMixin):
             verbose=self.verbose,
         )
+        self.terms._refuse_unseen_levels(X)

         lp = self._term_design(X).dot(self.coef_)
@@ -911,4 +916,5 @@ class GAM(Core, MetaTermMixin):
             verbose=self.verbose,
         )
+        self.terms._refuse_unseen_levels(X)

         return self.terms.build_columns(X, term=term)
@@ -2685,4 +2691,5 @@ class GAM(Core, MetaTermMixin):
             verbose=self.verbose,
         )
+        self.terms._refuse_unseen_levels(X)

         return self._get_quantiles(X, width, quantiles, prediction=False)
@@ -4525,4 +4532,5 @@ class LinearGAM(GAM):
             verbose=self.verbose,
         )
+        self.terms._refuse_unseen_levels(X)

         return self._get_quantiles(X, width, quantiles, prediction=True)
diff --git a/origam/terms.py b/origam/terms.py
--- a/origam/terms.py
+++ b/origam/terms.py
@@ -364,4 +364,7 @@ class Term(Core):
         raise NotImplementedError

+    def _refuse_unseen_levels(self, X):
+        """Raise ValueError on a category that the fit has not seen."""
+
     def build_penalties(self, verbose=False):
         """
@@ -1463,11 +1466,42 @@ class FactorTerm(SplineTerm):
         # n_splines (the level count) must be set before super().compile:
         # the sum-to-zero transform is sized by it
-        self.n_splines = len(np.unique(dense_col(X[:, self.feature])))
-        self.edge_knots_ = gen_edge_knots(
-            dense_col(X[:, self.feature]), self.dtype, verbose=verbose
-        )
+        self.levels_ = np.unique(dense_col(X[:, self.feature]))
+        self.n_splines = len(self.levels_)
+        self.edge_knots_ = gen_edge_knots(self.levels_, self.dtype, verbose=verbose)
         super(FactorTerm, self).compile(X, verbose=verbose)
         return self

+    def _basis_runs(self, X):
+        """One indicator per level, wherever its code lies.
+
+        A value between two codes (the grid of a plot) goes to the nearest one.
+        """
+        if not hasattr(self, "levels_"):  # loaded from an earlier version
+            return super()._basis_runs(X)
+        middles = (self.levels_[1:] + self.levels_[:-1]) / 2
+        level = np.searchsorted(middles, dense_col(X[:, self.feature]), side="right")
+        return level.astype(np.int32), np.ones((len(level), 1))
+
+    def _raw_columns(self, X, verbose=False):
+        level, ones = self._basis_runs(X)
+        rows = np.arange(len(level), dtype=np.int32)
+        return sp.sparse.csc_array(
+            (ones.ravel(), (rows, level)), shape=(len(level), self.n_splines)
+        )
+
+    def _column_sums(self, X):
+        return self._raw_columns(X).sum(axis=0)
+
+    def _refuse_unseen_levels(self, X):
+        if not hasattr(self, "levels_"):
+            return
+        x = dense_col(X[:, self.feature])
+        unseen = x != self.levels_[self._basis_runs(X)[0]]
+        if unseen.any():
+            raise ValueError(
+                f"feature {self.feature} has categories unseen at fit time: "
+                f"{np.unique(x[unseen]).tolist()}"
+            )
+
     def build_columns(self, X, verbose=False):
         """Construct the model matrix columns for the term.
@@ -1938,4 +1972,8 @@ class TensorTerm(SplineTerm, MetaTermMixin):
         return sp.sparse.csc_array(splines)

+    def _refuse_unseen_levels(self, X):
+        for term in self._terms:
+            term._refuse_unseen_levels(X)
+
     def _raw_width(self):
         return int(np.prod([t._raw_width() for t in self._terms]))
@@ -2378,4 +2416,8 @@ class TermList(Core, MetaTermMixin):
         return self

+    def _refuse_unseen_levels(self, X):
+        for term in self._terms:
+            term._refuse_unseen_levels(X)
+
     def pop(self, i=None):
         """Remove the ith term from the term list.
diff --git a/origam/utils.py b/origam/utils.py
--- a/origam/utils.py
+++ b/origam/utils.py
@@ -688,5 +688,5 @@ def gen_edge_knots(data, dtype, verbose=True):
     Generate uniform knots from data including the edges of the data.

-    for discrete data, assumes k categories in [0, k-1] interval
+    for discrete data, the range of the codes with a margin of one half

     Parameters
````

Attendu avec la même commande : `15 passed`. Puis :

```bash
bash /tmp/origam-oracle.sh
```

Attendu : `0 failure(s)`. Les codes qui se suivent donnent les mêmes résultats qu'avant.

Commit : `fix(terms): one column per category, whatever its code`

## PR 3 : des p-values justes pour des termes corrélés

### Ce qui se passe

`_term_confound_bases` déclare « non testable » toute direction que les autres termes prédisent à plus de 92 %, et la p-value vaut alors 1,0. Une année suffit, car elle est presque constante à côté de l'intercept. Deux variables corrélées à 0,96 suffisent aussi. Sur une tendance de 2000 à 2019, les moindres carrés donnent 1e-242 et origam 1,0.

**Note de conception.** Seule une combinaison exacte des autres termes n'a rien à tester. Une direction mal déterminée a une grande variance, et le test de Wald en tient déjà compte. Référence : le test t exact des moindres carrés, à `lam=0`.

- Sur 600 p-values comparées au test exact, 279 valaient 1,0 à tort. Il n'en reste aucune, et le plus grand écart est de 2e-6.
- Sous l'hypothèse nulle, le test rejette toujours environ 5 % du temps.
- Effet secondaire : pour deux splines indépendantes, la puissance baisse un peu (0,52 à 0,47 sur un petit effet), car le test compte aussi des directions mal connues. Pour deux splines corrélées à 0,99, elle monte de 0,30 à 0,65.

Le test existant de `test_confounded_models.py` recopie le seuil de 0,08 pour calculer les bases attendues. Le patch y met le nouveau seuil. La tolérance de la comparaison ne change pas. Il range aussi les imports de `test_x1_pvalues.py`, car la CI contrôle en entier chaque fichier modifié.

### Tests

```bash
git switch -c fix/confounded-p-values main
```

`/tmp/origam-patches/3-tests.patch` (`git hash-object` : `a1897e31a617`)

````diff 3-tests.patch
diff --git a/origam/tests/test_confounded_models.py b/origam/tests/test_confounded_models.py
--- a/origam/tests/test_confounded_models.py
+++ b/origam/tests/test_confounded_models.py
@@ -30,5 +30,5 @@ def exact_confounds(gam, X):
         residual = A[:, own] - A[:, rest] @ fitted
         ev, U = np.linalg.eigh(residual.T @ residual)
-        Z = U[:, ev <= 0.08]
+        Z = U[:, ev <= 1e-10]
         bases.append(np.linalg.qr(Z / d[own, None])[0] if Z.shape[1] else None)
     return bases
diff --git a/origam/tests/test_x1_pvalues.py b/origam/tests/test_x1_pvalues.py
--- a/origam/tests/test_x1_pvalues.py
+++ b/origam/tests/test_x1_pvalues.py
@@ -29,5 +29,5 @@ import numpy as np
 import pytest

-from origam import LinearGAM, l, f, s
+from origam import LinearGAM, f, l, s


@@ -75,4 +75,21 @@ def _ols_factor_pvalue(X, y):


+def _ols_t_pvalues(X, y):
+    """Exact two-sided t-tests of y ~ X + 1, the intercept last."""
+    from scipy import stats as st
+
+    # solved on centered columns, then carried back to the raw ones
+    mean = X.mean(axis=0)
+    Z = X - mean
+    cov = np.linalg.inv(Z.T @ Z)
+    slopes = cov @ (Z.T @ y)
+    residuals = y - y.mean() - Z @ slopes
+    df = len(y) - X.shape[1] - 1
+    sigma2 = residuals @ residuals / df
+    estimates = np.append(slopes, y.mean() - mean @ slopes)
+    variances = np.append(np.diag(cov), 1 / len(y) + mean @ cov @ mean)
+    return 2 * st.t.sf(np.abs(estimates) / np.sqrt(sigma2 * variances), df)
+
+
 def test_factor_term_pvalue_matches_ols_oracle():
     """jonathan-taylor (#163): at lam=0, linear-only p-values agree with
@@ -170,4 +187,31 @@ def test_mixed_scale_linear_terms_get_exact_pvalues():


+@pytest.mark.parametrize("rho", [0.9, 0.97, 0.9999])
+def test_correlated_linear_terms_get_exact_pvalues(rho):
+    """A term that the other terms predict very well is still testable: only
+    an exact combination of them is not. The verdict used to fall at 92%,
+    that is a correlation of 0.96, and both terms were reported at 1.0."""
+    rng = np.random.default_rng(3)
+    a, b = rng.normal(size=(2, 500))
+    X = np.column_stack([a, rho * a + np.sqrt(1 - rho**2) * b])
+    y = X @ [0.1, 0.1] + rng.normal(size=500)
+    gam = LinearGAM(l(0) + l(1), lam=0).fit(X, y)
+    np.testing.assert_allclose(
+        gam.statistics_["p_values"], _ols_t_pvalues(X, y), rtol=1e-4
+    )
+
+
+@pytest.mark.parametrize("low, width", [(2000, 20), (150, 40)])
+def test_feature_far_from_zero_gets_exact_pvalues(low, width):
+    """Next to an intercept, a year or a height is a constant plus a small
+    deviation: the slope and the intercept both came out at 1.0."""
+    rng = np.random.default_rng(3)
+    x = low + width * rng.uniform(size=(500, 1))
+    y = 0.6 * (x[:, 0] - low) / width + rng.normal(size=500)
+    gam = LinearGAM(l(0), lam=0).fit(x, y)
+    slope, _ = _ols_t_pvalues(x, y)
+    np.testing.assert_allclose(gam.statistics_["p_values"][0], slope, rtol=1e-3)
+
+
 # ---------------------------------------------------------------------------
 # mgcv oracle (#163 X1 acceptance: "consistent with mgcv"). Fixture generated
````

```bash
uv run --no-sync pytest -q origam/tests/test_x1_pvalues.py origam/tests/test_confounded_models.py
```

Attendu : `8 failed, 9 passed`.

Commit : `test(stats): exact p-values for correlated and uncentered linear terms (RED)`

### Code

`/tmp/origam-patches/3-code.patch` (`git hash-object` : `8875ccf0f8ae`)

````diff 3-code.patch
diff --git a/origam/origam.py b/origam/origam.py
--- a/origam/origam.py
+++ b/origam/origam.py
@@ -1474,16 +1474,14 @@ class GAM(Core, MetaTermMixin):
         coefficient directions the data cannot test *given the other
         terms*: exact confounds (a factor's indicators against the
-        intercept), the spline constant against the intercept, and
-        near-confounded / weakly data-supported directions. The
+        intercept) and the spline constant against the intercept. The
         sqrt(EPS) ridge in the covariance renders them spuriously
         estimable; _compute_p_value excludes them from the Wald score
         and reference df.

-        Tolerance 0.08 on the equilibrated (correlation-scale)
-        residual spectrum: a direction the other terms predict >= ~92%
-        of is treated as untestable. Measured on the X1b fixtures
-        (n=300): flagged directions at 0.046-0.052, kept directions at
-        >= 0.124 (~1.6x margin on each side); fully-confounded 1x1
-        blocks land at ~1e-16. The spectra are read off the inverse of
+        Tolerance 1e-10 on the equilibrated (correlation-scale)
+        residual spectrum, i.e. rounding: an exact confound lands at
+        ~1e-16. A direction that the other terms merely predict well
+        stays testable - its variance already says how little the data
+        know about it. The spectra are read off the inverse of
         the R factor itself, never off a pseudo-inverse of N_rr: near
         confounds among the *other* terms sit right at a pseudo-inverse
@@ -1510,5 +1508,5 @@ class GAM(Core, MetaTermMixin):
                 continue
             U, sv, _ = np.linalg.svd(K[start:stop], full_matrices=False)
-            Z = U[:, sv**-2.0 <= 0.08]
+            Z = U[:, sv**-2.0 <= 1e-10]
             if not Z.shape[1]:
                 bases.append(None)
````

Attendu avec la même commande : `17 passed`.

La comparaison `origam-oracle.sh` signalerait ici des écarts sur `p_values` et `search:p_values`, et sur rien d'autre : c'est le but de la PR.

Commit : `fix(stats): only an exact confound is untestable`

## PR 4 : la pénalité des splines cycliques

### Ce qui se passe

La matrice de `basis="cp"` devrait pénaliser les différences entre coefficients voisins, le premier suivant le dernier. Elle relie les premiers coefficients à d'autres que leurs voisins. pyGAM a le même défaut.

- Avec `lam=1e9`, il reste 3 degrés de liberté au lieu d'un.
- Couper le cercle ailleurs change la prédiction : jusqu'à 15 % dans les tests ci-dessous.

**Note de conception.** Pénalité attendue : la somme des carrés des différences prises autour du cercle, comme `bs="cp"` dans mgcv. Sur un cosinus bruité, l'erreur moyenne après `gridsearch` passe de 0,091 à 0,063. Sur un pic étroit, elle ne change pas (0,094 et 0,096).

`test_cyclic_p_spline_custom_period` ajuste un signal carré avec la pénalité par défaut. Il ne passait que parce que la matrice fausse ne pénalisait pas ce signal. Le patch y met `lam=0`.

### Tests

```bash
git switch -c fix/cyclic-penalty main
```

`/tmp/origam-patches/4-tests.patch` (`git hash-object` : `6f6defeca7d2`)

````diff 4-tests.patch
diff --git a/origam/tests/test_cyclic_penalty.py b/origam/tests/test_cyclic_penalty.py
new file mode 100644
--- /dev/null
+++ b/origam/tests/test_cyclic_penalty.py
@@ -0,0 +1,61 @@
+"""The penalty of a cyclic spline goes around the circle.
+
+It is the sum of the squared differences of the coefficients, the first one
+following the last one: that of mgcv's ``bs="cp"``. The matrix tied the first
+coefficients to the wrong ones, so a fit depended on where the circle is cut.
+"""
+
+import numpy as np
+import pytest
+
+from origam import LinearGAM, s, te
+from origam.penalties import periodic
+
+
+def noisy_wave(n=400):
+    rng = np.random.default_rng(0)
+    x = rng.uniform(size=n)
+    return x, 3 + np.cos(2 * np.pi * x) + rng.normal(scale=0.5, size=n)
+
+
+def cyclic(lam=10):
+    return s(0, basis="cp", n_splines=10, edge_knots=[0, 1], lam=lam)
+
+
+@pytest.mark.parametrize("order", [1, 2, 3])
+@pytest.mark.parametrize("n", [2, 5, 12])
+def test_penalty_sums_the_squared_differences_around_the_circle(n, order):
+    coef = np.random.default_rng(n).normal(size=n)
+    differences = coef
+    for _ in range(order):
+        differences = np.roll(differences, -1) - differences
+    P = periodic(n, None, derivative=order).toarray()
+    np.testing.assert_allclose(coef @ P @ coef, differences @ differences)
+
+
+def test_the_fit_does_not_depend_on_where_the_circle_is_cut():
+    x, y = noisy_wave()
+    turned = (x + 0.3) % 1  # three knots further
+    fit = LinearGAM(cyclic()).fit(x[:, None], y).predict(x[:, None])
+    other = LinearGAM(cyclic()).fit(turned[:, None], y).predict(turned[:, None])
+    np.testing.assert_allclose(other, fit, rtol=1e-6)
+
+
+def test_a_huge_penalty_leaves_a_constant():
+    x, y = noisy_wave()
+    gam = LinearGAM(cyclic(lam=1e9)).fit(x[:, None], y)
+    assert gam.statistics_["edof"] == pytest.approx(1, abs=1e-3)
+    np.testing.assert_allclose(gam.predict(x[:, None]), y.mean(), atol=1e-3)
+
+
+def test_tensor_with_a_cyclic_margin():
+    x, y = noisy_wave()
+    X = np.column_stack([x, np.random.default_rng(1).uniform(size=len(x))])
+    turned = np.column_stack([(x + 0.5) % 1, X[:, 1]])
+
+    def fit(X):
+        clock = s(0, basis="cp", n_splines=6, edge_knots=[0, 1])
+        gam = LinearGAM(te(clock, s(1, n_splines=5), lam=10)).fit(X, y)
+        return gam.predict(X)
+
+    np.testing.assert_allclose(fit(turned), fit(X), rtol=1e-6)
diff --git a/origam/tests/test_terms.py b/origam/tests/test_terms.py
--- a/origam/tests/test_terms.py
+++ b/origam/tests/test_terms.py
@@ -288,5 +288,6 @@ def test_cyclic_p_spline_custom_period():

     # when modeling the full period, we get close with a periodic basis
-    gam = LinearGAM(s(0, basis="cp", n_splines=4, spline_order=0)).fit(X, y)
+    # (lam=0: the penalty smooths a square wave)
+    gam = LinearGAM(s(0, basis="cp", n_splines=4, spline_order=0, lam=0)).fit(X, y)
     assert np.allclose(gam.predict(X), y)
     assert np.allclose(gam.edge_knots_[0], [0, 1])
````

```bash
uv run --no-sync pytest -q origam/tests/test_cyclic_penalty.py origam/tests/test_terms.py
```

Attendu : `12 failed, 28 passed, 1 skipped`.

Commit : `test(penalties): the penalty of a cyclic spline goes around the circle (RED)`

### Code

`/tmp/origam-patches/4-code.patch` (`git hash-object` : `1dd6f494c8b1`)

````diff 4-code.patch
diff --git a/origam/penalties.py b/origam/penalties.py
--- a/origam/penalties.py
+++ b/origam/penalties.py
@@ -32,19 +32,7 @@ def derivative(n, coef, derivative=2, periodic=False):
         # no derivative for constant functions
         return sp.sparse.csc_array([[0.0]])
-    D = sparse_diff(
-        sp.sparse.identity(n + 2 * derivative * periodic).tocsc(), n=derivative
-    ).tolil()
-
-    if periodic:
-        # wrap penalty
-        cols = D[:, :derivative]
-        D[:, -2 * derivative : -derivative] += cols * (-1) ** derivative
-
-        # do symmetric operation on lower half of matrix
-        n_rows = int((n + 2 * derivative) / 2)
-        D[-n_rows:] = D[:n_rows][::-1, ::-1]
-
-        # keep only the center of the augmented matrix
-        D = D[derivative:-derivative, derivative:-derivative]
+    # around the circle, the first coefficients follow the last ones
+    columns = np.arange(n + derivative * periodic) % n
+    D = sparse_diff(sp.sparse.identity(n).tocsc()[:, columns], n=derivative)
     return D.dot(D.T).tocsc()

````

Attendu avec la même commande : `40 passed, 1 skipped`.

La comparaison `origam-oracle.sh` signalerait ici des écarts sur les 64 modèles qui contiennent une spline cyclique, et sur aucun autre.

Commit : `fix(penalties): wrap the differences of a cyclic spline`

## PR 5 : NumPy 1.24 au minimum

NumPy 1.23.5 embarque OpenBLAS 0.3.20, qui calcule faux sur les Xeon récents (AVX512-BF16) : l'erreur relative d'un produit de matrices y dépasse 100 %, et 109 tests échouent. C'est très probablement la cause du job `oldest-dependencies` instable, qui dépend de la machine tirée par GitHub. `OPENBLAS_CORETYPE=Haswell` cache le problème sans protéger les utilisateurs. NumPy 1.24.0 calcule juste.

```bash
git switch -c fix/numpy-floor main
```

`/tmp/origam-patches/5-code.patch` (`git hash-object` : `2cfb41018d0e`)

````diff 5-code.patch
diff --git a/.github/workflows/ci.yml b/.github/workflows/ci.yml
--- a/.github/workflows/ci.yml
+++ b/.github/workflows/ci.yml
@@ -173,14 +173,12 @@ jobs:
     # the floors of pyproject.toml: every other job installs the newest
     # releases and would not notice a function that the oldest ones lack
-    - run: uv pip install --system -e ".[dev]" "numpy==1.23.5" "scipy==1.15.0"
-    # the golden references come from a recent NumPy: with 1.23.5 the AIC of
+    - run: uv pip install --system -e ".[dev]" "numpy==1.24.0" "scipy==1.15.0"
+    # the golden references come from a recent NumPy: with 1.24.0 the AIC of
     # the weighted case differs by 4e-9, above their tolerance of 1e-9
-    # OpenBLAS picks its kernels from the CPU at runtime: the fleet's VMs
-    # differ, so the same single-threaded inputs (the threads are pinned
-    # below) reduce in a different order - marginal PIRLS fits converge on
-    # one host and diverge on the next (green->red->green observed with
-    # byte-identical inputs). CORETYPE forces one kernel path everywhere.
+    # NumPy 1.23.5 is out: its OpenBLAS (0.3.20) multiplies matrices wrongly
+    # on the CPUs with AVX512-BF16, so the job followed the VM it was given.
+    # Do not pin OPENBLAS_CORETYPE here: it would hide the next one.
     - run: >-
-        env OPENBLAS_NUM_THREADS=1 OPENBLAS_CORETYPE=Haswell
+        env OPENBLAS_NUM_THREADS=1
         pytest origam/tests -q
         --ignore=origam/tests/test_benchmarks.py
diff --git a/README.md b/README.md
--- a/README.md
+++ b/README.md
@@ -116,5 +116,5 @@ run the NumPy kernels — the [platform notes](#wheels-and-kernels-per-platform)
 at the bottom of this page.

-Requires Python 3.11–3.15, NumPy ≥ 1.23.5 and SciPy ≥ 1.15 (Python 3.15
+Requires Python 3.11–3.15, NumPy ≥ 1.24 and SciPy ≥ 1.15 (Python 3.15
 uses a separate SciPy range).

diff --git a/docs/index.md b/docs/index.md
--- a/docs/index.md
+++ b/docs/index.md
@@ -147,5 +147,5 @@ pip install git+https://github.com/DataExMachina/origam.git
 ```

-Requirements: Python 3.11–3.15, NumPy ≥ 1.23.5 and SciPy ≥ 1.15 (Python
+Requirements: Python 3.11–3.15, NumPy ≥ 1.24 and SciPy ≥ 1.15 (Python
 3.15 uses a separate SciPy range — see `pyproject.toml`). Binary wheels
 with the C kernels ship for Linux (x86_64, arm64); every other platform
diff --git a/pyproject.toml b/pyproject.toml
--- a/pyproject.toml
+++ b/pyproject.toml
@@ -30,5 +30,5 @@ classifiers = [

 dependencies = [
-    "numpy>=1.23.5",
+    "numpy>=1.24",
     "progressbar2>=4.2.0,<5",
     "scipy>=1.15,<1.17; python_version < '3.15'",
diff --git a/uv.lock b/uv.lock
--- a/uv.lock
+++ b/uv.lock
@@ -1969,5 +1969,5 @@ requires-dist = [
     { name = "mkdocstrings", extras = ["python"], marker = "extra == 'dev'", specifier = ">=0.27.0" },
     { name = "mock", marker = "extra == 'dev'", specifier = ">=5.0.1,<6" },
-    { name = "numpy", specifier = ">=1.23.5" },
+    { name = "numpy", specifier = ">=1.24" },
     { name = "pandas", marker = "extra == 'dev'", specifier = ">=2.0" },
     { name = "progressbar2", specifier = ">=4.2.0,<5" },
````

```bash
uv lock --check
rm -rf /tmp/origam-oldest && uv venv -q --python 3.11 /tmp/origam-oldest
VIRTUAL_ENV=/tmp/origam-oldest uv pip install -q -e ".[dev]" "numpy==1.24.0" "scipy==1.15.0"
OPENBLAS_NUM_THREADS=1 /tmp/origam-oldest/bin/python -m pytest origam/tests -q \
    --ignore=origam/tests/test_benchmarks.py --ignore=origam/tests/test_golden_outputs.py
```

Attendu : `uv lock --check` réussit et aucun test n'échoue.

Commit : `fix(deps): require NumPy 1.24`

## PR 6 : prédire une ligne sans tout reconstruire

### Ce qui se passe

Une API appelle `predict` une ligne à la fois. Chaque appel reconstruit la structure du modèle, qui ne dépend pas de `X` : 0,57 ms sur 0,8 ms. Les gains annoncés à 100 000 lignes ne se voient donc pas en ligne.

Le correctif garde cette structure tant que les coefficients ne changent pas. Médianes pour 8 splines et une ligne, avec le C : pyGAM 1,12 ms, `main` 0,79 ms, après le patch 0,14 ms. Sans le C, le temps est divisé par deux seulement (1,14 à 0,50 ms).

Il corrige aussi un piège : après `set_params(spline_order=2)` sans nouvel ajustement, `predict` lisait les anciens coefficients avec la nouvelle base.

### Tests

```bash
git switch -c perf/online-predict main
```

`/tmp/origam-patches/6-tests.patch` (`git hash-object` : `adc494e7a74a`)

````diff 6-tests.patch
diff --git a/origam/tests/test_online_predict.py b/origam/tests/test_online_predict.py
new file mode 100644
--- /dev/null
+++ b/origam/tests/test_online_predict.py
@@ -0,0 +1,103 @@
+"""Predictions of a few rows: an API calls predict once per request.
+
+Only the basis values depend on X. The rest of the design took 0.6 ms of the
+0.8 ms of a one-row predict, and was built again at every call.
+"""
+
+import pickle
+from concurrent.futures import ThreadPoolExecutor
+
+import numpy as np
+import pytest
+
+from origam import LinearGAM, f, l, s, te
+from origam._design import Design
+
+N = 600
+
+
+@pytest.fixture
+def data():
+    rng = np.random.default_rng(0)
+    X = np.column_stack([rng.uniform(size=(N, 3)), rng.integers(0, 4, N)])
+    y = np.sin(6 * X[:, 0]) + X[:, 1] ** 2 - 0.3 * X[:, 3] + rng.normal(size=N) / 5
+    return X, y
+
+
+def model():
+    terms = s(0, n_splines=8) + s(1, n_splines=8) + l(2) + f(3)
+    return LinearGAM(terms + te(0, 1, n_splines=4))
+
+
+def assert_fresh(gam, X):
+    """predict agrees with the model matrix, which is always built anew."""
+    np.testing.assert_allclose(gam.predict(X), gam.lpmatrix(X) @ gam.coef_, rtol=1e-9)
+
+
+def test_predictions_build_the_design_once(data, monkeypatch):
+    X, y = data
+    gam = model().fit(X, y)
+    built = []
+    init = Design.__init__
+
+    def counted(self, *args, **kwargs):
+        built.append(self)
+        init(self, *args, **kwargs)
+
+    monkeypatch.setattr(Design, "__init__", counted)
+    for i in range(5):
+        gam.predict(X[i : i + 1])
+        gam.confidence_intervals(X[i : i + 3])
+    assert len(built) == 1
+    gam.partial_dependence(1, X[:3])
+    gam.partial_dependence(1, X[:5])
+    assert len(built) == 2
+
+
+def test_rows_are_predicted_alike_alone_and_together(data):
+    X, y = data
+    gam = model().fit(X, y)
+    alone = np.concatenate([gam.predict(X[i : i + 1]) for i in range(50)])
+    np.testing.assert_array_equal(alone, gam.predict(X)[:50])
+
+
+def test_a_new_fit_replaces_the_design(data):
+    X, y = data
+    gam = LinearGAM(s(0, n_splines=8) + s(1, n_splines=8)).fit(X[:200], y[:200])
+    for refit in (
+        lambda: gam.fit(3 * X, y),
+        lambda: gam.gridsearch(X, y, lam=[0.1, 10], progress=False),
+        lambda: gam.set_params(n_splines=12).fit(X, y),
+        lambda: gam.fit_fs(X, y),
+    ):
+        gam.predict(X[:2])
+        gam.partial_dependence(0, X[:2])
+        refit()
+        assert_fresh(gam, X)
+
+
+def test_parameters_set_after_the_fit_wait_for_the_next_one(data):
+    """The new spline order was read with the old coefficients."""
+    X, y = data
+    gam = LinearGAM(s(0) + s(1)).fit(X, y)
+    before = gam.predict(X)
+    gam.set_params(spline_order=2)
+    np.testing.assert_array_equal(gam.predict(X), before)
+
+
+def test_the_design_is_not_pickled(data):
+    X, y = data
+    gam = model().fit(X, y)
+    size = len(pickle.dumps(gam))
+    expected = gam.predict(X)
+    assert len(pickle.dumps(gam)) == size
+    np.testing.assert_array_equal(pickle.loads(pickle.dumps(gam)).predict(X), expected)
+
+
+def test_threads_share_a_fitted_model(data):
+    X, y = data
+    gam = model().fit(X, y)
+    expected = pickle.loads(pickle.dumps(gam)).predict(X)
+    with ThreadPoolExecutor(8) as pool:
+        rows = list(pool.map(lambda i: gam.predict(X[i : i + 1])[0], range(N)))
+    np.testing.assert_array_equal(rows, expected)
````

```bash
uv run --no-sync pytest -q origam/tests/test_online_predict.py
```

Attendu : `2 failed, 4 passed`. Les quatre autres protègent le cache : nouvel ajustement, pickle, threads.

Commit : `test(predict): a prediction builds nothing but the basis values (RED)`

### Code

`/tmp/origam-patches/6-code.patch` (`git hash-object` : `4120017340ec`)

````diff 6-code.patch
diff --git a/origam/_design.py b/origam/_design.py
--- a/origam/_design.py
+++ b/origam/_design.py
@@ -13,4 +13,5 @@ drop-in NumPy version.
 import os
 from concurrent.futures import ThreadPoolExecutor
+from copy import copy

 import numpy as np
@@ -169,4 +170,17 @@ class Design:
     # -- evaluation ---------------------------------------------------------

+    def on(self, X):
+        """The same design for other rows, re-evaluated at every pass.
+
+        Only the basis values depend on X: everything else is shared.
+        """
+        other = copy(self)
+        other.X = X.tocsr() if sp.sparse.issparse(X) else X
+        other.n = X.shape[0]
+        other.shape = (other.n, self.m)
+        other._last = (None, None, None)
+        other._start = other._val = None
+        return other
+
     def _evaluate(self, a, b):
         """Runs of the rows a..b: start (R, b - a), list of (b - a, len) values."""
diff --git a/origam/origam.py b/origam/origam.py
--- a/origam/origam.py
+++ b/origam/origam.py
@@ -921,7 +921,21 @@ class GAM(Core, MetaTermMixin):

     def _term_design(self, X, term=-1):
-        """The design of the model, or of one term, evaluated on the fly."""
-        terms = self.terms if term == -1 else [self.terms[term]]
-        return Design(terms, X, store=False)
+        """The design of the model, or of one term, evaluated on the fly.
+
+        Only the basis values depend on X. The rest costs far more than the
+        values of a few rows: it is kept as long as the coefficients.
+        """
+        if self.__dict__.get("_designs_", (None,))[0] is not self.coef_:
+            self._designs_ = (self.coef_, {})
+        designs = self._designs_[1]
+        if term not in designs:
+            terms = self.terms if term == -1 else [self.terms[term]]
+            # copies: set_params may change a term before the next fit
+            designs[term] = Design(deepcopy(list(terms)), X[:0], store=False)
+        return designs[term].on(X)
+
+    def __getstate__(self):
+        # _designs_ is rebuilt by the first prediction
+        return {k: v for k, v in self.__dict__.items() if k != "_designs_"}

     def _design(self, X, chunk_size=None):
````

Attendu avec la même commande : `6 passed`. Puis :

```bash
bash /tmp/origam-oracle.sh
```

Attendu : `0 failure(s)`.

Mesure le gain sur ta machine :

```bash
cat > /tmp/origam-latency.py <<'PY'
import time

import numpy as np

import origam
from origam import LinearGAM, s

rng = np.random.default_rng(0)
X = rng.uniform(size=(5000, 8))
terms = s(0)
for i in range(1, 8):
    terms = terms + s(i)
gam = LinearGAM(terms).fit(X, np.sin(6 * X).sum(axis=1) + rng.normal(size=5000))
gam.predict(X[:1])
times = []
for i in range(1000):
    start = time.perf_counter()
    gam.predict(X[i : i + 1])
    times.append(time.perf_counter() - start)
print(origam.__file__, f": {np.median(times) * 1e3:.2f} ms par ligne")
PY
export OPENBLAS_NUM_THREADS=1
PYTHONPATH=/tmp/origam-ref uv run --no-sync python /tmp/origam-latency.py
uv run --no-sync python /tmp/origam-latency.py
```

Commit : `perf(predict): keep the design between two predictions`

## PR 7 : des messages d'erreur justes

- `load` sur un fichier absent dit « not a valid pyGAM archive ». Un service croit alors le fichier abîmé. Un fichier vide lève `EOFError`.
- `gridsearch(objective="REML")` répond « objective mut be in », sur un message mal coupé.
- Plusieurs textes parlent encore de pyGAM. Un test existant attendait l'ancien nom.

### Tests

```bash
git switch -c fix/load-errors main
```

`/tmp/origam-patches/7-tests.patch` (`git hash-object` : `bdec31c794c9`)

````diff 7-tests.patch
diff --git a/origam/tests/test_sklearn_compat_edges.py b/origam/tests/test_sklearn_compat_edges.py
--- a/origam/tests/test_sklearn_compat_edges.py
+++ b/origam/tests/test_sklearn_compat_edges.py
@@ -80,5 +80,5 @@ def test_load_malformed_meta_raises_value_error(tmp_path):
     ]:
         path = _save_with_meta(gam, override, tmp_path)
-        with pytest.raises(ValueError, match="not a valid pyGAM archive"):
+        with pytest.raises(ValueError, match="not a valid origam archive"):
             GAM.load(path)

@@ -89,4 +89,25 @@ def test_load_malformed_meta_raises_value_error(tmp_path):


+def test_load_tells_a_missing_file_from_a_damaged_one(tmp_path):
+    """Both came out as "not a valid archive", and an empty file as EOFError."""
+    path = tmp_path / "model.npz"
+    with pytest.raises(FileNotFoundError):
+        LinearGAM.load(path)
+
+    X, y = _data()
+    LinearGAM(s(0)).fit(X, y).save(path)
+    saved = path.read_bytes()
+    for damaged in (b"", b"not an archive", saved[: len(saved) // 2]):
+        path.write_bytes(damaged)
+        with pytest.raises(ValueError, match="not a valid origam archive"):
+            LinearGAM.load(path)
+
+
+def test_unknown_objective_is_named():
+    X, y = _data()
+    with pytest.raises(ValueError, match="objective must be in .* found REML"):
+        LinearGAM(s(0)).gridsearch(X, y, objective="REML", progress=False)
+
+
 def test_set_params_terms_then_clone_no_keyerror():
     """set_params(terms=...) on a plural-constructed model must survive
````

```bash
uv run --no-sync pytest -q origam/tests/test_sklearn_compat_edges.py
```

Attendu : `3 failed, 9 passed`.

Commit : `test(io): load tells a missing file from a damaged one (RED)`

### Code

`/tmp/origam-patches/7-code.patch` (`git hash-object` : `451f4b2db748`)

````diff 7-code.patch
diff --git a/origam/origam.py b/origam/origam.py
--- a/origam/origam.py
+++ b/origam/origam.py
@@ -1,3 +1,3 @@
-"""pyGAM Model Clases"""
+"""origam model classes"""

 import html
@@ -412,5 +412,5 @@ class GAM(Core, MetaTermMixin):

     verbose : bool, optional
-        whether to show pyGAM warnings.
+        whether to show origam warnings.

     Attributes
@@ -3520,7 +3520,6 @@ class GAM(Core, MetaTermMixin):
         if objective not in ["auto", "GCV", "UBRE", "AIC", "AICc"]:
             raise ValueError(
-                "objective mut be in "
-                f"['auto', 'GCV', 'UBRE', 'AIC', 'AICc'], '\
-                             'but found objective = {objective}"
+                "objective must be in ['auto', 'GCV', 'UBRE', 'AIC', 'AICc'], "
+                f"but found {objective}"
             )

@@ -3528,5 +3527,5 @@ class GAM(Core, MetaTermMixin):
         if self.distribution._known_scale:
             if objective == "GCV":
-                raise ValueError("GCV should be used for models withunknown scale")
+                raise ValueError("GCV should be used for models with unknown scale")
             if objective == "auto":
                 objective = "UBRE"
@@ -4161,21 +4160,31 @@ class GAM(Core, MetaTermMixin):
         ------
         ValueError
-            if the file is not a pyGAM archive, or was saved from a
+            if the file is not an origam archive, or was saved from a
             different model class than the one load was called on
+        OSError
+            if the file cannot be read, e.g. FileNotFoundError
         """
-        try:
-            with np.load(path, allow_pickle=False) as data:
-                meta = json.loads(str(data["meta"]))
-                coef_ = data["coef_"]
-                stats_arrays = {
-                    "edof_per_coef": data["stat__edof_per_coef"],
-                    "cov": data["stat__cov"],
-                    "se": data["stat__se"],
-                }
-        except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile) as error:
-            raise ValueError(f"{path} is not a valid pyGAM archive") from error
+        with open(path, "rb") as fh:  # a missing file raises FileNotFoundError
+            try:
+                with np.load(fh, allow_pickle=False) as data:
+                    meta = json.loads(str(data["meta"]))
+                    coef_ = data["coef_"]
+                    stats_arrays = {
+                        "edof_per_coef": data["stat__edof_per_coef"],
+                        "cov": data["stat__cov"],
+                        "se": data["stat__se"],
+                    }
+            except (
+                OSError,
+                EOFError,
+                ValueError,
+                KeyError,
+                TypeError,
+                zipfile.BadZipFile,
+            ) as error:
+                raise ValueError(f"{path} is not a valid origam archive") from error

         if not isinstance(meta, dict):
-            raise ValueError(f"{path} is not a valid pyGAM archive")
+            raise ValueError(f"{path} is not a valid origam archive")
         try:
             class_name = meta["class"]
@@ -4187,7 +4196,7 @@ class GAM(Core, MetaTermMixin):
             params = meta["params"]
         except (KeyError, TypeError) as error:
-            raise ValueError(f"{path} is not a valid pyGAM archive") from error
+            raise ValueError(f"{path} is not a valid origam archive") from error
         if not isinstance(class_name, str) or not isinstance(statistics_meta, dict):
-            raise ValueError(f"{path} is not a valid pyGAM archive")
+            raise ValueError(f"{path} is not a valid origam archive")

         if cls is not GAM:
@@ -4231,5 +4240,5 @@ class GAM(Core, MetaTermMixin):
             gam._validate_params()
         except (KeyError, TypeError, ValueError, RecursionError) as error:
-            raise ValueError(f"{path} is not a valid pyGAM archive") from error
+            raise ValueError(f"{path} is not a valid origam archive") from error

         if coef_.ndim != 1 or len(coef_) != gam.terms.n_coefs:
@@ -4443,5 +4452,5 @@ class LinearGAM(GAM):

     verbose : bool, optional
-        whether to show pyGAM warnings.
+        whether to show origam warnings.

     Attributes
@@ -4877,5 +4886,5 @@ class LogisticGAM(GAM):

     verbose : bool, optional
-        whether to show pyGAM warnings.
+        whether to show origam warnings.

     Attributes
@@ -5136,5 +5145,5 @@ class PoissonGAM(GAM):

     verbose : bool, optional
-        whether to show pyGAM warnings.
+        whether to show origam warnings.

     Attributes
@@ -5880,5 +5889,5 @@ class GammaGAM(GAM):

     verbose : bool, optional
-        whether to show pyGAM warnings.
+        whether to show origam warnings.

     Attributes
@@ -5999,5 +6008,5 @@ class InvGaussGAM(GAM):

     verbose : bool, optional
-        whether to show pyGAM warnings.
+        whether to show origam warnings.

     Attributes
@@ -6128,5 +6137,5 @@ class ExpectileGAM(GAM):

     verbose : bool, optional
-        whether to show pyGAM warnings.
+        whether to show origam warnings.

     Attributes
diff --git a/origam/utils.py b/origam/utils.py
--- a/origam/utils.py
+++ b/origam/utils.py
@@ -1,3 +1,3 @@
-"""pyGAM Utilities"""
+"""origam utilities"""

 import numbers
````

Attendu avec la même commande : `12 passed`.

Commit : `fix(io): name what load and gridsearch refuse`

## PR 8 : la doc dit ce que fait le code

Pars de `main` une fois les PR 1 à 7 fusionnées : les tableaux de `docs/examples.md` et le changelog en dépendent.

- **Page API** : les méthodes de `GAM` n'y figuraient pas, à cause de `members: false`. Il y en a maintenant 21, et la page passe de 2,4 à 0,6 Mo.
- **Phrases fausses** : les intervalles sont fréquentistes, `gridsearch` refuse REML, `fit()` garde `lam`, l'intercept n'est pas pénalisé.
- **Mise en garde ajoutée** : la pénalité de `l()` dépend de l'unité de la variable. Elle écrase la pente d'une variable entre 0 et 0,01.
- **Linux seulement** : README, doc et classifieurs PyPI.
- **Construction stricte** : les 147 avertissements tolérés par `docs.yml` venaient de pandoc, qui prend les `:::` de `api.md` pour des blocs mal fermés, et non du notebook. Ils disparaissent, et la CI échoue maintenant au premier avertissement ou à la première ancre cassée. Il y avait deux ancres cassées.

```bash
git switch -c docs/linux-and-claims main
```

`/tmp/origam-patches/8-code.patch` (`git hash-object` : `9fafb63c9c6a`)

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
@@ -10,4 +10,24 @@ fixtures.
 ### Fixed

+- **Linear terms on large features** (bytes, revenue, timestamps, dates
+  written as integers) keep their slope and the intercept. The solver
+  zeroes the directions it takes for singular, and judged them on the raw
+  columns: one large feature was enough to lose the intercept, or its own
+  slope, without a warning.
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
@@ -22,6 +42,7 @@ fixtures.
   candidates without a warning, and a refit after
   `set_params(constraints=...)` no longer raises `ValueError`.
-- The minimum versions are now **SciPy 1.15** and NumPy 1.23.5. SciPy 1.11
+- The minimum versions are now **SciPy 1.15** and **NumPy 1.24**. SciPy 1.11
   was accepted but could not fit any model, and 1.12 to 1.14 failed on some.
+  NumPy 1.23.5 multiplies matrices wrongly on recent Xeons.
 - **Standard errors** are now `0.0` instead of `NaN` when an exactly
   confounded coefficient's variance rounds to a negative value (about one
@@ -39,7 +60,8 @@ fixtures.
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
@@ -53,11 +75,9 @@ fixtures.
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
+the slope, hence in the unit of the feature: with a few thousand rows and
+values between 0 and 0.01, it flattens the slope. Rescale such a feature or
+pass `l(i, lam=0)`.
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
@@ -1058,19 +1058,19 @@ class GAM(Core, MetaTermMixin):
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
@@ -3381,8 +3381,8 @@ class GAM(Core, MetaTermMixin):
         ----------
         X : array-like
-          input data of shape (n_samples, m_features)
+            input data of shape (n_samples, m_features)

         y : array-like
-          label data of shape (n_samples, )
+            label data of shape (n_samples, )

         weights : array-like shape (n_samples, ), optional
@@ -3437,5 +3437,5 @@ class GAM(Core, MetaTermMixin):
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

## PR 9, facultative : des tableaux en médianes

Le README affiche les ratios de la dernière fusion. Pour un même code, `fit` à 100 000 lignes va de 35 à 48 fois plus vite que pyGAM, selon le processeur tiré par GitHub (médiane : 37). Le patch affiche la médiane des 10 dernières fusions, avec deux chiffres. Ne touche pas aux tableaux : le bot les refera à la fusion suivante.

### Tests

```bash
git switch -c bench/medians main
```

`/tmp/origam-patches/9-tests.patch` (`git hash-object` : `9f7d16f3b4fd`)

````diff 9-tests.patch
diff --git a/origam/tests/test_benchmarks.py b/origam/tests/test_benchmarks.py
--- a/origam/tests/test_benchmarks.py
+++ b/origam/tests/test_benchmarks.py
@@ -345,4 +345,25 @@ def test_benchmark_table(tmp_path):


+def test_benchmark_table_is_the_median_of_the_last_merges(tmp_path):
+    """The runner's CPU changes from one merge to the next: the same code went
+    from 35x to 48x. A row without a NumPy time (the first merges) is left out."""
+    from compare_pygam import MERGES, append_csv, benchmarks_table, write_csv
+
+    def side(time_s):
+        return {"linear_8x20_n1e4": {"fit": {"time_s": time_s, "peak_mem_mb": 10.0}}}
+
+    out = tmp_path / "benchmarks.csv"
+    write_csv(out, "2026-12-01", "too_old", side(9000.0), side(1.0), side(1.0))
+    speedups = [35.0, 36.0, 37.0, 48.0, 90.0]
+    for i in range(MERGES):
+        ratio = speedups[i % len(speedups)]
+        append_csv(out, "2026-12-28", f"{i:07d}", side(ratio), side(2.0), side(1.0))
+    with open(out, "a") as fh:
+        fh.write("2026-12-29,partial,linear_8x20_n1e4,fit,500.0,,1.0,500,,10.0,,10.0\n")
+
+    table = benchmarks_table(out, operation="fit")
+    assert "| Linear | 10k | 18\u00d7 | 37\u00d7 | 1\u00d7 | 1\u00d7 |" in table
+
+
 def test_benchmarks_table_filters_operation(tmp_path):
     """operation='fit' renders the fit rows only, without the Operation
````

```bash
uv run --no-sync pytest -q origam/tests/test_benchmarks.py
```

Attendu : `1 failed, 19 passed`.

Commit : `test(bench): the table is the median of the last merges (RED)`

### Code

`/tmp/origam-patches/9-code.patch` (`git hash-object` : `3d90bb0f6609`)

````diff 9-code.patch
diff --git a/benchmarks/compare_pygam.py b/benchmarks/compare_pygam.py
--- a/benchmarks/compare_pygam.py
+++ b/benchmarks/compare_pygam.py
@@ -6,8 +6,7 @@ on the NumPy twins (ORIGAM_DISABLE_NATIVE=1, run in a fresh interpreter
 because the kernels are chosen at import time) and origam on the C
 kernels - and the delimited block in docs/benchmarks.md renders the
-last merge as a ratio table: origam-NumPy and origam-C speed-ups and
-memory savings against pyGAM (the history lives in the CSV). The ratios
-measured on the ubuntu runners compare merges with each other, not with
-absolute numbers on other hardware.
+last merges as a table of median ratios: origam-NumPy and origam-C
+speed-ups and memory savings against pyGAM (the history lives in the
+CSV). One merge alone follows the CPU of the runner that it was given.
 """

@@ -18,4 +17,5 @@ import json
 import os
 import shutil
+import statistics
 import subprocess
 import sys
@@ -68,4 +68,5 @@ V1_COLUMNS = (
 )
 OPS = ("fit", "gridsearch", "predict", "confidence_intervals")
+MERGES = 10  # merges behind each median of the tables


@@ -196,7 +197,7 @@ def append_csv(path, date, commit, pygam, numpy_k, origam):
 def readme_block(merge_label, pygam_version, table):
     """The delimited benchmarks block in docs/benchmarks.md, owned and
-    regenerated by the bot: the caveat line plus the last merge's ratio
-    table (origam-NumPy and origam-C speed-ups and memory savings against
-    pyGAM). The pyGAM version comes from the imported package, so the
+    regenerated by the bot: the caveat line plus the ratio table of the
+    last merges (origam-NumPy and origam-C speed-ups and memory savings
+    against pyGAM). The pyGAM version comes from the imported package, so the
     report cannot drift from the benchmark environment.
     """
@@ -204,5 +205,6 @@ def readme_block(merge_label, pygam_version, table):
         "<!-- benchmarks:start -->",
         "origam-C and origam-NumPy measured against pyGAM",
-        f"{pygam_version}, baseline 1.0, at merge {merge_label}, on the",
+        f"{pygam_version}, baseline 1.0, medians of the last {MERGES} code",
+        f"merges up to {merge_label}, on the",
         "ubuntu runners (best of 3, `OPENBLAS_NUM_THREADS=1`): every cell",
         "is pyGAM divided by origam - a speed-up above 1\u00d7 means origam is",
@@ -231,7 +233,8 @@ def _grouped_rows(path):


-def _mean(values):
-    values = list(values)
-    return sum(values) / len(values)
+def _recent_rows(path):
+    """The complete rows of the last merges."""
+    rows = [row for _, group in _grouped_rows(path)[-MERGES:] for row in group]
+    return [row for row in rows if all(row[column] for column in COLUMNS)]


@@ -245,18 +248,17 @@ def _scenario_meta(scenario):


-def _speedup(numerator, denominator):
-    """A pyGAM-over-origam ratio formatted for the table: at most three
-    decimal places, trailing zeros trimmed. Above 1× origam is faster
-    (time) or leaner (memory).
+def _speedup(ratios):
+    """The median pyGAM-over-origam ratio, with two significant digits: the
+    runners do not support a third. Above 1× origam is faster (time) or
+    leaner (memory).
     """
-    value = f"{numerator / denominator:.3f}".rstrip("0").rstrip(".")
-    return f"{value}\u00d7"
+    return f"{float(f'{statistics.median(ratios):.2g}'):g}\u00d7"


 def benchmarks_table(path, operation=None):
-    """The last merge's rows as a markdown ratio table: per operation, the
+    """The last merges as a markdown ratio table: per operation, the
     origam-NumPy and origam-C speed-ups (pyGAM time over origam time) and
-    memory savings (pyGAM peak memory over origam peak memory) - means
-    over the group's rows, the model and sample count parsed from the
+    memory savings (pyGAM peak memory over origam peak memory) - medians
+    over the merges, the model and sample count parsed from the
     scenario name. Every cell is pyGAM divided by origam, so above 1\u00d7
     origam is the faster (resp. leaner) side. operation='fit' renders
@@ -264,7 +266,6 @@ def benchmarks_table(path, operation=None):
     table's shape.
     """
-    _, rows = _grouped_rows(path)[-1]
     per_op = {}
-    for row in rows:
+    for row in _recent_rows(path):
         per_op.setdefault((row["scenario"], row["op"]), []).append(row)
     if operation is not None:
@@ -286,6 +287,7 @@ def benchmarks_table(path, operation=None):
         model, samples = _scenario_meta(scenario)

-        def mean(column, _rows=op_rows):
-            return _mean(float(r[column]) for r in _rows)
+        def cell(side, unit, _rows=op_rows):
+            pairs = [(r[f"pygam_{unit}"], r[f"{side}_{unit}"]) for r in _rows]
+            return _speedup(float(a) / float(b) for a, b in pairs)

         prefix = (
@@ -295,8 +297,6 @@ def benchmarks_table(path, operation=None):
         )
         lines.append(
-            prefix + f" {_speedup(mean('pygam_time_s'), mean('numpy_time_s'))} |"
-            f" {_speedup(mean('pygam_time_s'), mean('c_time_s'))} |"
-            f" {_speedup(mean('pygam_mem_mb'), mean('numpy_mem_mb'))} |"
-            f" {_speedup(mean('pygam_mem_mb'), mean('c_mem_mb'))} |"
+            prefix + f" {cell('numpy', 'time_s')} | {cell('c', 'time_s')} |"
+            f" {cell('numpy', 'mem_mb')} | {cell('c', 'mem_mb')} |"
         )
     return "\n".join(lines)
@@ -315,5 +315,6 @@ def homepage_block(merge_label, pygam_version, table):
         "Python/NumPy tracked peak allocated memory (`tracemalloc`, not",
         "total process RSS). `OPENBLAS_NUM_THREADS=1`,",
-        f"pyGAM {pygam_version}, at merge {merge_label}. Full history:",
+        f"pyGAM {pygam_version}, medians of the last {MERGES} code merges up to",
+        f"{merge_label}. Full history:",
         "`docs/benchmarks.csv`; the per-operation detail lives in",
         "[docs/benchmarks.md](docs/benchmarks.md).",
````

Attendu avec la même commande : `20 passed`.

Commit : `feat(bench): tables of medians, with two digits`

## Pour finir

```bash
git worktree remove --force /tmp/origam-ref
```

Une fois toutes les PR fusionnées, la suite complète doit donner 697 tests réussis (696 sans la PR 9) et 1 ignoré, avec et sans le C (`ORIGAM_DISABLE_NATIVE=1`). Hors Linux, où le C n'est pas compilé, ce sera 679 (678 sans la PR 9) et 2 ignorés.

Rends un rapport avec, pour chaque PR : la sortie rouge, la sortie verte, le total de la suite complète, le résultat de la comparaison (PR 1, 2 et 6) et tout écart avec ce qui est annoncé ici.

## À la main, par le mainteneur

L'agent ne fait rien de cette partie.

1. **Publication.** Le workflow « Publish to PyPI » n'a jamais tourné. Une fois `main` à jour, lance `gh workflow run pypi.yml` : hors d'une release, il construit et teste tout sans rien publier.
2. **PR déjà ouvertes.** La 29 (exemples scikit-learn) se fusionne sans conflit et ses deux scripts tournent. La 56 (mesures du bot) aussi.
3. **Deux décisions.**
   - *Intervalles de confiance.* À 95 %, ils couvrent 93,0 % sur un sinus et 88,7 % sur une bosse étroite. La covariance bayésienne, celle de mgcv, donnerait 95,8 % et 91,4 %. Le changement déplace toutes les bornes, donc mieux vaut le décider avant la 1.0.0.
   - *Wheel sans C.* `pypi.yml` publie aussi un wheel `py3-none-any`. Sur une plateforme non prévue, pip l'installerait en silence, et les calculs seraient 1,5 à 4 fois plus lents. Linux seul étant pris en charge, tu peux le retirer.
