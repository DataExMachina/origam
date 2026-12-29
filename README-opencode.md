# origam : corriger cinq défauts, puis ajouter l'ADR-011

Tu travailles à la racine du dépôt `origam`. Fais les 7 PR ci-dessous dans l'ordre. Les règles d'`AGENTS.md` s'appliquent.

Point de départ : `main` = `4f29cc2` (PR 23 fusionnée). Mets d'abord ton `main` local à jour avec `git switch main && git pull --ff-only`. S'il est plus récent, lis les nouveaux commits avant de commencer.

| PR | Branche | But |
|---|---|---|
| 1 | `fix/ti-basis` | garder une seule base par terme `ti()` et retirer les tolérances élargies par la PR 23 |
| 2 | `fix/scipy-floor` | refuser les SciPy avec lesquels origam plante |
| 3 | `fix/gridsearch-constraints` | garder les candidats contraints |
| 4 | `fix/strict-oracle` | faire échouer `differential.py` quand une valeur devient finie |
| 5 | `ci/platforms-and-wheels` | tester macOS, Windows et les wheels pour de vrai |
| 6 | `perf/shared-refits` | ADR-011 : `fit_fs`, `TGAM`, ZIP et `fit_quantile` ne calculent la base qu'une fois |
| 7 | `docs/changelog-readme` | mettre à jour le changelog et le README du projet |

## Règles

1. **Applique les patchs tels quels.** Ils ont été testés dans cet ordre sous Linux (Python 3.13, NumPy 2.5, SciPy 1.16), avec et sans le C.
2. **Rouge, puis vert.** Applique le patch des tests, constate l'échec annoncé et commite. Applique ensuite le patch du code, constate le succès et commite.
3. **Une PR à la fois.** À la fin de chaque PR, lance la suite complète et arrête-toi pour la relecture. Ne pousse rien et ne fusionne rien sans l'accord du mainteneur. La PR suivante part de `main` une fois la précédente fusionnée. Si le mainteneur t'a dit d'enchaîner sans attendre, pars de la branche précédente au lieu de `main` et signale-le.
4. **N'élargis aucune tolérance et ne saute aucun test.** Si un résultat diffère de celui annoncé, arrête-toi et montre la sortie.
5. **N'écris dans un commit ou une doc que des chiffres mesurés dans ta session.** Ceux de ce fichier viennent d'une autre machine.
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

## Préparer les patchs

Si ce fichier est sur le disque, extrais les 11 patchs avec ce script (adapte le chemin) :

```bash
uv run --no-sync python - README-opencode.md <<'PY'
import pathlib, re, sys

text = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8")
out = pathlib.Path("/tmp/origam-patches")
out.mkdir(exist_ok=True)
for name, body in re.findall(r"^```diff (\S+)\n(.*?)^```$", text, flags=re.S | re.M):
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

Prépare aussi le script de comparaison, utilisé dans les PR 1 et 6 :

```bash
cat > /tmp/origam-oracle.sh <<'SH'
# compare le code courant à la référence rangée dans /tmp/origam-ref
export OPENBLAS_NUM_THREADS=1
set -e
run() { uv run --no-sync python benchmarks/differential.py "$@"; }
run run /tmp/ref.npz --path /tmp/origam-ref
run run /tmp/noise.npz --path /tmp/origam-ref --shuffle
run run /tmp/new.npz
run compare /tmp/ref.npz /tmp/new.npz /tmp/noise.npz
SH
```

## PR 1 : une seule base par terme `ti()`

### Ce qui se passe

La PR 23 a élargi les tolérances `search:*` à 2e-3, à cause d'un écart de 4e-4 sur le scénario 96. Cet écart vient de la référence, pas de l'ADR-010. Avant la PR 23, `gridsearch` se trompait avec les termes `ti()` :

- `TiTerm._compute_range_q` calcule les vecteurs propres de `lam * S`. Un vecteur propre est défini au signe près, et Accelerate change parfois de signe d'un `lam` à l'autre : `test_range_q_does_not_depend_on_which_lambda_ran_first` le montre.
- Chaque candidat ajustait ses coefficients sur la matrice d'un modèle témoin, compilé avec un autre `lam`. Il prédisait ensuite avec sa propre base. Si un signe différait, la prédiction était fausse.

En simulant ces signes sous Linux, le code d'avant (`7b3198f`) rend de mauvaises prédictions sur 21 des 300 modèles aléatoires, avec jusqu'à 110 % d'écart. Le scénario 96 y retrouve l'écart de 4e-4 vu sur le Mac. Le `main` actuel ne se trompe sur aucun. Les tolérances élargies n'ont donc pas de raison d'être, et elles cacheraient une vraie erreur.

Il reste deux trous, que la normalisation de `S` ne ferme pas :

- `lam * S / max(lam * S)` bouge encore d'un arrondi. `sample()` peut alors lire un réajustement avec une autre base.
- L'archive de `save()` ne contient pas la base. Un modèle rechargé sur une autre machine peut donc se tromper.

Le correctif sort `lam` de la matrice et range la base dans l'archive.

### Tests

```bash
git switch -c fix/ti-basis main
```

`/tmp/origam-patches/1-tests.patch` (`git hash-object` : `b5bbadb59062`)

```diff 1-tests.patch
diff --git a/origam/tests/test_ti.py b/origam/tests/test_ti.py
--- a/origam/tests/test_ti.py
+++ b/origam/tests/test_ti.py
@@ -11,4 +11,6 @@ under its own registry name.
 """

+import zlib
+
 import numpy as np
 import pytest
@@ -122,7 +124,7 @@ def test_range_q_does_not_depend_on_which_lambda_ran_first():
     arbitrary, and LAPACK returns a different one for lam*S than for S -
     on this penalty, lam 3.6838600274321243 vs 1000 flipped the basis by
-    1.37 (the scenario-96 default of the differential oracle). The
-    matrix is therefore normalized before eigh, and the cached Q must
-    be identical across lam."""
+    1.37 (the scenario-96 default of the differential oracle). lam is
+    therefore left out of the matrix given to eigh, and the cached Q
+    must be identical across lam."""
     X, _, _, _, _ = _fixture(400)
     t = ti(0, 1, n_splines=[5, 8])
@@ -142,2 +144,62 @@ def test_range_q_does_not_depend_on_which_lambda_ran_first():
             assert Q_first.shape == Q_ref.shape
             assert np.abs(Q_first - Q_ref).max() < 1e-10, lam
+
+
+@pytest.fixture
+def lapack(monkeypatch):
+    """A LAPACK that uses the freedom it has.
+
+    An eigenvector is defined up to its sign. macOS Accelerate changes signs
+    when the matrix changes by one rounding (lam * S for another lam), and
+    another library makes other choices: that is `lapack["host"]`. The same
+    matrix on the same host always gives the same signs.
+    """
+    eigh, state = np.linalg.eigh, {"host": 0}
+
+    def signed(a, *args, **kwargs):
+        w, V = eigh(a, *args, **kwargs)
+        rng = np.random.default_rng(
+            [zlib.crc32(np.asarray(a).tobytes()), state["host"]]
+        )
+        return w, V * rng.choice([-1.0, 1.0], size=V.shape[1])
+
+    monkeypatch.setattr(np.linalg, "eigh", signed)
+    return state
+
+
+def _searched():
+    X, y, *_ = _fixture(400)
+    gam = LinearGAM(s(0) + s(1) + ti(0, 1))
+    return gam.gridsearch(X, y, lam=[0.01, 1.0, 100.0], progress=False), X, y
+
+
+def test_gridsearch_predicts_with_the_basis_it_fitted(lapack):
+    """Every candidate was fitted on the design of a probe, compiled at another
+    lam, then predicted with its own basis: as soon as the signs differed, the
+    predictions had nothing to do with the fit."""
+    gam, X, y = _searched()
+    fitted = gam.statistics_["loglikelihood"]
+    assert gam.loglikelihood(X, y) == pytest.approx(fitted, rel=1e-6)
+
+
+def test_the_basis_is_the_same_for_every_lam(lapack):
+    """Bit for bit: scaling lam away is not enough, lam * S / max(lam * S)
+    still moves by one rounding. sample() reads refits that chose another lam
+    through the basis of the original model."""
+    X, *_ = _fixture(200)
+    bases = []
+    for lam in np.geomspace(0.01, 1000.0, 20):
+        t = ti(0, 1, lam=lam)
+        t.compile(X)
+        bases.append(np.stack([Q.toarray() for Q in t._range_Q_]))
+    assert all(np.array_equal(Q, bases[0]) for Q in bases)
+
+
+def test_a_saved_model_predicts_the_same_on_another_host(lapack, tmp_path):
+    gam, X, y = _searched()
+    path = tmp_path / "model.gam"
+    gam.save(path)
+    expected = gam.predict(X)
+    assert np.array_equal(LinearGAM.load(path).predict(X), expected)
+    lapack["host"] = 1
+    assert np.array_equal(LinearGAM.load(path).predict(X), expected)
```

```bash
uv run --no-sync pytest -q origam/tests/test_ti.py
```

Attendu : `2 failed, 6 passed`. Les deux échecs sont `test_the_basis_is_the_same_for_every_lam` et `test_a_saved_model_predicts_the_same_on_another_host`. Le troisième test ajouté, `test_gridsearch_predicts_with_the_basis_it_fitted`, passe déjà : il échoue sur `7b3198f`, et c'est l'ADR-010 qui l'a corrigé.

Commit : `test(ti): pin one basis for every lam and every host (RED)`

### Code

`/tmp/origam-patches/1-code.patch` (`git hash-object` : `da898ad0d413`)

```diff 1-code.patch
diff --git a/benchmarks/differential.py b/benchmarks/differential.py
--- a/benchmarks/differential.py
+++ b/benchmarks/differential.py
@@ -23,17 +23,7 @@ import numpy as np

 # largest relative difference allowed per output (max abs diff / max abs ref)
-# keys with the fit/search prefix ("search:predict_out") are matched exactly;
-# the rest fall back to the bare-suffix entry
 TOLERANCES = {
     "predict": 1e-7,
     "predict_out": 1e-7,
-    "search:predict": 2e-3,
-    "search:predict_out": 2e-3,
-    "search:ci": 2e-3,  # ADR-010: the shared-start gridsearch settles the
-    # sign of near-null coefficients from the first candidate (the plan
-    # documents the class); the clamped/extrapolated basis amplifies the
-    # sign flips to ~4-5e-4 relative, in range and out. Winner, score,
-    # coefficients' magnitudes, and in-sample fit unaffected (coefs agree
-    # to 6e-11 in magnitude, score to 2.5e-14).
     "edof_per_coef": 1e-7,
     "se": 1e-5,
@@ -212,5 +202,5 @@ def compare(ref, new, noise=None):
             continue
         judged += 1
-        allowed = TOLERANCES.get(key) or TOLERANCES.get(key.split(":")[-1])
+        allowed = TOLERANCES.get(key.split(":")[-1])
         if allowed is None:
             failures.append(f"{name}: no tolerance entry")
diff --git a/origam/origam.py b/origam/origam.py
--- a/origam/origam.py
+++ b/origam/origam.py
@@ -194,4 +194,28 @@ def _collect_sum_to_zero(terms):


+def _collect_range_q(terms):
+    """Collect the range bases of the ti terms (None for the other terms).
+
+    They are eigenvectors: another LAPACK may give them other signs, and the
+    saved coefficients would then be read with the wrong basis.
+    """
+    state = []
+    for term in terms:
+        bases = getattr(term, "_range_Q_", None)
+        state.append(None if bases is None else [Q.toarray().tolist() for Q in bases])
+    return state
+
+
+def _restore_range_q(terms, state):
+    """Assign saved range bases back onto (reconstructed) ti terms."""
+    for term, bases in zip(terms, state, strict=True):
+        if bases is None:
+            continue
+        bases = [sp.sparse.csc_array(np.asarray(Q, dtype=float)) for Q in bases]
+        if [Q.shape[0] for Q in bases] != [t.n_coefs for t in term._terms]:
+            raise ValueError("archive is inconsistent: range bases of a ti term")
+        term._range_Q_ = bases
+
+
 def _restore_sum_to_zero(terms, state):
     """Assign saved sum-to-zero transforms back onto (reconstructed)
@@ -4044,4 +4068,5 @@ class GAM(Core, MetaTermMixin):
             "term_knots": _jsonable(_collect_knots(self.terms)),
             "term_sum_to_zero": _jsonable(_collect_sum_to_zero(self.terms)),
+            "term_range_q": _collect_range_q(self.terms),
             "statistics": statistics,
         }
@@ -4096,4 +4121,5 @@ class GAM(Core, MetaTermMixin):
             term_knots = meta["term_knots"]
             term_stz = meta.get("term_sum_to_zero")
+            term_range_q = meta.get("term_range_q")
             statistics_meta = meta["statistics"]
             params = meta["params"]
@@ -4137,4 +4163,6 @@ class GAM(Core, MetaTermMixin):
             if term_stz is not None:
                 _restore_sum_to_zero(gam.terms, term_stz)
+            if term_range_q is not None:
+                _restore_range_q(gam.terms, term_range_q)
             gam.distribution = distribution
             gam.link = link
diff --git a/origam/terms.py b/origam/terms.py
--- a/origam/terms.py
+++ b/origam/terms.py
@@ -2648,24 +2648,17 @@ class TiTerm(TensorTerm):
         """Per-marginal orthonormal range bases from the penalties.

-        Scale-invariant: the null space of (lam + floor) * S is the
-        null space of S, so lam and lam_bounds on the marginals do not
-        change the projection. The matrix is normalized before the
-        eigendecomposition because the claim is only mathematical:
-        within a degenerate eigenvalue cluster the eigenvector basis is
-        arbitrary, and LAPACK returns a different one for lam*S than
-        for S - the cached Q must not depend on which lambda ran first
-        (the shared-gridsearch grid, ADR-010). The invariance is exact
-        only while the penalty stays proportional to one fixed matrix:
-        lam and the bounds floor scale the same base matrices, while a
-        marginal mixing several of them under independently searched lam
-        ratios re-introduces grid dependence.
+        The null space of (lam + floor) * S is the null space of S, so lam is
+        left out of the matrix instead of being scaled away: eigenvectors are
+        defined up to their sign, and LAPACK may change signs when a matrix
+        moves by one rounding. gridsearch, sample and load read coefficients
+        fitted with one lam through a basis computed with another: it has to
+        be the same basis, bit for bit.
         """
         self._range_Q_ = []
         for t in self._terms:
+            t = deepcopy(t)
+            t.lam = [1.0] * len(t.penalties)
             S = np.asarray(t.build_penalties().todense())
             S = (S + S.T) / 2.0
-            scale = np.abs(S).max()
-            if scale > 0:
-                S = S / scale
             evals, evecs = np.linalg.eigh(S)
             if evals.max() <= 0:
```

Attendu avec la même commande : `8 passed`.

### Comparaison

La référence est le code d'avant l'ADR-010, avec le nouveau `terms.py` pour que sa base soit stable elle aussi.

```bash
git worktree add --detach /tmp/origam-ref 7b3198f
cp origam/terms.py /tmp/origam-ref/origam/terms.py
cp origam/_kernels.abi3.so /tmp/origam-ref/origam/
bash /tmp/origam-oracle.sh
```

Attendu : `0 failure(s)`, sans aucune tolérance élargie.

Commit :

```text
fix(ti): leave lam out of the range basis and store it in archives

The 96/search rows that widened the search:* tolerances were an error of the
reference, not of ADR-010. Before #23, gridsearch fitted on the basis of a
probe and predicted with the basis of the candidate, and the two differ when
LAPACK flips the sign of an eigenvector. The tolerances are strict again.
```

## PR 2 : refuser les SciPy trop anciens

`pyproject.toml` accepte SciPy 1.11.1. Avec SciPy 1.11, aucun `fit` ne marche, car `scipy.sparse.eye_array` n'existe pas encore. De 1.12 à 1.14, certains modèles mal conditionnés plantent, car `scipy.linalg.lapack.dtrcon` n'existe pas encore. La CI n'installe que des versions récentes, donc elle ne voit rien.

### Constat avant

```bash
git switch -c fix/scipy-floor main
cat > /tmp/origam-floor.py <<'PY'
import numpy as np
from origam import LinearGAM, s

x = np.random.default_rng(0).uniform(size=(200, 1))
print("ok", LinearGAM(s(0)).fit(x, np.sin(6 * x[:, 0])).statistics_["edof"])
PY
uv run --isolated --no-project --python 3.12 --with . --with "scipy==1.11.4" --with "numpy<2.2" \
    python /tmp/origam-floor.py
```

Attendu : `AttributeError: module 'scipy.sparse' has no attribute 'eye_array'`.

### Correctif

`/tmp/origam-patches/2-code.patch` (`git hash-object` : `af3e577b3933`)

```diff 2-code.patch
diff --git a/.github/workflows/ci.yml b/.github/workflows/ci.yml
--- a/.github/workflows/ci.yml
+++ b/.github/workflows/ci.yml
@@ -144,4 +144,23 @@ jobs:
     - run: pytest origam/tests -q --ignore=origam/tests/test_benchmarks.py

+  oldest-dependencies:
+    name: oldest NumPy and SciPy
+    runs-on: ubuntu-latest
+    steps:
+    - uses: actions/checkout@d23441a48e516b6c34aea4fa41551a30e30af803 # v6
+    - uses: astral-sh/setup-uv@37802adc94f370d6bfd71619e3f0bf239e1f3b78 # v7.6.0
+    - uses: actions/setup-python@ece7cb06caefa5fff74198d8649806c4678c61a1 # v6
+      with:
+        python-version: "3.11"
+    # the floors of pyproject.toml: every other job installs the newest
+    # releases and would not notice a function that the oldest ones lack
+    - run: uv pip install --system -e ".[dev]" "numpy==1.23.5" "scipy==1.15.0"
+    # the golden references come from a recent NumPy: with 1.23.5 the AIC of
+    # the weighted case differs by 4e-9, above their tolerance of 1e-9
+    - run: >-
+        pytest origam/tests -q
+        --ignore=origam/tests/test_benchmarks.py
+        --ignore=origam/tests/test_golden_outputs.py
+
   sanitizers:
     name: kernels under ASan and UBSan
diff --git a/pyproject.toml b/pyproject.toml
--- a/pyproject.toml
+++ b/pyproject.toml
@@ -30,7 +30,7 @@ classifiers = [

 dependencies = [
-    "numpy>=1.5.0",
+    "numpy>=1.23.5",
     "progressbar2>=4.2.0,<5",
-    "scipy>=1.11.1,<1.17; python_version < '3.15'",
+    "scipy>=1.15,<1.17; python_version < '3.15'",
     "scipy>=1.17,<1.19; python_version >= '3.15'",
 ]
```

```bash
uv lock
git diff uv.lock | grep '^[-+]version' || echo "aucune version ne change"
```

Attendu : `aucune version ne change`. Relance ensuite la commande `uv run --isolated` du constat : uv doit refuser l'installation (`your requirements are unsatisfiable`).

Rejoue le nouveau job de CI en local :

```bash
uv venv --python 3.11 /tmp/origam-oldest
VIRTUAL_ENV=/tmp/origam-oldest uv pip install -e ".[dev]" "numpy==1.23.5" "scipy==1.15.0"
/tmp/origam-oldest/bin/python -m pytest origam/tests -q \
    --ignore=origam/tests/test_benchmarks.py --ignore=origam/tests/test_golden_outputs.py
```

Attendu : aucun échec.

Commit : `fix(deps): require SciPy 1.15 and NumPy 1.23.5, test the oldest versions`

## PR 3 : garder les candidats contraints

`gridsearch(constraints=[None, "monotonic_inc"], lam=[…])` perd tous les candidats contraints sans avertir, et peut donc retenir le mauvais modèle. Une contrainte change les colonnes d'une spline, mais `gridsearch` partage quand même la même matrice entre tous les candidats. De plus, la réduction à somme nulle du premier `fit` survit dans le suivant.

### Tests

```bash
git switch -c fix/gridsearch-constraints main
```

`/tmp/origam-patches/3-tests.patch` (`git hash-object` : `8e5aa64bdda8`)

```diff 3-tests.patch
diff --git a/origam/tests/test_gridsearch.py b/origam/tests/test_gridsearch.py
--- a/origam/tests/test_gridsearch.py
+++ b/origam/tests/test_gridsearch.py
@@ -267,2 +267,31 @@ def test_gridsearch_works_on_Series_REGRESSION():
     gam = LinearGAM().gridsearch(X[0], y)
     assert gam._is_fitted
+
+
+def test_gridsearch_keeps_the_constrained_candidates(mcycle_X_y):
+    """
+    a constraint changes the columns of a spline (no sum-to-zero reduction), so
+    the candidates cannot share one design: every constrained one was lost,
+    without a warning
+    """
+    X, y = mcycle_X_y
+    scores = LinearGAM().gridsearch(
+        X,
+        y,
+        lam=[0.1, 10.0],
+        constraints=[None, "monotonic_inc"],
+        return_scores=True,
+        progress=False,
+    )
+    assert len(scores) == 4
+
+
+def test_refit_with_a_new_constraint(mcycle_X_y):
+    """
+    the sum-to-zero reduction of the first fit must not survive in the second
+    """
+    X, y = mcycle_X_y
+    gam = LinearGAM().fit(X, y)
+    gam.set_params(constraints="monotonic_inc", force=True).fit(X, y)
+    fresh = LinearGAM(constraints="monotonic_inc").fit(X, y)
+    assert np.array_equal(gam.predict(X), fresh.predict(X))
```

```bash
uv run --no-sync pytest -q origam/tests/test_gridsearch.py
```

Attendu : `2 failed, 13 passed`.

Commit : `test(gridsearch): constrained candidates must be kept (RED)`

### Code

`/tmp/origam-patches/3-code.patch` (`git hash-object` : `1aac5333fb32`)

```diff 3-code.patch
diff --git a/origam/origam.py b/origam/origam.py
--- a/origam/origam.py
+++ b/origam/origam.py
@@ -330,4 +330,5 @@ _MODEL_MAT_PARAMS = frozenset(
         "basis",
         "edge_knots_",
+        "constraints",
     }
 )
diff --git a/origam/terms.py b/origam/terms.py
--- a/origam/terms.py
+++ b/origam/terms.py
@@ -1203,4 +1203,6 @@ class SplineTerm(Term):
         if self._sum_to_zero_eligible():
             self._sum_to_zero_Z_ = self._build_sum_to_zero_Z(X, verbose)
+        elif getattr(self, "_sum_to_zero_Z_", None) is not None:
+            del self._sum_to_zero_Z_  # left by an earlier, eligible compile
         return self

```

Attendu avec la même commande : `15 passed`.

Commit : `fix(gridsearch): constraints change the model matrix`

## PR 4 : un script de comparaison strict

`differential.py` range un passage de `inf` à une valeur finie dans « fixed » et sort avec le code 0. Un bug du REML peut donc passer inaperçu. La référence étant refaite à chaque étape, plus aucun changement de ce type n'est attendu : il devient un échec. Trois tests existants attendaient l'ancien comportement. Ils sont durcis, pas affaiblis.

### Tests

```bash
git switch -c fix/strict-oracle main
```

`/tmp/origam-patches/4-tests.patch` (`git hash-object` : `5afd8a24063c`)

```diff 4-tests.patch
diff --git a/origam/tests/test_benchmarks.py b/origam/tests/test_benchmarks.py
--- a/origam/tests/test_benchmarks.py
+++ b/origam/tests/test_benchmarks.py
@@ -50,24 +50,31 @@ def test_compare_does_not_bless_outputs_because_the_reference_has_nans(tmp_path)


-def test_compare_counts_nan_fills_without_failing_a_matching_output(tmp_path):
-    """NaN -> finite alone is an improvement candidate: counted for
-    arbitration, never a failure."""
+def test_compare_fails_when_the_new_code_fills_a_nan(tmp_path, capsys):
+    """NaN -> finite is a change like another: a wanted one goes with a new
+    reference, an unwanted one must not end in exit code 0."""
     ref, new = tmp_path / "ref.npz", tmp_path / "new.npz"
     _npz(ref, [np.nan, 1.0])
     _npz(new, [5.0, 1.0])
-    assert differential.compare(str(ref), str(new)) is False
+    assert differential.compare(str(ref), str(new)) is True
+    assert "1 NaN->finite" in capsys.readouterr().out


-def test_compare_counts_cleared_infinities_for_arbitration(tmp_path, capsys):
-    """inf -> finite in the new code is also a change (slogdet overflow makes
-    reference infs common): counted for arbitration, never silent, never a
-    failure by itself."""
+def test_compare_fails_when_an_infinity_is_cleared(tmp_path, capsys):
+    """inf -> finite is what a REML without its singularity check looks like:
+    it was listed as fixed, with exit code 0."""
     ref, new = tmp_path / "ref.npz", tmp_path / "new.npz"
     _npz(ref, [np.inf, 1.0])
     _npz(new, [5.0, 1.0])
-    assert differential.compare(str(ref), str(new)) is False
+    assert differential.compare(str(ref), str(new)) is True
     assert "1 inf->finite" in capsys.readouterr().out


+def test_compare_accepts_the_same_non_finite_values(tmp_path):
+    ref, new = tmp_path / "ref.npz", tmp_path / "new.npz"
+    _npz(ref, [np.nan, np.inf, 1.0])
+    _npz(new, [np.nan, np.inf, 1.0])
+    assert differential.compare(str(ref), str(new)) is False
+
+
 def test_compare_reports_an_unknown_output_without_raising(tmp_path, capsys):
     """An output with no tolerance entry is reported as a failure with
@@ -81,11 +88,11 @@ def test_compare_reports_an_unknown_output_without_raising(tmp_path, capsys):


-def test_compare_counts_inf_to_nan_and_sign_flips(tmp_path, capsys):
+def test_compare_fails_on_inf_to_nan_and_sign_flips(tmp_path, capsys):
     """The remaining non-finite state changes: inf -> NaN and an inf sign
-    flip are detectable changes, counted for arbitration."""
+    flip."""
     ref, new = tmp_path / "ref.npz", tmp_path / "new.npz"
     _npz(ref, [np.inf, -np.inf])
     _npz(new, [np.nan, np.inf])
-    assert differential.compare(str(ref), str(new)) is False
+    assert differential.compare(str(ref), str(new)) is True
     out = capsys.readouterr().out
     assert "1 inf->NaN" in out
```

```bash
uv run --no-sync pytest -q origam/tests/test_benchmarks.py -k compare
```

Attendu : `3 failed, 3 passed, 1 deselected`.

Commit : `test(oracle): a change of finiteness is a failure (RED)`

### Code

`/tmp/origam-patches/4-code.patch` (`git hash-object` : `3deb04900e43`)

```diff 4-code.patch
diff --git a/benchmarks/differential.py b/benchmarks/differential.py
--- a/benchmarks/differential.py
+++ b/benchmarks/differential.py
@@ -38,9 +38,4 @@ TOLERANCES = {
 }

-# outputs where the reference commit is wrong, with the arbitration that says so
-KNOWN_REFERENCE_ERRORS = {
-    "113/p_values": "pinv(N_rr) tilts the confound subspace by 2e-3 (ADR-004)",
-}
-

 def random_term(rng, og):
@@ -189,5 +184,5 @@ def compare(ref, new, noise=None):
     a, b = np.load(ref), np.load(new)
     c = np.load(noise) if noise else {}
-    failures, fixed, worst, unstable, judged = [], [], {}, {}, 0
+    failures, worst, unstable, judged = [], {}, {}, 0
     agreed = 0
     for name in a.files:
@@ -209,17 +204,10 @@ def compare(ref, new, noise=None):
             unstable.setdefault(key, []).append(seed)
             continue
-        if name in KNOWN_REFERENCE_ERRORS:
-            fixed.append(name)
-            continue
         if x.shape != y.shape:
             failures.append(f"{name}: shape {x.shape} != {y.shape}")
             continue
-        # a NaN in the reference fixes that position only, and only when the
-        # new code is finite there; the jointly finite entries are still
-        # judged - the REML None sentinel makes reference NaNs common, and a
-        # regression hiding behind one would otherwise pass (review round 1)
-        # every position where the reference is non-finite lands in exactly
-        # one bucket: a detectable change (counted per kind, arbitrated) or
-        # agreement on a non-finite value (aggregated once in the summary)
+        # which entries are finite is part of the result: a change is a failure,
+        # and the finite entries are judged all the same. A change that is
+        # wanted goes with a new reference
         changed = {
             "NaN->finite": int((np.isnan(x) & np.isfinite(y)).sum()),
@@ -234,8 +222,6 @@ def compare(ref, new, noise=None):
         moved = {k: v for k, v in changed.items() if v}
         if moved:
-            fixed.append(
-                f"{name}: "
-                + ", ".join(f"{v} {k}" for k, v in moved.items())
-                + " (arbitrate)"
+            failures.append(
+                f"{name}: " + ", ".join(f"{v} {k}" for k, v in moved.items())
             )
         regressed = int((np.isfinite(x) & ~np.isfinite(y)).sum())
@@ -259,8 +245,5 @@ def compare(ref, new, noise=None):
         print(f"{key:26s} {len(seeds)} case(s) skipped: unstable in the reference")
     skipped = sum(len(seeds) for seeds in unstable.values())
-    print(
-        f"{judged} outputs, {skipped} skipped, {agreed} non-finite in both, "
-        f"{len(fixed)} fixed: {fixed}"
-    )
+    print(f"{judged} outputs, {skipped} skipped, {agreed} non-finite in both")
     print(f"{len(failures)} failure(s)")
     print("\n".join(failures[:40]))
```

Attendu avec la même commande : `6 passed, 1 deselected`.

Commit : `fix(oracle): fail when a value becomes finite or stops being finite`

### Preuve par un bug planté

Une fois le commit fait, retire un instant le contrôle de singularité du REML :

```bash
export OPENBLAS_NUM_THREADS=1
uv run --no-sync python benchmarks/differential.py run /tmp/ok.npz --cases 100
uv run --no-sync python - <<'PY'
import pathlib

p = pathlib.Path("origam/origam.py")
t = p.read_text(encoding="utf-8")
check = "if spectrum[0] <= 1e-13 * spectrum[-1]:"
assert t.count(check) == 1
p.write_text(t.replace(check, "if False:"), encoding="utf-8")
PY
uv run --no-sync python benchmarks/differential.py run /tmp/bug.npz --cases 100
git checkout -- origam/origam.py
uv run --no-sync python benchmarks/differential.py compare /tmp/ok.npz /tmp/bug.npz
echo "code de sortie : $?"
git status --short
```

Attendu : plusieurs lignes `REML: 1 inf->finite`, le code de sortie 1, et aucune modification dans `git status` à part ce fichier.

## PR 5 : tester macOS, Windows et les wheels

- `platform-tests.yml` ne se déclenche que sur `uv.lock` et `pyproject.toml`. Les PR qui changent les calculs n'ont donc lancé aucun test sous macOS ni Windows. De plus, une compilation ratée y passe inaperçue, faute d'`ORIGAM_REQUIRE_NATIVE`.
- `pypi.yml` échouera au test des wheels : `--only-binary` attend une valeur, et `--no-index` empêche de trouver NumPy.

```bash
git switch -c ci/platforms-and-wheels main
```

`/tmp/origam-patches/5-code.patch` (`git hash-object` : `be966e06b47c`)

```diff 5-code.patch
diff --git a/.github/workflows/platform-tests.yml b/.github/workflows/platform-tests.yml
--- a/.github/workflows/platform-tests.yml
+++ b/.github/workflows/platform-tests.yml
@@ -1,7 +1,8 @@
 # Platform tests: macOS and Windows on the supported edge versions
 # (3.11 and 3.15, the two sides of the scipy marker split). Runs on
-# demand, when the dependency surface changes, and weekly; the per-push
-# gate in ci.yml covers ubuntu on all supported versions, and release
-# wheels are tested on every platform in pypi.yml.
+# demand, when the library or its dependencies change, and weekly: other
+# compilers and another LAPACK (Accelerate) give other answers. The
+# per-push gate in ci.yml covers ubuntu on all supported versions, and
+# release wheels are tested on every platform in pypi.yml.

 name: Platform tests
@@ -15,4 +16,7 @@ on:
       - "uv.lock"
       - "pyproject.toml"
+      - "setup.py"
+      - "origam/*.py"
+      - "origam/_kernels.c"

   push:
@@ -21,4 +25,7 @@ on:
       - "uv.lock"
       - "pyproject.toml"
+      - "setup.py"
+      - "origam/*.py"
+      - "origam/_kernels.c"

   schedule:
@@ -65,2 +72,4 @@ jobs:
       run: |
         pytest --cov=origam
+      env:
+        ORIGAM_REQUIRE_NATIVE: "1"  # a failed build of the kernels is an error
diff --git a/.github/workflows/pypi.yml b/.github/workflows/pypi.yml
--- a/.github/workflows/pypi.yml
+++ b/.github/workflows/pypi.yml
@@ -75,5 +75,6 @@ jobs:
           # --no-index: the wheel must come from wheelhouse, never from PyPI
           # (a same-version wheel already published would silently win)
-          uv pip install --system --only-binary --no-index --find-links wheelhouse origam
+          # --no-deps: NumPy and SciPy are not in wheelhouse
+          uv pip install --system --only-binary origam --no-deps --no-index --find-links wheelhouse origam
           # the dev extras come from PyPI; the installed wheel stays (uv does
           # not upgrade a satisfied requirement), and the assert is the belt
```

Rejoue l'installation du wheel en local :

```bash
uv build --wheel --out-dir /tmp/origam-wheels
ORIGAM_PURE_PYTHON=1 uv build --wheel --out-dir /tmp/origam-wheels
uv venv --python 3.13 /tmp/origam-wheel-venv
export VIRTUAL_ENV=/tmp/origam-wheel-venv
uv pip install --only-binary origam --no-deps --no-index --find-links /tmp/origam-wheels origam
uv pip install "origam[dev]"
cd /tmp && /tmp/origam-wheel-venv/bin/python -c "from origam import _design as d; print('C :', d._kernels is not None)"
```

Attendu : `C : True`.

Commit : `ci: test macOS, Windows and the wheels for real`

Après le push, le mainteneur peut lancer les deux workflows à la main. Le second ne publie rien hors d'une release :

```bash
gh workflow run platform-tests.yml
gh workflow run pypi.yml
```

## PR 6 : ADR-011, un seul calcul de la base pour les réajustements

`fit_fs`, `TGAM`, `ZeroInflatedPoissonGAM` et `fit_quantile` appellent `fit` en boucle sur les mêmes `X`. Aujourd'hui, chaque appel recalcule la base et toutes les statistiques. Le gestionnaire `_refits` calcule la base une fois, et les statistiques complètes à la fin seulement.

### Tests

Garde le point de départ comme référence :

```bash
git switch -c perf/shared-refits main
git worktree remove --force /tmp/origam-ref
git worktree add --detach /tmp/origam-ref HEAD
cp origam/_kernels.abi3.so /tmp/origam-ref/origam/
```

`/tmp/origam-patches/6-tests.patch` (`git hash-object` : `1973c3b4d149`)

```diff 6-tests.patch
diff --git a/origam/tests/test_shared_design.py b/origam/tests/test_shared_design.py
--- a/origam/tests/test_shared_design.py
+++ b/origam/tests/test_shared_design.py
@@ -6,5 +6,13 @@ import numpy as np
 import pytest

-from origam import LinearGAM, LogisticGAM, PoissonGAM, s
+from origam import (
+    TGAM,
+    ExpectileGAM,
+    LinearGAM,
+    LogisticGAM,
+    PoissonGAM,
+    ZeroInflatedPoissonGAM,
+    s,
+)
 from origam._design import Design
 from origam.origam import GAM, _fit_gridsearch_candidate
@@ -104,2 +112,49 @@ def test_workers_do_not_send_the_design_back():
     )
     assert len(pickle.dumps(result)) < 0.5 * len(pickle.dumps(design))
+
+
+def outer_loops():
+    rng, X, eta = data()
+    n = len(eta)
+    normal, expectile = LinearGAM(s(0) + s(1)), ExpectileGAM(s(0) + s(1))
+    y = eta + rng.normal(0, 0.1, n)
+    counts = rng.poisson(np.exp(eta)) * (rng.uniform(size=n) > 0.3)
+    return {
+        "fit_fs": lambda: normal.fit_fs(X, y),
+        "TGAM": lambda: TGAM(s(0) + s(1)).fit(X, eta + rng.standard_t(4, n)),
+        "ZIP": lambda: ZeroInflatedPoissonGAM(s(0) + s(1)).fit(X, counts),
+        "quantile": lambda: expectile.fit(X, y).fit_quantile(X, y, 0.9, tol=0.004),
+    }
+
+
+@pytest.mark.parametrize("name", ["fit_fs", "TGAM", "ZIP", "quantile"])
+def test_outer_loops_build_one_design_and_one_set_of_statistics(name, count):
+    gam = outer_loops()[name]()
+    first_fit = name == "quantile"  # an ordinary fit comes before the search
+    assert count["_design"] == 1 + first_fit
+    assert count["_estimate_p_values"] == 1 + first_fit
+    assert len(gam.statistics_) == 17
+    assert gam._score_only is None
+
+
+def test_a_failing_refit_leaves_a_normal_model(monkeypatch):
+    """An error inside the loop must not leave the score-only mode on."""
+    rng, X, y = data()
+    gam = LinearGAM(s(0) + s(1))
+    monkeypatch.setattr(
+        GAM, "_P", lambda self: (_ for _ in ()).throw(RuntimeError("boom"))
+    )
+    with pytest.raises(RuntimeError, match="boom"):
+        gam.fit_fs(X, y)
+    monkeypatch.undo()
+    assert "p_values" in gam.fit(X, y).statistics_
+
+
+def test_robust_scale_is_estimated_once_per_pass():
+    """The scale of TGAM is one step of an iteration: estimating it twice on
+    the last pass moved it by 4e-5."""
+    rng, X, eta = data()
+    y = eta + 0.1 * np.random.default_rng(1).standard_t(4, len(eta))
+    gam = TGAM(s(0) + s(1)).fit(X, y)
+    # value of baf65a4, before the statistics were postponed to the last pass
+    assert gam.distribution.scale == pytest.approx(0.096757251135325, rel=1e-9)
```

```bash
uv run --no-sync pytest -q origam/tests/test_shared_design.py
```

Attendu : `4 failed, 11 passed`.

Commit : `test(refits): the outer loops build one design (M9/ADR-011, RED)`

### Code

`/tmp/origam-patches/6-code.patch` (`git hash-object` : `78b977db6864`)

```diff 6-code.patch
diff --git a/origam/origam.py b/origam/origam.py
--- a/origam/origam.py
+++ b/origam/origam.py
@@ -8,4 +8,5 @@ import warnings
 import zipfile
 from collections import OrderedDict, defaultdict
+from contextlib import contextmanager
 from copy import deepcopy

@@ -1084,18 +1085,23 @@ class GAM(Core, MetaTermMixin):
                 )

-        self.fit(X, y, weights=weights)
+        with self._refits(X) as design:
+            self._fellner_schall(
+                X, y, weights, design, max_iter, rtol, max_lam, min_lam
+            )
+        return self
+
+    def _fellner_schall(self, X, y, weights, design, max_iter, rtol, max_lam, min_lam):
+        """The outer loop of fit_fs(); the design is shared by every refit."""
+        self.fit(X, y, weights=weights, _modelmat=design)
+        # the information X'WX does not depend on lambda: form it once
+        if weights is None:
+            w = np.ones(design.n)
+        else:
+            w = np.asarray(weights, dtype=float).ravel()
+        N = design.gram(w)[0]
         self.fs_n_iter_ = 0
         for _ in range(max_iter):
             self.fs_n_iter_ += 1
-            modelmat = self._modelmat(X)
-            n = modelmat.shape[0]
-            if weights is None:
-                w = np.ones(n)
-            else:
-                w = np.asarray(weights, dtype=float).ravel()
-            W = sp.sparse.diags(w)
-            N = sp.sparse.csc_array(modelmat.T @ (W @ modelmat))
-            P = sp.sparse.csc_array(self._P())
-            A = np.asarray((N + P).todense())
+            A = N + self._P().toarray()
             phi = self.statistics_["scale"] ** 2
             if not np.isfinite(phi) or phi <= 0:
@@ -1153,14 +1159,13 @@ class GAM(Core, MetaTermMixin):
                 self.terms[j].lam = new
             try:
-                self.fit(X, y, weights=weights)
+                self.fit(X, y, weights=weights, _modelmat=design)
             except (np.linalg.LinAlgError, NotPositiveDefiniteError):
                 for j, old in old_lams:
                     self.terms[j].lam = old
-                self.fit(X, y, weights=weights)
+                self.fit(X, y, weights=weights, _modelmat=design)
                 warnings.warn("fit_fs: refit failed; restored previous lambdas")
                 break
         else:
             warnings.warn("fit_fs did not converge in max_iter iterations")
-        return self

     def _C(self):
@@ -1657,4 +1662,23 @@ class GAM(Core, MetaTermMixin):
     _score_only_supported = True

+    @contextmanager
+    def _refits(self, X, design=None):
+        """Several fits on one X: compile and evaluate the basis once.
+
+        Pass the yielded design to fit(). Only the last fit pays for the full
+        statistics; the others stop at edof, scale and GCV/UBRE.
+        """
+        if design is None:
+            self._validate_params()
+            X = check_X(X, verbose=self.verbose)
+            self._validate_data_dep_params(X)
+            design = self._design(X)
+        self._score_only = "GCV"
+        try:
+            yield design
+        finally:
+            del self._score_only
+        self._estimate_statistics()
+
     def _final_r(self):
         """R with R'R = X'W^2X at the last iteration, as accurate as a QR.
@@ -1720,4 +1744,5 @@ class GAM(Core, MetaTermMixin):
             offset=st["offset"],
             gram=st["gram"] if same else None,
+            estimate_scale="scale" not in self.statistics_,
         )
         del self._final_state
@@ -2091,4 +2116,5 @@ class GAM(Core, MetaTermMixin):
         offset=None,
         gram=None,
+        estimate_scale=True,
     ):
         """
@@ -2132,4 +2158,7 @@ class GAM(Core, MetaTermMixin):
         gram : array of shape (m, m) or None, default None
             X' diag(weights) X when the caller already has it (REML)
+        estimate_scale : bool, default True
+            False when _estimate_score() already did: the robust scale of
+            TGAM is one step of an iteration, a second call would move it

         Returns
@@ -2141,5 +2170,5 @@ class GAM(Core, MetaTermMixin):
         self.statistics_["edof_per_coef"] = edof_per_coef
         self.statistics_["edof"] = self.statistics_["edof_per_coef"].sum()
-        if not self.distribution._known_scale:
+        if estimate_scale and not self.distribution._known_scale:
             self.distribution.scale = (
                 self.distribution.phi(
@@ -4651,14 +4680,13 @@ class TGAM(DistributionParamMixin, GAM):
         """
         prev = None
-        converged = False
-        for _ in range(10):
-            super(TGAM, self).fit(X, y, weights=weights, _modelmat=_modelmat)
-            sigma = self.distribution.scale
-            if prev is not None and abs(sigma - prev) <= 1e-6 * max(1.0, sigma):
-                converged = True
-                break
-            prev = sigma
-        if not converged:
-            warnings.warn("TGAM scale alternation did not converge")
+        with self._refits(X, _modelmat) as design:
+            for _ in range(10):
+                super(TGAM, self).fit(X, y, weights=weights, _modelmat=design)
+                sigma = self.distribution.scale
+                if prev is not None and abs(sigma - prev) <= 1e-6 * max(1.0, sigma):
+                    break
+                prev = sigma
+            else:
+                warnings.warn("TGAM scale alternation did not converge")
         return self

@@ -5510,34 +5538,33 @@ class ZeroInflatedPoissonGAM(PoissonGAM):
         if weights is None:
             weights = np.ones(len(y))
-        # the initial latent fit: a plain (weighted) Poisson GAM
-        super(ZeroInflatedPoissonGAM, self).fit(
-            X, y, weights=weights, _modelmat=_modelmat
-        )
-        if not fixed:
-            # initialize pi from the excess zeros (Lambert 1992):
-            # observed zeros minus the Poisson-expected zeros
-            pi_init = (
-                float(np.sum(np.asarray(y) == 0))
-                - float(np.sum(np.exp(-self.predict_mu(X))))
-            ) / len(y)
-            self.pi = max(0.0, pi_init)
-        prev_ll = None
-        converged = False
-        for _ in range(50):
-            r = self._structural_responsibility(X, y)
+        with self._refits(X, _modelmat) as design:
+            # the initial latent fit: a plain (weighted) Poisson GAM
             super(ZeroInflatedPoissonGAM, self).fit(
-                X, y, weights=weights * (1.0 - r), _modelmat=_modelmat
+                X, y, weights=weights, _modelmat=design
             )
-            self.pi = self.pi if fixed else float(np.mean(r))
-            # stop on the objective: the EM monotonically improves the
-            # ZIP log-likelihood of the data, and the parameter drift
-            # can be slow even when the likelihood has settled
-            ll = self._loglikelihood(y, self.predict_mu(X), weights=None)
-            if prev_ll is not None and (ll - prev_ll) <= 1e-6 * max(1.0, abs(ll)):
-                converged = True
-                break
-            prev_ll = ll
-        if not converged:
-            warnings.warn("ZeroInflatedPoissonGAM EM did not converge")
+            if not fixed:
+                # initialize pi from the excess zeros (Lambert 1992):
+                # observed zeros minus the Poisson-expected zeros
+                pi_init = (
+                    float(np.sum(np.asarray(y) == 0))
+                    - float(np.sum(np.exp(-self.predict_mu(X))))
+                ) / len(y)
+                self.pi = max(0.0, pi_init)
+            prev_ll = None
+            for _ in range(50):
+                r = self._structural_responsibility(X, y)
+                super(ZeroInflatedPoissonGAM, self).fit(
+                    X, y, weights=weights * (1.0 - r), _modelmat=design
+                )
+                self.pi = self.pi if fixed else float(np.mean(r))
+                # stop on the objective: the EM monotonically improves the
+                # ZIP log-likelihood of the data, and the parameter drift
+                # can be slow even when the likelihood has settled
+                ll = self._loglikelihood(y, self.predict_mu(X), weights=None)
+                if prev_ll is not None and (ll - prev_ll) <= 1e-6 * max(1.0, abs(ll)):
+                    break
+                prev_ll = ll
+            else:
+                warnings.warn("ZeroInflatedPoissonGAM EM did not converge")
         # the EM's (1 - r) weights are fitting machinery, not the
         # likelihood of the data: recompute the likelihood-derived
@@ -6255,21 +6282,18 @@ class ExpectileGAM(GAM):
         max_ = 1.0
         min_ = 0.0
-        n_iter = 0
-        while n_iter < max_iter:
-            ratio = self._get_quantile_ratio(X, y)
-
-            if _within_tol(ratio, quantile, tol):
-                break
-
-            if ratio < quantile:
-                min_ = self.expectile
-            else:
-                max_ = self.expectile
-
-            expectile = (max_ + min_) / 2.0
-            self.set_params(expectile=expectile)
-            self.fit(X, y, weights=weights)
-
-            n_iter += 1
+        ratio = self._get_quantile_ratio(X, y)
+        if _within_tol(ratio, quantile, tol):
+            return self
+        with self._refits(X) as design:
+            for _ in range(max_iter):
+                if ratio < quantile:
+                    min_ = self.expectile
+                else:
+                    max_ = self.expectile
+                self.set_params(expectile=(max_ + min_) / 2.0)
+                self.fit(X, y, weights=weights, _modelmat=design)
+                ratio = self._get_quantile_ratio(X, y)
+                if _within_tol(ratio, quantile, tol):
+                    break

         # print diagnostics
```

Attendu avec la même commande : `15 passed`. Puis :

```bash
bash /tmp/origam-oracle.sh
```

Attendu : `0 failure(s)`.

Mesure le gain sur ta machine, avant et après :

```bash
cat > /tmp/origam-fs.py <<'PY'
import sys
import time

sys.path.insert(0, "benchmarks")
import bench

X, y = bench.make_data(100_000)
start = time.perf_counter()
bench.make_model().fit_fs(X, y)
print(f"fit_fs : {time.perf_counter() - start:.2f} s")
PY
export OPENBLAS_NUM_THREADS=1
PYTHONPATH=/tmp/origam-ref uv run --no-sync python /tmp/origam-fs.py
uv run --no-sync python /tmp/origam-fs.py
```

Sur ma machine : environ 7 s avant, 0,3 s après.

Commit : `perf(refits): fit_fs, TGAM, ZIP and fit_quantile share one design (M9/ADR-011)`

## PR 7 : changelog et README du projet

Le changelog oublie la correction des p-values (ADR-004), `summary(format=…)` et les PR 1 à 6. Le README présente encore le QR de secours comme le coût restant.

```bash
git switch -c docs/changelog-readme main
```

`/tmp/origam-patches/7-code.patch` (`git hash-object` : `d681d7debda5`)

```diff 7-code.patch
diff --git a/CHANGELOG.md b/CHANGELOG.md
--- a/CHANGELOG.md
+++ b/CHANGELOG.md
@@ -10,4 +10,18 @@ fixtures.
 ### Fixed

+- **p-values** of a term are now right when two other terms are confounded
+  with each other (`s(0) + l(0) + s(1)`): a pseudo-inverse let rounding
+  decide the rank. 6 of 289 random test models were wrong by more than 0.01,
+  the worst with 1e-16 instead of 0.93.
+- **`ti()` terms** keep one basis for a given dataset, whatever `lam` is.
+  `gridsearch` fitted the coefficients on one basis and predicted with
+  another as soon as LAPACK changed the sign of an eigenvector (seen on
+  macOS Accelerate), and `sample` read its bootstrap refits the same way.
+  `save` now stores the basis, so a model loads the same on another machine.
+- **`gridsearch(constraints=[...])`** no longer drops the constrained
+  candidates without a warning, and a refit after
+  `set_params(constraints=...)` no longer raises `ValueError`.
+- The minimum versions are now **SciPy 1.15** and NumPy 1.23.5. SciPy 1.11
+  was accepted but could not fit any model, and 1.12 to 1.14 failed on some.
 - **Standard errors** are now `0.0` instead of `NaN` when an exactly
   confounded coefficient's variance rounds to a negative value (about one
@@ -18,6 +32,15 @@ fixtures.
   depends on the order of the rows.

+### Added
+
+- `summary(format="markdown")` and `summary(format="html")` return the
+  summary as a document; `"text"` stays the default.
+
 ### Changed

+- `gridsearch` computes the full statistics of the winner only, and
+  `fit_fs`, `TGAM`, `ZeroInflatedPoissonGAM` and `fit_quantile` evaluate the
+  basis once for all their refits. With `n_jobs`, every candidate now starts
+  from the coefficients of the first one.
 - **Breaking**: fit-time callbacks no longer receive the dense model
   matrix in `vars()`: the names `mm`, `N_sparse` and `A` are gone from
diff --git a/README.md b/README.md
--- a/README.md
+++ b/README.md
@@ -88,5 +88,5 @@ origam 1.0.0 is a ground-up rework of pyGAM 0.12.0. What the fork changes:
 | | pyGAM 0.12.0 | origam 1.0.0 |
 |---|---|---|
-| Statistics pass (macOS/Accelerate) | blocked-QR accumulation segfaults under repeated fits — the upstream test suite hard-crashed at ~36% | one QR per fit — the crash class removed |
+| Statistics pass (macOS/Accelerate) | blocked-QR accumulation segfaults under repeated fits — the upstream test suite hard-crashed at ~36% | no QR of the full design in an ordinary fit, only as a fallback — the crash class removed |
 | Fit statistics | REML silently wrong outside Gaussian + identity; GCV/UBRE and the pseudo-R² null ignore offsets | REML gated to the valid case; statistics are offset-aware; McFadden is the actual McFadden definition |
 | Tensor interactions | `te()` only | `te()` plus `ti()`, a pure tensor interaction, with by-term rendering and sum-to-zero identifiability |
@@ -98,7 +98,7 @@ origam 1.0.0 is a ground-up rework of pyGAM 0.12.0. What the fork changes:
 the plan's ADR-002..009; macOS, Python 3.13.7, numpy 2.5.5, scipy 1.16.3;
 8 features × 20 splines; best-of-3 wall time, tracemalloc peak; reproduce
-the origam column with `benchmarks/bench.py` (it imports `origam`), and
-the pyGAM column with the same scenarios mirrored onto the `pygam==0.12.0`
-API in a separate venv, `OPENBLAS_NUM_THREADS=1`):
+the origam column with `benchmarks/bench.py`, and the pyGAM column with a
+copy of it that imports from `pygam` instead of `origam`, in a separate
+venv with `pygam==0.12.0`, both with `OPENBLAS_NUM_THREADS=1`):

 | Scenario | pyGAM 0.12.0 | origam 1.0.0 | ratio |
@@ -126,8 +126,8 @@ smaller memory peak; before the series (2026-12-20 measurement) the
 same fork was 2–2.4× slower than pyGAM. Every step is pinned by
 equivalence tests and a differential oracle against the pre-series
-outputs: the fits return the same numbers, only faster. The remaining
-known cost is the statistics pass on the macOS/Accelerate BLAS (the
-one-QR-per-fit fallback rung); the next steps are the external fit
-loops and the gridsearch sharing (ADR-010..012).
+outputs: the predictions are the same, only faster. Some p-values,
+standard errors and REML scores of confounded models did change, because
+they were wrong (see the changelog). No fit of the table reaches the QR
+fallback of the statistics pass.

 **Why the rework was done at all.** Speed was not the original goal:
```

Le README affirme maintenant qu'aucun `fit` du tableau ne passe par le QR de secours. Vérifie-le avant de commiter :

```bash
uv run --no-sync python - <<'PY'
import sys

sys.path.insert(0, "benchmarks")
import bench

from origam import LinearGAM, LogisticGAM, PoissonGAM
from origam._design import Design

r_factor, fallback = Design.r_factor, []


def spy(self, w2, N):
    R = r_factor(self, w2, N)
    fallback.append(R is None)
    return R


Design.r_factor = spy
for model in (LinearGAM, PoissonGAM, LogisticGAM):
    for n in (10_000, 100_000):
        X, y = bench.make_data(n, model=model)
        bench.make_model(model).fit(X, y)
print(len(fallback), "fits,", sum(fallback), "par le QR de secours")
PY
```

Attendu : `6 fits, 0 par le QR de secours`. Sinon, retire cette phrase du README.

Le tableau de performance date d'avant les ADR-010 et 011. Si tu le mets à jour, remesure toutes ses lignes avec `benchmarks/bench.py`.

Commit : `docs: changelog and performance notes after ADR-011`

## Pour finir

```bash
git worktree remove --force /tmp/origam-ref
```

Rends un rapport avec, pour chaque PR : la sortie rouge, la sortie verte, le total de la suite complète, le résultat de la comparaison (PR 1 et 6) et tout écart avec ce qui est annoncé ici.

Ne commence pas les ADR-012 et 014 : elles rapportent moins, et l'ADR-014 demande de refaire les références.
