# origam : plan d'accélération pas à pas, en ADR

Noyau C et variante NumPy, lignes à modifier, lignes à problème, parallélisation, tests et critères de succès.

Référence : `DataExMachina/origam`, commit `baf65a4`. Tous les numéros de ligne renvoient à ce commit.

## En bref

| n = 100 000, 8 variables × 20 splines, 1 thread | `baf65a4` | NumPy seul | avec le noyau C |
|---|---|---|---|
| `fit` LinearGAM | 5,83 s | 0,25 s (× 23) | **0,11 s** (× 55) |
| `fit` PoissonGAM | 14,6 s | 1,18 s (× 12) | **0,34 s** (× 43) |
| `gridsearch` 7 λ, linéaire | 41,7 s | 0,77 s (× 54) | **0,36 s** (× 117) |
| `fit_fs` | 25,1 s | 0,61 s (× 41) | **0,28 s** (× 91) |
| `predict` | 0,79 s | 42 ms (× 19) | **14 ms** (× 55) |
| `confidence_intervals` | 1,28 s | 0,23 s (× 5,6) | **47 ms** (× 27) |
| pic mémoire d'un `fit` linéaire | 598 Mo | 49 Mo | 49 Mo |

1. **L'essentiel du gain ne vient pas du C.** Changer la structure de données (garder les 4 non-nuls par ligne au lieu de les détruire avec la contrainte) supprime 96 % du temps d'un `fit`, en NumPy pur. Le C divise encore le reste par 2,4 à 4,9.
2. **Donc commence par la voie NumPy.** Chaque étape marche sans compilateur. Le noyau C a la même signature : il se branche ou se débranche à tout moment, sans toucher au reste.
3. **14 étapes, dont 13 à faire et 1 à arbitrer** (ADR-014, qui oblige à réenregistrer les références). Quatre peuvent démarrer tout de suite en parallèle.
4. **Quatre défauts statistiques existent déjà dans le code actuel** : p-values fausses sur certains modèles avec termes confondus, `se` à NaN, REML qui dépend de l'ordre des lignes, bases de confusion inclinées. ADR-004 et ADR-005 les corrigent. À fusionner avant l'optimisation, sinon on attribuera ces écarts au nouveau code. Deux autres défauts, sans rapport avec la vitesse, sont décrits avec leur correctif testé dans l'[ADR-015](#adr-015--la-suite--proposé-pas-dans-les-patchs).
5. **Ce document n'est pas une esquisse.** Le code des annexes a été écrit étape par étape, compilé et testé. La section [Ce qui a été vérifié](#ce-qui-a-été-vérifié) dit exactement quoi, et ce qui ne l'a pas été (Windows, macOS, plus de 2 cœurs).

### Décisions qui te reviennent

| Question | Où | Mon avis |
|---|---|---|
| Accepter une extension C optionnelle et des wheels binaires ? | ADR-003, ADR-013 | Oui, mais après la voie NumPy |
| Réenregistrer 12 références sur 17 pour gagner un tiers sur un `fit` Poisson ? | ADR-014 | Plus tard, dans une PR à part |
| Garder `_legacy_stats`, qui n'aura plus d'appelant hors des tests ? | ADR-009 | Oui, tant que `test_sparse_core.py:154` la vise |
| Passer les poids de float32 à float64 (`origam.py:2045`) ? | ADR-015 | Oui, dans une PR à part : les références pondérées bougent de 1e-8 |
| Corriger aussi `gridsearch(constraints=…)` et `fit_fs` sur termes confondus ? | ADR-015 | Oui, deux petites PR, quand tu veux |

## Sommaire

- [Mode d'emploi](#mode-demploi)
- [Avec ou sans C ?](#avec-ou-sans-c-)
- [Carte des étapes](#carte-des-étapes)
- [Paralléliser le travail](#paralléliser-le-travail)
- [Registre des lignes à problème](#registre-des-lignes-à-problème)
- [ADR-000 — Représenter le modèle par des suites de non-nuls](#adr-000--représenter-le-modèle-par-des-suites-de-non-nuls)
- [ADR-001 — Un oracle avant d'optimiser](#adr-001--un-oracle-avant-doptimiser)
- [ADR-002 — Le contrat des noyaux, et leur version NumPy](#adr-002--le-contrat-des-noyaux-et-leur-version-numpy)
- [ADR-003 — Le noyau C](#adr-003--le-noyau-c)
- [ADR-004 — Corriger les bases de confusion et les p-values](#adr-004--corriger-les-bases-de-confusion-et-les-p-values)
- [ADR-005 — Des statistiques calculées une fois, et insensibles à l'arrondi](#adr-005--des-statistiques-calculées-une-fois-et-insensibles-à-larrondi)
- [ADR-006 — La base et la contrainte, en temps linéaire](#adr-006--la-base-et-la-contrainte-en-temps-linéaire)
- [ADR-007 — `Design`, et son premier client : la prédiction](#adr-007--design-et-son-premier-client--la-prédiction)
- [ADR-008 — PIRLS sur `Design`](#adr-008--pirls-sur-design)
- [ADR-009 — Les statistiques sans QR de la matrice complète](#adr-009--les-statistiques-sans-qr-de-la-matrice-complète)
- [ADR-010 — Un gridsearch qui ne refait rien](#adr-010--un-gridsearch-qui-ne-refait-rien)
- [ADR-011 — Les boucles externes partagent leur matrice](#adr-011--les-boucles-externes-partagent-leur-matrice)
- [ADR-012 — Le parallélisme à l'exécution](#adr-012--le-parallélisme-à-lexécution)
- [ADR-013 — Construire, tester et publier les wheels](#adr-013--construire-tester-et-publier-les-wheels)
- [ADR-014 — Démarrer PIRLS depuis les données (à arbitrer)](#adr-014--démarrer-pirls-depuis-les-données-à-arbitrer)
- [ADR-015 — La suite : proposé, pas dans les patchs](#adr-015--la-suite--proposé-pas-dans-les-patchs)
- [ADR-016 — Essayé ou étudié, puis écarté](#adr-016--essayé-ou-étudié-puis-écarté)
- [Ce qui a été vérifié](#ce-qui-a-été-vérifié)
- [Annexe M — Mesures](#annexe-m--mesures)
- [Annexe T — Mutations](#annexe-t--mutations)
- [Annexes P — Les patchs](#annexes-p--les-patchs)
  - [Annexe P-001 — Oracle différentiel](#annexe-p-001--oracle-différentiel)
  - [Annexe P-002 — Noyaux NumPy et contrat](#annexe-p-002--noyaux-numpy-et-contrat)
  - [Annexe P-003 — Noyau C](#annexe-p-003--noyau-c)
  - [Annexe P-004 — Bases de confusion](#annexe-p-004--bases-de-confusion)
  - [Annexe P-005 — Statistiques robustes](#annexe-p-005--statistiques-robustes)
  - [Annexe P-006 — Base et contrainte](#annexe-p-006--base-et-contrainte)
  - [Annexe P-007 — `Design` et prédiction](#annexe-p-007--design-et-prédiction)
  - [Annexe P-008 — PIRLS sur `Design`](#annexe-p-008--pirls-sur-design)
  - [Annexe P-009 — Facteur R sans QR](#annexe-p-009--facteur-r-sans-qr)
  - [Annexe P-010 — Gridsearch partagé](#annexe-p-010--gridsearch-partagé)
  - [Annexe P-011 — Boucles externes](#annexe-p-011--boucles-externes)
  - [Annexe P-012 — Threads](#annexe-p-012--threads)
  - [Annexe P-013 — Wheels et CI](#annexe-p-013--wheels-et-ci)
  - [Annexe P-014 — Départ GLM](#annexe-p-014--départ-glm)

## Mode d'emploi

**Une ADR = une branche = une PR.** Chaque ADR se lit seule. Son annexe `P-0xx` contient le patch complet, tests compris.

Déroulé d'une étape :

1. Partir de la branche indiquée dans « Dépend de ».
2. Appliquer d'abord **les tests seuls**, et constater le rouge annoncé. AGENTS.md l'impose, et c'est la seule preuve que le test sert à quelque chose.
3. Appliquer le code, constater le vert.
4. Passer la porte commune ci-dessous, puis les critères propres à l'étape.

**Porte commune à toutes les étapes** :

```bash
# 1. suite principale, avec le C puis sans
uv run --no-sync pytest origam/tests -q --ignore=origam/tests/test_benchmarks.py
ORIGAM_DISABLE_NATIVE=1 uv run --no-sync pytest origam/tests -q --ignore=origam/tests/test_benchmarks.py

# 2. lint : pas une alerte de plus que baf65a4 (44)
uvx ruff check origam --statistics

# 3. oracle différentiel (ADR-001) : 0 failure
uv run --no-sync python benchmarks/differential.py run new.npz
uv run --no-sync python benchmarks/differential.py compare ref.npz new.npz noise.npz
```

Les fichiers lourds (`test_perf_m3.py`, `test_sparse_core.py`, `test_gridsearch_memory.py`) se lancent un par un si la mémoire est comptée, comme le demande AGENTS.md. Sur ma machine, la suite entière passe d'un bloc.

**Appliquer une annexe** : ce script lit le présent fichier et applique une étape, les tests d'abord. À lancer à la racine du dépôt.

```python file=apply_annex.py
"""python apply_annex.py plan.md 6 Tests    then    python apply_annex.py plan.md 6 Code"""
import pathlib
import re
import subprocess
import sys

plan, number, part = sys.argv[1], int(sys.argv[2]), sys.argv[3]
text = pathlib.Path(plan).read_text(encoding="utf-8")
annex = re.split(rf"^### Annexe P-{number:03d} .*$", text, flags=re.M)[1]
annex = re.split(r"^### Annexe P-", annex, flags=re.M)[0]
sections = re.split(r"^\*\*(Tests|Code|Références)\b.*$", annex, flags=re.M)
body = dict(zip(sections[1::2], sections[2::2]))[part]
for _, info, code in re.findall(r"^(`{3,})([^\n]*)\n(.*?)^\1\s*$", body, re.M | re.S):
    if "file=" in info:
        path = pathlib.Path(info.split("file=")[1])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(code, encoding="utf-8")
    elif info == "diff":
        subprocess.run(["git", "apply", "-"], input=code, text=True, check=True)
    elif info == "bash apply":
        subprocess.run(["bash", "-c", code], check=True)
```

Les annexes s'appliquent dans l'ordre des ADR, ou sur une branche qui contient seulement les dépendances déclarées. Les étapes 001, 003 et 013 n'ont pas de partie `Tests` (le test du noyau C arrive avec l'ADR-002) ; la 014 a une partie `Références`, à part.

**Confier une étape à un agent** : un `git worktree` par agent, et une consigne de ce genre.

```text
Applique l'ADR-006 de plan.md. Pars d'une branche qui contient ses dépendances.
1. python apply_annex.py plan.md 6 Tests ; lance les tests de l'ADR ; vérifie que
   le rouge est celui annoncé. Sinon, arrête-toi et explique.
2. python apply_annex.py plan.md 6 Code ; mêmes tests, tous verts.
3. Passe la porte commune, puis compare chaque ligne de « Critères de succès ».
Interdits : élargir une tolérance, modifier un test pour le faire passer, toucher
un fichier absent de la ligne « Fichiers », pousser.
Rends : la sortie des commandes, et tout écart avec la colonne « Obtenu ».
```

**Piège de manipulation** : `python -c "import origam"` lancé depuis un dossier qui contient `origam/` importe ce dossier, pas le paquet installé. Et l'installation éditable de setuptools va chercher un sous-module manquant dans l'autre copie. Pour comparer deux versions, utiliser `PYTHONPATH=/chemin/vers/la/copie` depuis un dossier neutre.

### Variables d'environnement introduites

| Variable | Effet | Introduite par |
|---|---|---|
| `ORIGAM_DISABLE_NATIVE=1` | force les noyaux NumPy | ADR-006 |
| `ORIGAM_REQUIRE_NATIVE=1` | un test échoue si l'extension C manque (pour la CI) | ADR-002 |
| `ORIGAM_NUM_THREADS=n` | threads des noyaux ; sinon `OMP_NUM_THREADS`, sinon 1 | ADR-012 |
| `ORIGAM_PURE_PYTHON=1` | construit un wheel sans extension | ADR-013 |

## Avec ou sans C ?

Tu demandais un avis sur la voie sans code compilé. Elle est meilleure que je ne l'attendais.

| Usage | NumPy seul | Ce que le C ajoute |
|---|---|---|
| `fit` et `gridsearch` gaussiens | suffisant : 0,25 s pour 1e5 lignes | × 2,4 |
| GLM, EM du Poisson à excès de zéros, quantiles | correct : 1,18 s pour un Poisson | × 3,5 |
| `predict` en lot | suffisant : 42 ms | × 2,9 |
| `confidence_intervals` en lot | correct : 0,23 s | × 4,9 |
| prédire une ligne à la fois | aucune différence utile : le coût est dans SciPy | × 1,5 |

**Pourquoi NumPy s'en sort si bien.** Pour X'WX, la version NumPy remplit des blocs denses de 161 colonnes et laisse BLAS multiplier tout, zéros compris : une vingtaine de fois plus d'opérations que nécessaire. BLAS les exécute si vite qu'il n'est que 5,9 fois plus lent que le C. Là où il n'y a pas de BLAS pour compenser (`matvec`, `quadform`), l'écart monte.

**Ce que coûte le C** : 550 lignes à maintenir, des wheels pour cinq plateformes, deux jobs de CI, et une classe d'erreurs nouvelle (la mémoire) dans un projet qui n'en avait pas.

**Mon avis** : publier d'abord la voie NumPy, ADR-001, 002 et 004 à 011. Ajouter le C ensuite, quand un usage réel le réclame : GLM répétés, intervalles de confiance en service, n au-delà du million. Le contrat de l'ADR-002 garantit que ce choix reste ouvert. Cette voie tient debout seule : la branche de l'ADR-011, qui ne contient ni `setup.py` ni fichier C, passe toute la suite (575 verts).

## Carte des étapes

| ADR | Étape | Dépend de | Gain mesuré à cette étape | Risque |
|---|---|---|---|---|
| [001](#adr-001--un-oracle-avant-doptimiser) | Oracle différentiel | — | aucun : c'est le filet de sécurité | nul |
| [002](#adr-002--le-contrat-des-noyaux-et-leur-version-numpy) | Noyaux NumPy et contrat | — | aucun à elle seule : rend possibles 006 à 012 | nul |
| [003](#adr-003--le-noyau-c) | Noyau C | 002 | × 2,4 à × 4,9 sur la voie NumPy | moyen |
| [004](#adr-004--corriger-les-bases-de-confusion-et-les-p-values) | Bases de confusion | — | correction ; avec 40 termes, 10,9 s → 0,08 s | faible |
| [005](#adr-005--des-statistiques-calculées-une-fois-et-insensibles-à-larrondi) | Statistiques robustes | — | correction | faible |
| [006](#adr-006--la-base-et-la-contrainte-en-temps-linéaire) | Base et contrainte | 002 | `fit` × 1,4, `predict` × 10 | faible |
| [007](#adr-007--design-et-son-premier-client--la-prédiction) | `Design` et prédiction | 006 | `predict` × 6,2, intervalles × 11 | faible |
| [008](#adr-008--pirls-sur-design) | PIRLS sur `Design` | 007 | `fit` linéaire × 4,4, Poisson × 8,6 | **élevé** |
| [009](#adr-009--les-statistiques-sans-qr-de-la-matrice-complète) | Facteur R sans QR | 008, 004 | `fit` linéaire × 10, mémoire 659 → 49 Mo | **élevé** |
| [010](#adr-010--un-gridsearch-qui-ne-refait-rien) | Gridsearch partagé | 009, 005 | `gridsearch` × 2,0 | moyen |
| [011](#adr-011--les-boucles-externes-partagent-leur-matrice) | Boucles externes | 010 | `fit_fs` × 16 | moyen |
| [012](#adr-012--le-parallélisme-à-lexécution) | Threads | 008 | 2 threads : Poisson × 1,3 | faible |
| [013](#adr-013--construire-tester-et-publier-les-wheels) | Wheels et CI | 003 | aucun : rend le C publiable | moyen |
| [014](#adr-014--démarrer-pirls-depuis-les-données-à-arbitrer) | Départ GLM | 008 | `fit` Poisson × 1,5 | à arbitrer |
| [015](#adr-015--la-suite--proposé-pas-dans-les-patchs) | Propositions hors patchs | | grille de λ : 1 000 valeurs en 66 ms | |
| [016](#adr-016--essayé-ou-étudié-puis-écarté) | Pistes écartées | | | |

Lecture de la colonne « Gain » : mesuré sur ma machine à l'étape elle-même, par rapport à l'étape précédente. Les valeurs absolues étape par étape sont en [annexe M](#annexe-m--mesures).

## Paralléliser le travail

Cette section parle du travail de développement. Le parallélisme à l'exécution (threads) est l'objet de l'ADR-012.

```mermaid
graph LR
  A1[ADR-001 oracle] --> A8
  A2[ADR-002 noyaux NumPy] --> A6[ADR-006 base]
  A2 --> A3[ADR-003 noyaux C]
  A3 --> A13[ADR-013 wheels CI]
  A6 --> A7[ADR-007 prédiction]
  A7 --> A8[ADR-008 PIRLS]
  A8 --> A9[ADR-009 facteur R]
  A4[ADR-004 confusions] --> A9
  A5[ADR-005 statistiques] --> A10
  A9 --> A10[ADR-010 gridsearch]
  A10 --> A11[ADR-011 boucles externes]
  A8 --> A12[ADR-012 threads]
  A8 -.-> A14[ADR-014 départ GLM]
```

### Vagues

| Vague | Peut avancer en même temps | Condition pour commencer |
|---|---|---|
| 1 | ADR-001, ADR-002, ADR-004, ADR-005 | rien : quatre branches depuis `main` |
| 2 | ADR-003, ADR-006 | contrat des noyaux figé (ADR-002) |
| 3 | ADR-007, ADR-013 | ADR-006 pour l'une, ADR-003 pour l'autre |
| 4 | ADR-008 seule | ADR-007 |
| 5 | ADR-009, ADR-012, ADR-014 | ADR-008 |
| 6 | ADR-010 seule | ADR-005 et ADR-009 |
| 7 | ADR-011 seule | ADR-010 |

L'ADR-014 s'écrit dès la vague 5, mais se fusionne en dernier et seule : elle réenregistre les références.

### Ce qui doit être fait en parallèle

- **Noyau C et jumeau NumPy : deux auteurs, un contrat.** L'un sert d'oracle à l'autre. Si la même personne (ou le même agent) traduit l'un depuis l'autre, elle traduit aussi ses erreurs. Donner aux deux le tableau du contrat (ADR-002) et `test_kernels.py`, et interdire la lecture de l'autre fichier.
- **ADR-004 et ADR-005 en même temps que la voie principale, fusionnées avant l'ADR-009.** Ce sont des défauts existants. Corrigés après, ils apparaissent comme des régressions de l'optimisation, et l'oracle perd sa valeur.
- **Le job CI « sans compilateur » en même temps que le C.** `optional=True` rend un échec de compilation silencieux : sans ce job et son symétrique, personne ne saura quel noyau a été testé.
- **Les mesures** : une seule machine, jamais pendant qu'un autre agent y lance la suite. Avec 2 cœurs, mes temps ont varié de 40 % à cause de ça.

### Ce qui ne doit pas l'être

- **ADR-008, 009, 010, 011** réécrivent les mêmes méthodes de `origam.py` (`_pirls`, `_estimate_model_statistics`, `gridsearch`), et l'ADR-007 crée la classe dont elles partent. Une personne, dans l'ordre.
- **La fusion de l'ADR-014 avec quoi que ce soit d'autre** : un réenregistrement de références masque toute autre différence.
- **Les tests lourds** : `test_gridsearch_memory.py` et une mesure en même temps donnent deux résultats faux.

### Conflits de fichiers

J'ai coupé chaque étape depuis ses **seules** dépendances déclarées, puis fusionné le tout dans l'ordre 001, 002, 004, 005, 003, 006, 007 … 014. Bilan :

- Toutes s'appliquent sur leurs seules dépendances, et passent la suite entière ainsi : la colonne « Dépend de » est donc complète.
- **Aucun conflit**, même entre 009 et 012, qui touchent toutes deux `_design.py` et `test_design.py`.
- L'arbre final est exactement celui de la série testée.

| | 003 | 004 | 005 | 006 | 007 | 008 | 009 | 010 | 011 | 012 | 013 | 014 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `_kernels*.{c,py}` | ● | | | | | | | | | | | |
| `_design.py` | | | | ● | ● | ● | ● | ● | | ● | | |
| `terms.py` | | | | ● | ● | | | | | | | |
| `utils.py` | | | | ● | | | | | | | | |
| `origam.py` : prédiction | | | | | ● | | | | | | | |
| `origam.py` : `_pirls` | | | | | | ● | ● | ● | | | | ● |
| `origam.py` : statistiques | | ● | ● | | | ● | | | ● | | | |
| `origam.py` : gridsearch | | | | | | ● | | ● | | | | |
| `origam.py` : boucles externes | | | | | | | | ● | ● | | | |
| `distributions.py` | | | | | | | | | | | | ● |
| `setup.py`, `pyproject.toml` | ● | | | | | | | | | | ● | |
| `.github/` | | | | | | | | | | | ● | |

Deux points dans une même ligne : à enchaîner. Trois exceptions, vérifiées par fusion réelle : 004, 005 et 008 sur « statistiques », 009 et 012 sur `_design.py`, 014 avec 009 et 010 sur `_pirls`.

### Répartition type

- **Seul** : 001 → 004 → 005 → 002 → 006 → 007 → 008 → 009 → 010 → 011 → 012, puis 003 → 013. Tu as déjà 96 % du gain avant d'écrire une ligne de C.
- **À deux** : A prend 001 → 002 → 006 → 007 → 008 → 009 → 010 → 011. B prend 004 → 005 → 003 → 013 → 012.
- **Avec des agents** : quatre agents sur la vague 1, chacun dans son `git worktree`, puis un seul sur la voie principale. Un agent relecteur, qui n'a pas écrit le code, rejoue l'oracle à chaque fusion : AGENTS.md interdit de certifier son propre travail.

## Registre des lignes à problème

Tout ce qui m'a fait perdre du temps, ou qui en fera perdre. Le détail est dans l'ADR citée.

### Dans le code actuel (`baf65a4`)

| Ligne | Problème | Conséquence mesurée | ADR |
|---|---|---|---|
| `terms.py:1210-1215`, `1844-1849` | la contrainte somme-nulle est appliquée à la matrice du modèle | densité 20,5 % → 40,1 %, X'WX presque 3 fois plus cher | 006, 008 |
| `terms.py:1209`, `1843` | `argmax(abs(c))` : ex æquo sur données symétriques | le pivot, donc le sens des coefficients, dépend du dernier bit | 006 |
| `utils.py:758` | récurrence de De Boor sur toutes les colonnes | 16 fois plus lent que nécessaire | 006 |
| `origam.py:1547` | X'WX creux, refait à chaque itération même quand W ne change pas | 64 % du temps d'un `fit` | 008 |
| `origam.py:1539`, `1566` | `vars()` : les callbacks voient toutes les variables locales | renommer une variable de `_pirls` est une rupture d'API | 008 |
| `origam.py:2045` | poids convertis en float32 | précision des poids 6e-8 ; un produit de plus avec poids | 008, 015 |
| `origam.py:1325`, `1336`, `1368` | QR dense n × m pour les statistiques | 600 Mo pour n = 1e5 | 009 |
| `origam.py:1326-1335` | commentaire : les QR répétés par blocs font planter Accelerate sur macOS | interdit la solution évidente (QR par blocs) | 009 |
| `sparse_core.py:16-28` | note « F1 » : aucun filtrage de N ne récupère la covariance | vraie, mais ne vaut que pour N seule ; à mettre à jour | 009 |
| `origam.py:1424` | `clip(min=tiny)` : une colonne vide à 1e-17 devient une vraie colonne | dimensions de confusion fausses | 004, 008 |
| `origam.py:1438` | `pinv(N_rr)` avec son seuil par défaut | sous-espaces inclinés de 1e-3 ; 6 modèles sur 289 avec une p-value fausse de plus de 0,01, jusqu'à 0,000 au lieu de 0,93 | 004 |
| `origam.py:2638` | `pinv(LV)` avec son seuil par défaut | des directions de pur bruit dominent le score | 004 |
| `origam.py:2220` | racine d'une variance à -1e-20 | `se` à NaN dans près d'un ajustement sur deux de `s(0) + l(0)` dès que λ ≥ 10 | 005 |
| `origam.py:2461` | signe du déterminant d'une matrice singulière | REML change quand on permute les lignes | 005 |
| `origam.py:2232`, `2266`, `2339` | la même log-vraisemblance calculée 3 fois | temps perdu, surtout en Poisson | 005 |
| `origam.py:3586-3597` | chaque candidat recompile ses termes et calcule p-values, REML, covariance | autant de jeux de statistiques que de candidats, un seul utile | 010 |
| `origam.py:3561-3563` | en parallèle, le démarrage à chaud est perdu | 8 itérations par candidat au lieu de 2 | 010 |
| `distributions.py:862-899` | l'échelle de `TDist` est un pas d'itération : l'appeler deux fois la déplace | écart de 4e-5 sur l'échelle si on n'y prend pas garde | 011 |
| `origam.py:1046` | `fit_fs` inverse une matrice singulière quand des termes sont confondus | GCV final entre 0,70 et 0,85 selon l'ordre des lignes, 9 ajustements sur 16 sans convergence | 015 |
| `terms.py:1178`, `origam.py:282-295` | `constraints` change la matrice du modèle, mais rien ne le sait | `gridsearch(constraints=[…])` perd en silence tous les candidats contraints | 015 |
| `origam.py:3947` | tirages par `multivariate_normal` (SVD) | un signe bascule au dernier bit : `random_state` ne garantit pas les mêmes tirages d'une machine à l'autre | 015 |
| `pypi.yml:74`, `78` | la publication cherche un wheel `none-any` | échoue dès qu'il y a une extension C | 013 |
| `pypi.yml:85` | `python -m pytest` à la racine importe `./origam` | le wheel n'est jamais testé | 013 |

### Dans le code à écrire

| Endroit | Piège | Comment il se voit | ADR |
|---|---|---|---|
| `sum_to_zero` | `np.arange` sans `dtype=np.int32` | toute la matrice du modèle passe en int64 ; `test_bam_memory_bound` à 196 Mo pour 157 permis | 006 |
| `sum_to_zero` | zéros explicites gardés dans Z | `Z'PZ` devient dense ; `test_OOM_*` demande 47 Gio | 006 |
| `basis_rows` (C) | conversion d'un NaN en `int` : comportement indéfini | rien, ou un accès hors limites ; UBSan le voit | 003 |
| `basis_rows` (C) | `fmod` n'a pas le signe du `%` de Python | bases périodiques fausses à gauche du domaine | 003 |
| ordre 0 | `floor(t)` et la comparaison aux nœuds ne tombent pas toujours dans la même case | facteurs décalés d'un niveau sur certains codes | 002, 003 |
| `gram` | variable à peu de valeurs distinctes : la contrainte annule une colonne, à ±2e-14 près | `sqrt` rend NaN, ou le bruit devient une vraie colonne | 008 |
| `_pirls` | lignes masquées : `0 * inf` | aucun résultat faux, mais un repli silencieux sur le QR dense | 008 |
| `_pirls` | N réutilisée pour le REML d'`ExpectileGAM` | REML faux : ses poids de travail sont asymétriques | 008 |
| `Design.kernels` | un module gardé en attribut n'est pas sérialisable | `gridsearch(n_jobs=2)` échoue | 007 |
| ordre de spline > 15 | le noyau C s'arrête à 15 | `inconsistent run buffers` | 007 |
| facteur `by` | table indexée par le code du niveau | 160 Mo par bloc pour des codes comme `20240101` | 007 |
| facteur R | supprimer les directions faibles au lieu de les factoriser | `se` à 1e-6 près au lieu de 1e-8 | 009 |
| `_score_only` | oublié sur l'instance après une exception | tous les `fit` suivants sans p-values ni covariance | 011 |
| `_last` | lu en deux fois alors qu'un autre thread le remplace | le facteur R d'un candidat attribué à un autre | 010 |
| accumulateurs | un M × M par groupe de lignes | 8 × 200 Mo pour un tenseur à 5 000 coefficients | 012 |
| boucle de développement du C | `uv sync` ne recompile pas ; une erreur de compilation garde l'ancien `.so` | les tests passent, sur l'ancien noyau | 003 |
| CI, ASan | pytest capture la sortie du processus qui avorte | code de sortie 1 et zéro ligne de rapport ; il faut `-s` | 003, 013 |
| tests | comparer C et NumPy bit à bit | vrai avec gcc sur x86, faux dès que le compilateur fusionne les FMA (arm64) | 002 |

## ADR-000 — Représenter le modèle par des suites de non-nuls

**Statut** : à accepter en premier. Elle fonde toutes les autres.

### Contexte

Une ligne de spline cubique a 4 non-nuls consécutifs. origam construit pourtant une matrice creuse générale, puis lui applique la contrainte somme-nulle, qui double sa densité. Avec 8 termes de 20 splines, n = 1e5 :

| Produit X'WX | Temps |
|---|---|
| creux, contrainte appliquée (code actuel) | 1 240 à 2 090 ms |
| creux, base brute | 370 à 620 ms |
| dense par blocs de 4 096 lignes (BLAS, 1 thread) | 117 ms |
| suites de non-nuls, C | 19,7 ms |

### Décision

Écrire `X = B T` et ne jamais former X.

- **B**, la base brute, est stockée en « suites » : pour chaque suite r et chaque ligne i, une colonne de départ `start[r][i]` et `len[r]` valeurs consécutives.
- **T**, petite et très creuse, porte tout le reste : repli des bases périodiques, contrainte somme-nulle, projection des `ti`. Elle s'applique **après** le produit.

```
X'WX = T' (B'WB) T        Xβ = B (Tβ)        diag(X C X') = diag(B (T C T') B')
```

| Terme | Suites par ligne |
|---|---|
| `s` d'ordre p | 1 suite de p + 1 |
| `l`, `f`, intercept | 1 suite de 1 |
| `te(a, b)` | (p_a + 1) suites de (p_b + 1) |
| `s(…, by=facteur)` à k niveaux | 1 seule suite pour les k niveaux |

### Invariants à ne jamais casser

1. Deux suites ne touchent jamais la même colonne sur une même ligne.
2. `0 ≤ start` et `start + len ≤ M`. Le C ne le vérifie pas : `Design._evaluate` le fait, une fois.
3. Une ligne masquée porte `w2 = 0` **et** `wz = 0`.
4. Une colonne sans donnée, ou annulée par la contrainte, donne une ligne et une colonne **exactement** nulles dans X'WX.
5. T est en int32 et sans zéro explicite.

### Alternatives rejetées

- **Garder le creux général et optimiser autour** : le meilleur produit creux reste une vingtaine de fois plus lent que les suites.
- **Reparamétrer pour rendre X dense mais petit** (Householder) : la contrainte devient dense, `te(40, 40)` ne tient plus en mémoire (c'est l'objet des tests `test_OOM_*`).
- **Discrétiser les covariables** comme `bam(discrete=TRUE)` : 4 fois plus rapide avec 256 classes, mais 8e-4 d'erreur sur les prédictions. À 1 000 classes, plus lent que les suites.

## ADR-001 — Un oracle avant d'optimiser

| | |
|---|---|
| **Statut** | proposé |
| **Branche** | `test/perf-oracle` |
| **Dépend de** | rien, part de `main` |
| **Débloque** | toutes les fusions qui touchent aux calculs |
| **Fichiers** | `benchmarks/bench.py`, `benchmarks/differential.py` |
| **Taille** | +293 / −22 lignes, tests compris |
| **Patch complet** | [Annexe P-001](#annexe-p-001--oracle-différentiel) |

### Contexte

Les 17 références « golden » couvrent des modèles simples. En écrivant ce plan, j'ai introduit deux erreurs numériques que la suite complète a laissées passer. Un oracle aléatoire les a vues toutes les deux.

Il y a un second piège : sur les modèles à termes confondus, le code actuel n'est pas d'accord avec **lui-même**. Comparé à sa propre sortie sur lignes permutées, il échoue 142 fois sur 4 704, avec jusqu'à 30 % d'écart relatif sur les p-values et 15 % sur un λ choisi par `fit_fs`. Un oracle naïf crie donc au loup.

### Décision

`benchmarks/differential.py` ajuste 300 modèles aléatoires (termes, familles, poids, offsets, `chunk_size`) sur deux copies du dépôt, et compare 12 sorties. Un tiers passe aussi par `gridsearch`, et une partie des gaussiens par `fit_fs`.

Trois passages : la référence, la référence **sur lignes permutées** (son bruit propre), le nouveau code. Une sortie qui bouge déjà de plus d'un dixième de la tolérance dans la référence ne peut pas juger le nouveau code : elle est écartée, et comptée.

`benchmarks/bench.py` gagne les scénarios Poisson et logistique, l'opération `predict`, et les options `--scenario` et `--repeats`.

### Tolérances

| Sortie | Écart relatif permis | Pire écart obtenu |
|---|---|---|
| prédictions, edof | 1e-7 | 2e-8 |
| score, AIC, log-vraisemblance | 1e-8 | 7e-9 |
| intervalles, REML | 1e-6 | 2e-7 |
| `se`, p-values, lam | 1e-5 | 1e-6 |

### Lignes à problème

- `gam.set_params(tol=1e-9, max_iter=200)` : indispensable. À la tolérance par défaut (1e-4), deux solveurs justes diffèrent de 1e-6, et l'oracle ne mesure plus rien.
- `KNOWN_REFERENCE_ERRORS` : un seul cas (113, une p-value), arbitré en calcul à 160 bits. **Ne jamais y ajouter une ligne sans arbitrage** : c'est la porte par laquelle un vrai bug passerait.

### Tests et commandes

```bash
git worktree add ../origam-ref baf65a4
uv run --no-sync python benchmarks/differential.py run ref.npz   --path ../origam-ref            # 2 min 20
uv run --no-sync python benchmarks/differential.py run noise.npz --path ../origam-ref --shuffle  # 2 min 20
uv run --no-sync python benchmarks/differential.py run new.npz
uv run --no-sync python benchmarks/differential.py compare ref.npz new.npz noise.npz
uv run --no-sync pytest origam/tests/test_benchmarks.py -q
```

`ref.npz` et `noise.npz` se calculent une seule fois. Les garder hors du dépôt.

### Critères de succès

| Critère | Seuil | Obtenu |
|---|---|---|
| sorties comparées | ≥ 4 000 | 4 704 |
| sorties écartées pour instabilité | ≤ 6 % | 216 (4,6 %) |
| l'oracle attrape une erreur plantée | oui | voir [annexe T](#annexe-t--mutations) |

### En parallèle

**Peut** démarrer tout de suite, seule, par quelqu'un qui n'écrira pas le noyau. **Doit** être fusionnée avant l'ADR-008. Aucun fichier commun avec une autre étape.

### Alternatives rejetées

- **Comparer à mgcv** : l'oracle de référence du projet, mais il ne dit pas si *cette* optimisation a changé quelque chose. À garder pour les changements statistiques.
- **Des tolérances plus larges et pas de passage permuté** : il aurait fallu 1e-2 sur les p-values. Autant ne rien vérifier.

## ADR-002 — Le contrat des noyaux, et leur version NumPy

| | |
|---|---|
| **Statut** | proposé |
| **Branche** | `feat/kernels-numpy` |
| **Dépend de** | rien, part de `main` |
| **Débloque** | ADR-003, ADR-006 |
| **Fichiers** | `origam/_kernels_py.py`, `origam/tests/test_kernels.py` |
| **Taille** | +284 / −0 lignes, tests compris |
| **Patch complet** | [Annexe P-002](#annexe-p-002--noyaux-numpy-et-contrat) |

### Contexte

Six boucles concentrent tout le coût en n. Les isoler derrière une signature fixe permet d'écrire le C et le NumPy séparément, de les comparer, et de changer d'avis plus tard.

### Décision

`origam/_kernels_py.py` expose six fonctions et une constante. Le C de l'ADR-003 aura exactement les mêmes.

`runs = (start, val, lens, n, a, b)` : `start` int32 de forme (R, n) ; `val` float64, un bloc (n × len[r]) par suite, mis bout à bout ; `lens` int32 de taille R ; les lignes traitées sont `a ≤ i < b`.

| Fonction | Effet | Coût |
|---|---|---|
| `basis(x, lo, hi, cells, order, periodic, col0, start, val)` | remplit `start` et `val` pour une spline | n · p² |
| `gram(*runs, w2, wz, N, r)` | `N += B' diag(w2) B`, `r += B' wz` | n · K² / 2 |
| `matvec(*runs, beta, out)` | `out[a:b] = B beta` | n · K |
| `rmatvec(*runs, x, r)` | `r += B' x` | n · K |
| `quadform(*runs, C, M, out)` | `out[a:b] = diag(B C B')` | n · K² / 2 |
| `scatter(*runs, sw, M, D)` | lignes denses de `diag(sw) B` | n · K |
| `MAX_ORDER` | ordre de spline maximal | |

K est le nombre de non-nuls par ligne (33 dans l'exemple), M le nombre de colonnes brutes.

Règles communes :

- L'appelant alloue toutes les sorties. Le noyau n'alloue rien de durable.
- `gram` peut ne remplir que le triangle supérieur. L'appelant symétrise.
- `gram` et `rmatvec` **accumulent** ; `matvec`, `quadform` et `scatter` **écrasent** leur tranche.

### Les idées qui rendent la version NumPy rapide

1. **`basis`** : récurrence de De Boor locale, sur `order + 1` colonnes au lieu de M. 44,3 ms pour 8 termes et 1e5 lignes, contre 790 ms pour la récurrence actuelle, matrice creuse comprise.
2. **`gram`** : remplir des blocs denses de 4 096 lignes puis laisser BLAS faire `D.T @ D`. NumPy reconnaît le motif et appelle `syrk`, deux fois moins d'opérations. 117 ms, contre 1 240 ms au mieux pour le produit creux actuel.
3. **`scatter`** : écrire colonne par colonne avec un indice plat, `flat[at + e] = …`. Deux fois plus rapide que `D[rows, cols] += …`, et permis par l'invariant 1.
4. **Lignes très creuses** (grands facteurs) : au-delà d'un seuil, le produit creux de SciPy redevient meilleur que le dense. La bascule est `60 K² < M² / 2`.

### Lignes à problème

- **NaN** : `np.floor(nan).astype(np.int32)` donne -2147483648. Le test `test_basis_is_defined_everywhere` l'a trouvé dans ma première version. D'où le `np.where(s >= 0, …, 0.0)`.
- **Ordre 0** : `floor(s * cells)` et la comparaison `s >= k * step` ne donnent pas toujours la même case. Les facteurs passent par là : garder la comparaison, comme le code actuel.
- **Extrapolation** : hors du domaine, la base continue suivant sa tangente. Elle demande la base d'ordre inférieur, qu'il faut copier avant la dernière passe.
- **Période** : le repli se fait modulo `1 + 1e-9`, pas 1. C'est une bizarrerie de `utils.py` ; la reproduire à l'identique.

### Tests

Rouge attendu : `ImportError: cannot import name '_kernels_py'`.

```bash
uv run --no-sync pytest origam/tests/test_kernels.py -q
```

`test_kernels.py` compare chaque noyau à un oracle **indépendant** : `scipy.interpolate.BSpline` pour la base, l'algèbre dense écrite naïvement pour les cinq autres. Il est paramétré sur les noyaux présents : quand le C arrive, il est testé sans changer une ligne.

### Critères de succès

| Critère | Seuil | Obtenu |
|---|---|---|
| `test_kernels.py` | tout vert, 1 ignoré (pas de C) | 16 verts, 1 ignoré |
| écart à SciPy | ≤ 1e-14 | vert |
| suite existante | inchangée | inchangée : rien n'importe encore ce module |

### En parallèle

**Peut** démarrer tout de suite. **Doit** être écrite par quelqu'un d'autre que l'auteur du C (voir [plus haut](#ce-qui-doit-être-fait-en-parallèle)). Le contrat ci-dessus est le seul point de contact : une fois fusionné, il ne bouge plus sans les deux.

### Alternatives rejetées

- **`bincount` sur des paires d'indices** : 576 appels pour 8 termes, 264 ms au lieu de 117 ms.
- **`BSpline.design_matrix` de SciPy pour la base** : c'est du code compilé gratuit, donc tentant. Mais 11,3 ms par variable, contre 3,9 ms pour la récurrence locale en NumPy.
- **Numba** : une dépendance lourde (LLVM), un temps de compilation au premier appel, et du retard à chaque nouvelle version de Python. Contraire à la règle du dépôt sur les dépendances.

## ADR-003 — Le noyau C

| | |
|---|---|
| **Statut** | proposé |
| **Branche** | `feat/kernels-c` |
| **Dépend de** | [ADR-002](#adr-002--le-contrat-des-noyaux-et-leur-version-numpy) |
| **Débloque** | ADR-013 |
| **Fichiers** | `.gitignore`, `origam/_kernels.c`, `pyproject.toml`, `setup.py` |
| **Taille** | +582 / −0 lignes, tests compris |
| **Patch complet** | [Annexe P-003](#annexe-p-003--noyau-c) |

### Contexte

Une fois la structure de données changée, voici ce que le C apporte encore. n = 1e5, 8 termes, 1 thread :

| Noyau | NumPy | C | Rapport |
|---|---|---|---|
| `basis`, 8 variables | 44,3 ms | 5,9 ms | × 7,5 |
| `gram` | 117 ms | 19,7 ms | × 5,9 |
| `matvec` | 17,0 ms | 1,6 ms | × 10 |
| `rmatvec` | 14,7 ms | 2,4 ms | × 6,0 |
| `quadform` | 156 ms | 25,1 ms | × 6,2 |
| `scatter` | 35,2 ms | 21,9 ms | × 1,6 |

D'où vient l'écart, par ligne de données :

| Noyau | NumPy | C |
|---|---|---|
| `basis` | une trentaine de passes sur les n lignes, avec tableaux temporaires | une seule passe, tout dans les registres |
| `gram` | 13 000 multiplications, mais par BLAS | 609 multiplications, avec accès indirects |
| `matvec`, `rmatvec` | 33 indexations de n lignes, une par non-nul | une passe par suite |
| `quadform` | 26 000 multiplications, par BLAS | 609 |
| `scatter` | 33 écritures par colonne | 33 écritures par ligne : presque pas de calcul, donc peu de gain |

Sur un modèle complet, cela donne un rapport de 2,4 à 4,9 selon le nombre d'itérations. Le C vaut donc surtout pour les GLM, les intervalles de confiance et la prédiction en service.

### Décision

Un fichier, `origam/_kernels.c`, 550 lignes de C11, sans aucune dépendance.

- **API stable de CPython** (`Py_LIMITED_API = 0x030B0000`) : un seul wheel par plateforme pour Python 3.11 à 3.15. Le protocole buffer fait partie de cette API depuis la 3.11, ce qui tombe pile sur la version minimale du projet.
- **Pas d'en-têtes NumPy** : les tableaux arrivent par le protocole buffer. Aucun couplage à la version de NumPy.
- **Aucune allocation, GIL relâché** pendant les calculs. C'est ce qui rendra l'ADR-012 possible en 30 lignes de Python.
- **`optional=True`** dans `setup.py` : sans compilateur, l'installation depuis GitHub réussit et les noyaux NumPy prennent le relais.
- **Dans AGENTS.md**, si tu acceptes cette ADR : ajouter la commande de recompilation, et la règle « `_kernels.c` et `_kernels_py.py` changent ensemble, ou pas du tout ».

### L'écrire dans cet ordre

Les numéros de ligne sont ceux de `_kernels.c` dans l'[annexe P-003](#annexe-p-003--noyau-c). Après chaque sous-étape : recompiler, puis `pytest origam/tests/test_kernels.py -x`. Le test des produits enchaîne les cinq noyaux dans cet ordre, donc l'échec avance d'un cran à chaque fois.

| | À écrire | Lignes | Premier échec restant |
|---|---|---|---|
| a | tampons, vérifications, module vide | 15-29, 273-363, 522-550 | `no attribute 'basis'` |
| b | `basis` | 31-108, 365-393 | `no attribute 'gram'` |
| c | `gram` | 110-162, 395-426 | `no attribute 'matvec'` |
| d | `matvec` et `rmatvec` | 164-204, 428-467 | `no attribute 'quadform'` |
| e | `quadform` | 206-254, 469-494 | `no attribute 'scatter'` |
| f | `scatter` | 256-271, 496-520 | aucun : 32 verts |

Les sous-étapes b à f sont indépendantes entre elles : à deux, l'un prend `basis` (le seul noyau qui contient des mathématiques, `-k "basis or order"`), l'autre les cinq produits (`-k products`).

### Lire le C : trois passages importants

**1. La base, ligne par ligne.** `!(s >= 0.0)` attrape à la fois la gauche du domaine et NaN, avant toute conversion en entier.

```c
if (!(s >= 0.0)) { /* left of the domain, or NaN: never cast NaN to int */
    k = 0;
    u = 0.0;
    d = t;
} else if (s > 1.0) {
    k = cells - 1;
    u = 1.0;
    d = t - cells;
} else {
    k = (int)t;
    if (k >= cells)
        k = cells - 1;
    u = t - k;
}
```

**2. Le produit, par blocs de 256 lignes et par paires de suites.** Les constantes littérales `4, 4` permettent au compilateur de dérouler les boucles. Ces cas particuliers sont la seule « optimisation » du fichier ; ici, ils valent un facteur 1,9 sur `gram`.

```c
if (la == 4 && lb == 4)
    gram_pair(4, 4, sa, sb, wv, xb, cnt, M, N);
else if (la == 4 && lb == 1)
    gram_pair(4, 1, sa, sb, wv, xb, cnt, M, N);
```

**3. La frontière avec Python.** Chaque tampon est vérifié (type, contiguïté, taille) avant de relâcher le GIL, et rendu sur tous les chemins d'erreur.

```c
Py_BEGIN_ALLOW_THREADS
gram(r.start, r.val, r.len, r.R, n, a, e, PTR(b, 3, double), PTR(b, 4, double), M,
     PTR(b, 5, double), PTR(b, 6, double));
Py_END_ALLOW_THREADS
release(&b);
Py_RETURN_NONE;
```

### Lignes à problème

| Ligne de `_kernels.c` | Problème | Parade |
|---|---|---|
| `75`, `(int)t` | comportement indéfini si `t` est NaN ou énorme | bornes testées avant, lignes 66 et 70 ; `test_basis_is_defined_everywhere` |
| `59-61`, `fmod` | garde le signe du dividende, contrairement à `%` en Python | `if (s < 0.0) s += period;` |
| `81-87`, ordre 0 | `floor(x · cells)` met certains nœuds, comme 1/49, dans la case précédente | comparer aux nœuds après coup ; `test_order_zero_bins_start_at_the_knots` |
| `118`, `215`, `sa[i] * M` | dépasse 32 bits dès M > 46 340 | conversion en `ptrdiff_t` **avant** la multiplication |
| `131`, `wv[…]` | 32 Ko sur la pile | acceptable même avec les piles de threads de 128 Ko de musl ; ne pas augmenter `OG_BLOCK` sans y penser |
| `118`, `142`, `180`, `186`, `201`, `215`, `268` | `start` hors bornes : lecture ou écriture hors du tableau | **pas vérifié ici** : c'est l'invariant 2, tenu par `Design._evaluate` |
| `112-115`, `restrict` | deux sorties qui se recouvrent donneraient n'importe quoi | jamais deux threads sur le même tampon de sortie |
| `285`, format `'l'` | sous Windows `long` fait 4 octets, ailleurs 8 | on vérifie `itemsize`, pas la lettre seule |
| `302-303`, `release` | un tampon oublié sur un chemin d'erreur bloque le tableau NumPy à vie | un seul point de sortie : `take` et `bad_size` rendent tout |
| `538-540`, `Py_mod_gil` | sans ce slot, importer le module réactive le GIL sur 3.14t | présent ; et wheel propre à la version, car 3.14t n'a pas d'API stable |
| `25-29`, MSVC | pas de `restrict`, pas de tableaux de taille variable | macro `OG_RESTRICT`, et aucune taille variable dans le fichier |

Et dans `setup.py` : `optional=True` rend un échec de compilation invisible. Parade : `ORIGAM_REQUIRE_NATIVE=1`, en CI comme en local (voir [plus bas](#compiler)).

### Compiler

```bash
uv sync --all-extras          # la première fois : construit l'extension au passage

# après chaque modification du C
rm -f origam/_kernels*.so
uv run --no-sync --with setuptools python setup.py build_ext --inplace
ORIGAM_REQUIRE_NATIVE=1 uv run --no-sync pytest origam/tests/test_kernels.py -q

# avertissements au maximum : aucun attendu
gcc -std=c11 -O3 -Wall -Wextra -Wconversion -Wshadow -DPy_LIMITED_API=0x030B0000 -fsyntax-only \
    -I"$(uv run --no-sync python -c 'import sysconfig; print(sysconfig.get_path("include"))')" origam/_kernels.c
```

Deux pièges dans cette boucle :

- **`uv sync` ne recompile pas** quand seul `_kernels.c` a changé. Tu testes alors l'ancien noyau.
- **Une erreur de compilation rend un code de sortie 0 et laisse l'ancien `.so` en place**, à cause d'`optional=True`. D'où le `rm` et `ORIGAM_REQUIRE_NATIVE`.

`-O3` suffit. Variantes mesurées, en ms, n = 1e5 et 8 termes :

| Variante | `basis` | `gram` | `matvec` | `rmatvec` | `quadform` |
|---|---|---|---|---|---|
| **`-O3` (retenu)** | 5,9 | 17,9 | 1,3 | 2,5 | 22,6 |
| `-O2` | 10,0 | 18,9 | 1,3 | 1,9 | 21,9 |
| `-O3 -mavx2 -mfma` | 6,3 | 18,9 | 1,3 | 3,0 | 24,3 |
| `-O3 -march=native` | 5,7 | 19,1 | 1,3 | 3,0 | 24,8 |
| clang `-O3` | 10,1 | 18,6 | 1,3 | 1,9 | 23,9 |
| sans les cas 4 × 4, 4 × 1, 1 × 4 | 5,6 | 33,5 | 1,3 | 2,5 | 21,8 |
| blocs de 32 lignes au lieu de 256 | 5,7 | 17,9 | 1,3 | 2,6 | 23,1 |
| blocs de 1 024 | 5,6 | 17,8 | 1,3 | 2,5 | 21,7 |
| blocs de 4 096 | 5,9 | 18,9 | 1,2 | 2,4 | 22,0 |
| données triées par variable | 6,5 | 19,6 | 1,2 | 2,1 | 22,1 |

Seule la perte des cas particuliers change vraiment `gram`. AVX2 et `-march=native` n'apportent rien : les accès indirects dominent. `-O2` et clang ralentissent `basis` (10 ms au lieu de 6), sans effet visible sur un `fit`. **Aucune raison de compiler pour une machine précise, ni d'ajouter un aiguillage SIMD.**

### Tests

Rouge attendu, avant d'ajouter le C : `ORIGAM_REQUIRE_NATIVE=1` fait échouer `test_compiled_kernels_are_there_when_expected`.

```bash
ORIGAM_REQUIRE_NATIVE=1 uv run --no-sync pytest origam/tests/test_kernels.py -q
```

Puis sous AddressSanitizer et UBSan. C'est le test qui compte pour du C, à refaire à chaque modification. Sous Linux seulement (`LD_PRELOAD` n'existe pas sur macOS) ; depuis un Mac, passer par la CI de l'ADR-013 ou par un conteneur :

```bash
source .venv/bin/activate
gcc -std=c11 -O1 -g -fPIC -shared -Wall -Wextra -Werror \
    -fsanitize=address,undefined -fno-sanitize-recover=undefined -DPy_LIMITED_API=0x030B0000 \
    -I"$(python -c 'import sysconfig; print(sysconfig.get_path("include"))')" \
    origam/_kernels.c -o origam/_kernels.abi3.so
LD_PRELOAD="$(gcc -print-file-name=libasan.so) $(gcc -print-file-name=libubsan.so)" \
    ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 python -m pytest -q -s origam/tests/test_kernels.py
rm origam/_kernels.abi3.so    # puis recompiler normalement
```

Le `-s` est indispensable : ASan tue le processus, et sans lui pytest emporte le rapport. On voit alors un code de sortie 1 et rien d'autre.

### Si un résultat est faux, ou si ça plante

1. **Relancer avec `ORIGAM_DISABLE_NATIVE=1`.** Si le problème reste, il est dans le Python : inutile d'ouvrir `_kernels.c`.
2. **Résultat faux** : `test_kernels.py`, puis `test_design.py`. Le premier isole un noyau, le second la façon dont on l'appelle.
3. **Plantage** : pytest affiche la pile Python (`faulthandler` y est actif d'office), ASan la ligne de C. Hors pytest, `python -X faulthandler`.

### Critères de succès

| Critère | Seuil | Obtenu |
|---|---|---|
| `test_kernels.py` | tout vert, 0 ignoré | 32 verts |
| avertissements gcc et clang | 0 | 0 |
| ASan + UBSan | 0 erreur | 0 erreur, y compris sur les 94 tests du job de l'ADR-013 ; une lecture hors bornes plantée est attrapée, avec sa ligne |
| C contre NumPy, 3 000 bases tirées au hasard | mêmes colonnes, valeurs ≤ 1e-13 | écart nul |
| Python 3.11, 3.12, 3.13, 3.14 et 3.15b4 | suite entière verte depuis le dépôt | verte sur les cinq |
| un seul wheel `cp311-abi3`, installé sur 3.11, 3.12, 3.14 et 3.15b4 | tests verts, hors fichiers absents du wheel | 580 verts sur les quatre ; les 10 autres lisent des références que le wheel ne contient pas |
| Python 3.14 sans GIL | suite entière verte, GIL toujours coupé | oui |
| `abi3audit --strict` | aucun symbole hors API stable | aucun |
| sans compilateur (`CC=/nonexistent`) | installation réussie, suite verte en NumPy | oui |

### Variante sans code compilé

C'est l'ADR-002. Rien d'autre à faire : sans cette étape, tout le reste du plan fonctionne et garde 96 % du gain.

### En parallèle

**Peut** avancer dès que le contrat de l'ADR-002 est fusionné, pendant que la voie principale continue en NumPy. **Doit** être développée en même temps que le job « sans compilateur » de l'ADR-013. Ne **peut pas** être publiée sur PyPI avant l'ADR-013 : `pypi.yml` ne sait pas construire un wheel binaire.

### Alternatives rejetées

| Option | Pourquoi pas |
|---|---|
| Cython | un générateur de plus, et des milliers de lignes de C générées à la place de 550 lignes relues |
| pybind11, nanobind | du C++ pour six fonctions |
| Rust (PyO3) | sûreté mémoire réelle, mais une chaîne de compilation de plus pour qui installe depuis GitHub ; à reconsidérer si le noyau grossit |
| OpenMP dans le C | voir ADR-012 |
| CFFI, ctypes | pas de vérification des tampons, donc la même écriture à la main, côté Python |

### Retour arrière

`ORIGAM_DISABLE_NATIVE=1` chez l'utilisateur ; `git revert -m 1` de la fusion côté dépôt. Aucune autre étape n'en dépend, sauf l'ADR-013.

## ADR-004 — Corriger les bases de confusion et les p-values

| | |
|---|---|
| **Statut** | proposé |
| **Branche** | `fix/confound-bases` |
| **Dépend de** | rien, part de `main` |
| **Débloque** | ADR-009 |
| **Fichiers** | `origam/origam.py`, `origam/tests/test_confounded_models.py` |
| **Taille** | +76 / −26 lignes, tests compris |
| **Patch complet** | [Annexe P-004](#annexe-p-004--bases-de-confusion) |

C'est une correction, pas une optimisation. Elle se trouve être aussi plus rapide.

### Contexte

Pour tester un terme, origam retire d'abord les directions que les autres termes savent déjà expliquer. Il calcule pour cela, terme par terme, `M = N_ii - N_ir pinv(N_rr) N_ri` (`origam.py:1438`).

`pinv` coupe les valeurs propres sous 1e-15 fois la plus grande. Or quand deux **autres** termes sont confondus entre eux, `N_rr` a justement des valeurs propres autour de ce seuil. Certaines sont gardées, d'autres non, au gré de l'arrondi.

Mesuré contre une résidualisation exacte :

- `s(0) + te(0, 1) + s(1)`, le modèle « effets principaux plus interaction » : sous-espaces inclinés de 3e-4 à 4e-3 **pour les 12 tirages essayés**. Effet sur les p-values : au plus 0,004.
- 289 modèles aléatoires (ceux de l'oracle) : 6 ont une p-value fausse de plus de 0,01. Le pire : `s(2) + te(2, 0) + s(0)`, lien log, n = 427, où la p-value de `s(2)` sort à 1e-16 au lieu de 0,93. Le plus trompeur : `te(1, 2) + ti(2, 0) + s(2) + te(2, 0)`, où 0,008 aurait dû être 0,082 : le premier terme passe pour significatif.

Coût : avec 40 termes et n = 5 000, ce calcul prend 10,9 s sur les 15,7 s du `fit`.

### Décision

1. Une seule factorisation pour tous les termes. L'inverse du complément de Schur est un bloc de `(R'R)⁻¹ = K K'`, donc les valeurs propres cherchées sont `1 / sv²`, avec `sv` les valeurs singulières des lignes `K_i` de `K = R⁻¹`. Aucune pseudo-inverse.
2. Une crête de 1e-8 sur R (1e-16 sur N) garde K finie quand une confusion est exacte.
3. Dans `_compute_p_value`, seuil explicite `rcond=1e-13` pour la pseudo-inverse de la covariance testée.

Résultat : sur les 289 modèles, plus aucune p-value à plus de 0,01 de celle qu'on obtient avec les bases exactes. Et 0,08 s au lieu de 10,9 s avec 40 termes.

### Lignes à modifier

| Ligne | Avant | Après |
|---|---|---|
| `origam.py:1413-1419` | docstring : « below that, misclassification is absent in practice » | la nouvelle garantie |
| `origam.py:1423-1450` | boucle avec `pinv(N_rr)` puis `eigh(M)` | un QR, un `solve_triangular`, une SVD par terme |
| `origam.py:2638` | `np.linalg.pinv(LV)` | `pinv(LV, rcond=1e-13, hermitian=True)` après symétrisation |

### Lignes à problème

- **Le seuil 1e-13 n'est pas réglable au hasard.** À 1e-10, on coupe de vraies directions : dans le cas 57 de l'oracle, une valeur propre à 4,9e-11 compte, et la p-value qui l'inclut est confirmée en calcul à 200 bits. À 1e-15, des directions de pur bruit dominent le score.
- **`origam.py:1424`, `clip(min=tiny)`** : une colonne vide à 1e-17 est ramenée à une norme de 1, et devient une vraie colonne de bruit. D'où `np.where(d > 0, d, 1.0)`. Avec un QR une colonne sans donnée vaut exactement 0 ; avec X'WX, c'est l'ADR-008 qui doit la mettre à 0.
- **Le seuil 0,08 reste inchangé.** C'est une décision statistique du projet ; cette ADR ne corrige que le calcul.
- **Ce que l'ADR ne règle pas** : si la covariance testée a des directions à 1e-16 de la plus grande, la p-value n'est pas déterminée en double précision, avant comme après. Cas 88, 184 et 198 de l'oracle ; pour ce dernier, 0,974 avant, 0,999 après, 0,722 en calcul à 200 bits.

### Note de conception demandée par AGENTS.md

- *Ce que dit la méthode* : Wald sur les directions identifiables. Le calcul demandé est le spectre du complément de Schur, inchangé.
- *Référence* : ni une nouvelle méthode, ni un nouveau seuil. L'arbitre est la résidualisation par moindres carrés de la matrice du modèle elle-même.
- *Effet visible* : des p-values changent sur les modèles à termes confondus. À annoncer dans le CHANGELOG, rubrique « Fixed ».

### Tests

Rouge attendu : 4 échecs (angle ≈ 1e-3 pour 1e-6 permis).

```bash
uv run --no-sync pytest origam/tests/test_confounded_models.py origam/tests/test_x1_pvalues.py -q
```

### Critères de succès

| Critère | Seuil | Obtenu |
|---|---|---|
| angle avec les bases exactes | < 1e-6 | vert sur les 4 tirages |
| `test_x1_pvalues.py`, `test_x2_sum_to_zero.py` | inchangés, verts | verts |
| oracle | 0 failure, 1 sortie corrigée (113) | oui |

### Variante sans code compilé

Rien à faire : cette étape est en NumPy et le restera. Le travail est en m³, pas en n.

### En parallèle

**Peut** démarrer tout de suite depuis `main` : les lignes touchées ne le sont par aucune autre étape. **Doit** être fusionnée avant l'ADR-009.

### Alternatives rejetées

- **Régler le seuil de `pinv(N_rr)`** : il n'existe pas de bon seuil, les valeurs propres en question sont continues.
- **Résidualiser X terme par terme** : exact, mais n · m² par terme.

## ADR-005 — Des statistiques calculées une fois, et insensibles à l'arrondi

| | |
|---|---|
| **Statut** | proposé |
| **Branche** | `fix/statistics` |
| **Dépend de** | rien, part de `main` |
| **Débloque** | ADR-010 |
| **Fichiers** | `origam/origam.py`, `origam/tests/test_statistics_rounding.py` |
| **Taille** | +101 / −18 lignes, tests compris |
| **Patch complet** | [Annexe P-005](#annexe-p-005--statistiques-robustes) |

### Contexte

Trois défauts indépendants, dans les mêmes 300 lignes :

1. **`se` à NaN** (`origam.py:2220`). Un coefficient exactement confondu a une variance nulle, à l'arrondi près. Quand l'arrondi tombe à -1e-20, la racine rend NaN. Constaté dans **54 ajustements sur 200** de `s(0) + l(0)`, le plus simple des modèles confondus, avec λ tiré entre 1e-2 et 1e3. Jamais pour λ ≤ 1 (donc pas avec les réglages par défaut), presque une fois sur deux à partir de 10.
2. **REML instable** (`origam.py:2461`). `slogdet` d'une matrice singulière rend un signe qui est du bruit. Le REML vaut `inf` ou un nombre selon l'ordre des lignes de X. Constaté sur 11 modèles `s(0) + te(0, 1) + l(1)` sur 20.
3. **La même log-vraisemblance calculée trois fois** (`origam.py:2232`, `2266`, `2339`), et `mu` recalculé pour le GCV (`2534-2537`).

### Décision

1. Variances écrêtées à 0 avant la racine.
2. Décider de la singularité sur le conditionnement de A à diagonale unité : `λmin ≤ 1e-13 λmax` donne toujours `inf`. Sinon le déterminant sort du même spectre.
3. Une évaluation, passée en paramètre à AIC et pseudo-R².

### Lignes à modifier

| Ligne | Changement |
|---|---|
| `origam.py:2220` | `.diagonal().clip(min=0) ** 0.5` |
| `origam.py:2224-2232` | `loglik` calculé une fois, `mu=mu` passé au GCV |
| `origam.py:2244`, `2299` | paramètre optionnel `loglik=None` |
| `origam.py:2461-2470` | spectre de A équilibrée à la place de `slogdet` |
| `origam.py:2474`, `2528-2537` | paramètre optionnel `mu=None` |

### Lignes à problème

- **`_loglikelihood` est surchargée** par `PoissonGAM` (`5103`), `ZeroInflatedPoissonGAM` (`5584`) et `NegativeBinomialGAM` (`5665`). Passer par `self._loglikelihood`, jamais par la distribution.
- **`_estimate_r2` calcule aussi le modèle nul** (`2338`) : c'est le second appel légitime. Le test attend donc 2 appels, pas 1.
- **Le REML d'un modèle singulier devient `inf` là où il était parfois fini.** C'est le comportement que le code visait déjà (« fail closed »), rendu systématique.

### Tests

Rouge attendu : 3 échecs, 1 vert (`se`, REML, nombre d'appels). Le test déjà vert est un garde-fou.

```bash
uv run --no-sync pytest origam/tests/test_statistics_rounding.py origam/tests/test_x3_reml.py -q
```

### Critères de succès

| Critère | Seuil | Obtenu |
|---|---|---|
| `se` finies | toujours | oui |
| REML sur lignes permutées | égal à 1e-8 près | oui |
| appels à `_loglikelihood` par `fit` gaussien | 2 | 2 (4 avant) |
| oracle | 0 failure, 4 `se` corrigées | oui |

### Variante sans code compilé

Rien à faire : tout est en NumPy.

### En parallèle

**Peut** démarrer tout de suite depuis `main`. La fusion avec l'ADR-008, qui touche la même méthode, passe sans conflit : je l'ai faite. **Doit** précéder l'ADR-010, qui réutilise le paramètre `mu`.

### Alternatives rejetées

- **`slogdet` et un seuil sur le log-déterminant** : dépend des unités des variables.
- **Laisser le NaN dans `se`** : il part dans `save()` (`4046`) et chez l'utilisateur, sans explication.

## ADR-006 — La base et la contrainte, en temps linéaire

| | |
|---|---|
| **Statut** | proposé |
| **Branche** | `perf/basis-runs` |
| **Dépend de** | [ADR-002](#adr-002--le-contrat-des-noyaux-et-leur-version-numpy) |
| **Débloque** | ADR-007 |
| **Fichiers** | `origam/_design.py`, `origam/terms.py`, `origam/tests/test_basis_impl.py`, `origam/tests/test_design.py`, `origam/utils.py` |
| **Taille** | +191 / −51 lignes, tests compris |
| **Patch complet** | [Annexe P-006](#annexe-p-006--base-et-contrainte) |

### Contexte

`_basis_impl = "deboor"` (`utils.py:725`) évalue la récurrence de De Boor sur **toutes** les colonnes, en dense, pour n'en garder que 4 par ligne. La contrainte somme-nulle est ensuite calculée à partir de la matrice creuse complète, puis stockée dans un `lil_array` rempli en boucle Python (`terms.py:1210-1215`).

La base des 8 termes, matrice creuse comprise, n = 1e5 : 790 ms (De Boor), 180 ms (`"scipy"`, déjà présent dans le dépôt), 92 ms (`"runs"`, noyau NumPy), 50 ms (`"runs"`, noyau C). Un `fit` l'évalue deux fois : pour la contrainte, puis pour la matrice.

### Décision

1. Nouveau module `origam/_design.py`, première partie : `spline_runs`, `raw_columns`, `fold`, `column_sums`, `sum_to_zero`.
2. `_basis_impl = "runs"` par défaut. `"deboor"` et `"scipy"` restent : la première est l'oracle de la nouvelle.
3. La contrainte se calcule sur les sommes de colonnes, par blocs de 16 384 lignes, sans matrice.

### Lignes à modifier

| Ligne | Changement |
|---|---|
| `utils.py:721-725` | `_basis_impl = "runs"` et le commentaire |
| `utils.py:907-911` | `"runs"` accepté dans la validation |
| `utils.py:920` | nouvelle branche `if impl == "runs"` |
| `terms.py:1199-1215` | `return _design.sum_to_zero(self._column_sums(X))` |
| `terms.py:1827-1849` | idem pour les tenseurs, produit de Kronecker des sommes marginales |

### Lignes à problème

- **`dtype=np.int32` partout dans `sum_to_zero`.** Avec `np.arange(m)` seul, Z est en int64, puis tout ce qu'elle touche : la matrice du modèle passe de 12 à 16 octets par non-nul, et `test_bam_memory_bound` échoue à 196 Mo pour 157 permis.
- **`Z.eliminate_zeros()`.** Une fonction de base sans donnée donne `-c_j / c_p = 0`, stocké explicitement. `Z'PZ` devient alors dense, et `test_OOM_*` demande 47 Gio.
- **Le pivot** : `argmax(abs(c))` choisit entre ex æquo au dernier bit. Sur des données symétriques, deux compilateurs donneraient deux paramétrages. Prendre le premier indice à 1e-9 du maximum.
- **`indptr` en int32** : limite à 2³¹ non-nuls, soit 536 millions de lignes pour une spline cubique. Au-delà, il faudrait 17 Go pour la seule base.
- **Import circulaire** : `_design` importe `utils`. Dans `utils.b_spline_basis`, importer `_design` à l'intérieur de la fonction.
- **Niveau d'un facteur** (`by=…, by_dtype="factor"`) : la somme porte sur les lignes de ce niveau seulement.

### Tests

Rouge attendu : `ImportError` sur `_design`, et 13 échecs `unknown basis implementation 'runs'` dans `test_basis_impl.py`.

```bash
uv run --no-sync pytest origam/tests/test_design.py origam/tests/test_basis_impl.py -q
uv run --no-sync pytest origam/tests/test_x2_sum_to_zero.py origam/tests/test_x13_bam.py -q
uv run --no-sync pytest origam/tests/test_penalties.py -q -k OOM
```

### Critères de succès

| Critère | Seuil | Obtenu |
|---|---|---|
| `"runs"` contre `"deboor"`, ordres 0 à 5, périodique, extrapolation | ≤ 1e-12 | vert |
| indices de la matrice du modèle | int32 | int32 |
| `test_bam_memory_bound` | < 157 Mo | vert |
| compiler les termes, contrainte comprise, 1e5 | ≤ 100 ms | 16 ms en C, 35 ms en NumPy (921 avant) |
| construire la matrice du modèle, 1e5 | ≤ 250 ms | 81 ms en C, 118 ms en NumPy (1 056 avant) |
| fit linéaire 1e5, contre l'étape précédente | plus rapide | × 1,4 |

Le gain sur un `fit` est modeste. C'est normal : l'étape prépare la suite.

### Variante sans code compilé

C'est la même étape, avec le noyau de l'ADR-002.

Et si tu veux un gain **aujourd'hui, en une ligne** : `_basis_impl = "scipy"` à `utils.py:725`. Un `fit` à 8 termes et 1e5 lignes gagne environ 1,2 s, la suite et les 17 références restent vertes.

### En parallèle

**Peut** avancer en même temps que l'ADR-003, dès le contrat figé. Seule sur `utils.py`. **Ne pas** la mener en même temps que l'ADR-007 : même module, mêmes classes de `terms.py`.

### Retour arrière

`origam.utils._basis_impl = "deboor"` rend l'ancienne base sans toucher au code.

## ADR-007 — `Design`, et son premier client : la prédiction

| | |
|---|---|
| **Statut** | proposé |
| **Branche** | `perf/predict-design` |
| **Dépend de** | [ADR-006](#adr-006--la-base-et-la-contrainte-en-temps-linéaire) |
| **Débloque** | ADR-008 |
| **Fichiers** | `origam/_design.py`, `origam/origam.py`, `origam/terms.py`, `origam/tests/test_design.py` |
| **Taille** | +372 / −29 lignes, tests compris |
| **Patch complet** | [Annexe P-007](#annexe-p-007--design-et-prédiction) |

### Contexte

`predict` construit une matrice creuse complète pour la multiplier une fois. `confidence_intervals` fait pire : `modelmat.dot(cov)` (`origam.py:2760`) est un tableau **dense** n × m, soit 300 Mo pour n = 1e5. Et `check_X` tourne deux fois par appel (`783` puis `860`).

La prédiction est le client idéal pour valider `Design` : une seule lecture des données, aucun état, aucune itération.

### Décision

1. Chaque terme sait se décrire en suites : `_raw_width`, `_run_lengths`, `_run_transform`, `_runs` (`terms.py`).
2. `class Design(terms, X)` les assemble, évalue la base par blocs de 16 384 lignes et offre `dot(coef)` et `quadform(cov)`.
3. `predict_mu`, `_get_quantiles` et `partial_dependence` passent par `GAM._term_design(X, term)`.

La mémoire de travail ne dépend plus de n, hormis les vecteurs de sortie.

### Lignes à modifier

| Ligne | Changement |
|---|---|
| `terms.py:349` | protocole par défaut sur `Term` : une suite de longueur 1 |
| `terms.py:713`, `832` | `_runs` de `Intercept` et `LinearTerm` |
| `terms.py:1216` | `_raw_width`, `_run_lengths`, `_fold`, `_run_transform`, `_basis_runs`, `_runs` de `SplineTerm` |
| `terms.py:1886` | idem pour `TensorTerm` : produit de Kronecker ligne à ligne |
| `terms.py:2603` | `_run_transform` de `TiTerm`, avec sa projection |
| `origam.py:790` | `lp = self._term_design(X).dot(self.coef_)` |
| `origam.py:2748-2763` | `design.quadform(cov)` remplace le produit dense |
| `origam.py:3016-3026` | `check_X` une seule fois, puis `_term_design(X, term)` |

### Lignes à problème

- **L'invariant 2 se vérifie ici** : `_evaluate` contrôle `start.min() >= 0` et `start.max() + len <= M`. C'est la seule barrière entre un terme mal écrit et une lecture hors bornes en C. Coût : 0,25 ms pour 1e5 lignes. Ne pas la retirer.
- **`kernels` est une propriété, pas un attribut.** Un module gardé sur l'instance empêche `pickle`, donc `gridsearch(n_jobs=2)`.
- **Ordres de spline au-delà de 15** : le C ne les connaît pas. Il faut basculer **tout** le `Design` en NumPy, pas seulement la base. Sans cela, `spline_order=17` échoue avec `inconsistent run buffers`. Aucun test existant ne couvrait ce cas.
- **X creux** : une tranche de lignes d'une CSC coûte O(nnz). Convertir en CSR à la construction.
- **Facteur `by` à k niveaux** : les k termes partagent la même base. Une seule suite suffit, dont la ligne choisit le bloc de colonnes. Sans ce regroupement, un facteur à 1 000 niveaux coûte 1 000 bases. Attention au passage du niveau au bloc : les codes sont contigus, pas petits. Une table indexée par le code prend 160 Mo dès qu'on code des jours comme `20240101`.
- **`predict` et `partial_dependence` doivent passer par le même calcul** : `test_partial_dependence_on_univar_data` exige l'égalité au bit près.
- **Latence d'une seule ligne** : 0,84 ms contre 2,2 ms. Le gros du reste est la construction de T par SciPy. Voir ADR-015 si tu sers des prédictions unitaires.

### Tests

Rouge attendu : 1 erreur à la collecte, sur `ImportError: cannot import name 'Design'`. Sur l'ancien code, le test de mémoire des intervalles échoue aussi : 77 Mo pour 15 permis.

```bash
uv run --no-sync pytest origam/tests/test_design.py -q
uv run --no-sync pytest origam/tests/test_partial_dependence.py origam/tests/test_x5_lpmatrix.py origam/tests/test_x7_intervals.py -q
uv run --no-sync python benchmarks/bench.py --scenario linear_8x20_n1e5 --repeats 1
```

`test_design.py` compare `Design` à la matrice du modèle sur 12 formules (ordres, périodique, `by`, facteurs, `te`, `ti`, contraintes), données hors domaine comprises.

### Critères de succès

| Critère | Seuil | Obtenu (C) | Obtenu (NumPy) |
|---|---|---|---|
| `Design` contre la matrice du modèle | ≤ 1e-10 | vert | vert |
| `predict` 1e5, contre `baf65a4` | ≥ 15 × plus rapide | × 60 | × 19 |
| `confidence_intervals` 1e5, contre `baf65a4` | ≥ 5 × plus rapide | × 28 | × 5,9 |
| pic mémoire des intervalles | ≤ 25 Mo | 17 Mo | 22 Mo |

### Variante sans code compilé

Identique. `quadform` y passe par des blocs denses de 4 096 lignes et un `einsum` ; `matvec` par une indexation par colonne.

### En parallèle

**Peut** avancer en même temps que l'ADR-013. **Ne peut pas** être découpée entre deux personnes : `terms.py` et `_design.py` se répondent ligne à ligne.

### Alternatives rejetées

- **Garder la matrice creuse et remplacer seulement le produit dense** : règle la mémoire, pas le temps.
- **Mettre `Design` en cache sur le modèle ajusté** : retient X en mémoire et complique `save()`.

### Retour arrière

`lpmatrix(X) @ coef_` reste disponible et passe par l'ancien chemin : c'est aussi le meilleur moyen de vérifier une prédiction suspecte.

## ADR-008 — PIRLS sur `Design`

| | |
|---|---|
| **Statut** | proposé |
| **Branche** | `perf/pirls-design` |
| **Dépend de** | [ADR-007](#adr-007--design-et-son-premier-client--la-prédiction) |
| **Débloque** | ADR-009, ADR-012, ADR-014 |
| **Fichiers** | `origam/_design.py`, `origam/origam.py`, `origam/tests/test_design.py`, `origam/tests/test_gridsearch_reuse.py`, `origam/tests/test_pirls_design.py`, `origam/tests/test_review_fixes_m3.py` |
| **Taille** | +299 / −294 lignes, tests compris |
| **Patch complet** | [Annexe P-008](#annexe-p-008--pirls-sur-design) |

C'est l'étape qui rapporte le plus, et la plus délicate.

### Contexte

À chaque itération, `_pirls` refait trois choses coûteuses (`origam.py:1512-1571`) : une copie masquée de la matrice, le produit creux `mm.T @ diags(w2) @ mm`, et `mm.T @ (w2 * z)`. Pour un modèle gaussien, W ne change jamais : le produit est refait pour rien.

Il existe en plus une seconde implémentation, `_pirls_chunked` (`1596-1749`) et `_initial_estimate_chunked` (`1751-1793`) : 198 lignes qui divergent déjà de la première (pas de callbacks, autre départ, autre comportement en cas d'échec).

### Décision

1. `GAM._design(X, chunk_size)` devient **le** point de construction. `chunk_size` choisit seulement entre stocker la base et la réévaluer.
2. `Design` gagne `gram(w2, wz)`, `rmatvec(x)`, `dense_blocks(sw)` et le stockage.
3. `_pirls` travaille sur `Design`. X'WX n'est refait que si `w2` a changé.
4. Suppression des deux méthodes « chunked ».

### Lignes à modifier

| Ligne | Changement |
|---|---|
| `origam.py:1262-1265` | départ : `modelmat.gram(np.ones(n), y_)` |
| `origam.py:1479-1482` | un seul chemin, avec ou sans `chunk_size` |
| `origam.py:1507-1508` | pénalité dense calculée une fois |
| `origam.py:1520-1536` | `lp0 = design.dot(coef)`, masque appliqué seulement s'il exclut quelque chose |
| `origam.py:1544-1558` | `w2` et `wz` de longueur n, `design.gram`, repli dense |
| `origam.py:1572-1589` | statistiques depuis R (QR conservé à cette étape) |
| `origam.py:1596-1793` | **supprimer** |
| `origam.py:2003-2014` | docstring de `chunk_size` : elle décrivait les divergences |
| `origam.py:2445-2446` | `N = modelmat.gram(weights)[0] if gram is None else gram` |
| `origam.py:3546-3549` | le gridsearch partage un `Design` |
| `test_gridsearch_reuse.py:20, 37, 91`, `test_review_fixes_m3.py:45` | les espions visent `_design` au lieu de `_modelmat` |

Sur les quatre tests modifiés : l'intention (« la matrice est construite une seule fois ») et les nombres attendus ne changent pas, seulement le nom de la méthode espionnée. Le dire dans le message de commit, comme le demande AGENTS.md.

### Lignes à problème

1. **Lignes masquées.** `w` et `z` peuvent y valoir NaN ou inf. Il faut `w2 = 0` **et** `wz = 0`, écrits explicitement. Sinon `0 * inf` empoisonne X'Wz. Le piège est que le résultat reste juste : `solve_normal_equations` renvoie None et le repli dense prend la main, lentement et avec n × m en mémoire. `test_masked_rows_contribute_exact_zeros` passe donc par `chunk_size`, qui n'a pas de repli.
2. **Colonnes nulles.** Avec une variable à 8 valeurs distinctes et 25 splines, certaines fonctions de base ne voient aucune donnée, d'autres voient la même unique valeur que le pivot : la contrainte les annule. Sur la diagonale de `T'(B'WB)T`, cela donne ±2e-14 au lieu de 0. `sqrt` rend NaN, ou bien `_term_confound_bases` prend ce bruit pour une colonne. `gram()` les remet à zéro exactement : `diag ≤ m · eps · size`, où `size` majore la norme de la colonne avant annulation. Mon premier test ratait ce cas ; ce sont les mutations qui l'ont montré.
3. **`ExpectileGAM` et le REML.** Le REML utilise `X' diag(weights) X`. Pour un gaussien c'est la même matrice que celle de PIRLS ; pour `ExpectileGAM`, non, alors qu'il passe le même filtre. D'où `same = np.allclose(w2, weights, rtol=1e-12)`.
4. **Poids en float32** (`2045`). À cause d'eux, `w2` et `weights` diffèrent de 6e-8 et le test précédent échoue : un produit de plus, sans conséquence sur le résultat.
5. **`vars()` dans les callbacks** (`1539`, `1566`). Les noms conservés : `y, lp0, lp, mu, W, mask, P, S, E, C, n, m, X, Y, weights, modelmat, offset, diff, coef_new, z, rhs, solved`. Les noms qui disparaissent : `mm`, `N_sparse`, `A`. À écrire dans le CHANGELOG.
6. **`y = deepcopy(Y)`** devient `Y.copy()`, pas `Y` : un callback a le droit de la modifier.
7. **`origam.origam.solve_normal_equations`** doit rester un nom de ce module : `test_sparse_core.py:146` et `216` le remplacent.
8. **Repli en mode `chunk_size`** : lever l'erreur d'origine. Le repli dense allouerait justement ce que l'utilisateur cherche à éviter.
9. **macOS** : garder **un seul** QR par `fit` quand la base est stockée. Le commentaire `1326-1335` documente un plantage d'Accelerate sur les QR répétés.

### Tests

Rouge attendu : 34 échecs, 25 verts.

```bash
uv run --no-sync pytest origam/tests/test_pirls_design.py origam/tests/test_design.py -q
uv run --no-sync pytest origam/tests/test_golden_outputs.py origam/tests/test_x13_bam.py origam/tests/test_sparse_X_279.py -q
uv run --no-sync pytest origam/tests/test_sparse_core.py -q
uv run --no-sync pytest origam/tests/test_perf_m3.py -q
```

### Critères de succès

| Critère | Seuil | Obtenu (C) | Obtenu (NumPy) |
|---|---|---|---|
| 17 références | vertes sans réenregistrement | oui | oui |
| oracle | 0 failure | 0 | 0 |
| produits X'WX par `fit` gaussien | 1 | 1 | 1 |
| fit linéaire 1e5, contre l'étape précédente | ≥ 3 × | × 4,4 | × 3,2 |
| fit Poisson 1e5, contre l'étape précédente | ≥ 4 × | × 8,6 | × 4,4 |
| `chunk_size=37` contre None | coefficients à 1e-8 | oui | oui |
| pic mémoire, fit linéaire 1e5 | ≤ 700 Mo | 659 Mo | 659 Mo |
| taille d'`origam.py` | en baisse | +97 / −274 lignes | |

Le pic mémoire **monte** de 10 % à cette étape (598 Mo avant) : la base stockée et le QR dense coexistent. C'est provisoire, l'ADR-009 le ramène à 49 Mo. Ne pas publier de release entre les deux si la mémoire compte.

### Variante sans code compilé

Même code. L'essentiel du gain vient de « ne pas refaire » et de « dense par blocs » : × 3,2 en NumPy pour un modèle gaussien.

### En parallèle

**Seule sur `_pirls`.** Pendant ce temps, quelqu'un d'autre peut faire l'ADR-013. Les ADR-004 et 005 peuvent être fusionnées avant ou après : je l'ai vérifié, sans conflit.

### Alternatives rejetées

- **Garder `_pirls_chunked` à côté** : deux solveurs à maintenir, déjà divergents.
- **Former X'WX par différence quand W change peu** : une source d'erreur accumulée, pour un gain que le C rend inutile.

### Retour arrière

C'est la seule étape où un retour arrière coûte : les ADR-009 à 012 et 014 en dépendent. Si tu veux du recul, publie une release **avant** elle (001 à 007), puis enchaîne 008 et 009.

## ADR-009 — Les statistiques sans QR de la matrice complète

| | |
|---|---|
| **Statut** | proposé |
| **Branche** | `perf/r-factor` |
| **Dépend de** | [ADR-008](#adr-008--pirls-sur-design), [ADR-004](#adr-004--corriger-les-bases-de-confusion-et-les-p-values) |
| **Débloque** | ADR-010 |
| **Fichiers** | `origam/_design.py`, `origam/origam.py`, `origam/sparse_core.py`, `origam/tests/test_design.py`, `origam/tests/test_pirls_design.py` |
| **Taille** | +108 / −13 lignes, tests compris |
| **Patch complet** | [Annexe P-009](#annexe-p-009--facteur-r-sans-qr) |

### Contexte

La covariance passe par un QR dense de la matrice pondérée (`origam.py:1325` et `1336`) : 600 Mo de pic et environ une seconde pour n = 1e5. Une note du dépôt (`sparse_core.py:16-28`, « F1 ») explique pourquoi elle ne passe pas par N = X'W²X : former N perd la moitié des chiffres, et **aucun filtrage de N ne les récupère** (236 % d'erreur mesurés sur `normal_log_link`).

La note a raison, sur N seule. Mais on peut repasser une fois sur les données.

### Décision

`Design.r_factor(w2, N)` rend R tel que `R'R = X'W²X`, avec la précision d'un QR, en trois niveaux :

1. **Équilibrer** les colonnes, tenter Cholesky, estimer le conditionnement (`dpocon`). S'il est inférieur à 1e6, l'erreur est sous 1e-10 : terminé.
2. **Sinon, un second passage** (CholeskyQR2). N sert seulement de préconditionneur : ses vecteurs propres V₁ (bien déterminés) et V₀ (confusions) donnent une matrice `X [V₁/σ, V₀]` presque orthogonale. On reforme **sa** matrice de Gram sur les données, qui est bien conditionnée, et on la factorise par blocs.
3. **Sinon, None** : l'appelant fait le QR d'aujourd'hui. Cas n < m, ou directions faibles inclassables.

Sur 289 modèles aléatoires : 168 s'arrêtent au niveau 1, 120 au niveau 2, 1 seul demande le QR.

Cette ADR **remplace** la conclusion de la note F1. Le module `sparse_core.py` est mis à jour en conséquence.

### Lignes à modifier

| Ligne | Changement |
|---|---|
| `_design.py` (après `gram`) | méthode `r_factor`, 55 lignes |
| `origam.py:1572-1580` | `R = design.r_factor(w2, N)`, QR si None |
| `sparse_core.py:24-28` | nouvelle conclusion de la note F1 |

### Lignes à problème

- **Ne pas jeter V₀.** Ma première version supprimait simplement les directions faibles. Résultat : `se` à 1e-6 près contre une référence à 160 bits, là où le code actuel fait 1e-8. Le bloc R₀₀ est nécessaire. Avec lui : 4e-9 à 4e-8.
- **Seuil de V₀ : 1e-10 sur N**, soit 1e-5 sur les valeurs singulières de X. Plus bas, le bruit de N contamine V₁ ; plus haut, le bloc faible grossit pour rien.
- **`np.trace(S) > (m · eps)² · n`** : sous ce niveau, ce que V₀ ajoute n'est que du bruit de produit, et R₀₀ doit valoir **zéro**, pas 1e-17.
- **Équilibrer avant tout.** Sans cela, le conditionnement dépend des unités des variables : un revenu en euros à côté d'une proportion suffit à déclencher le second passage.
- **Le signe et l'ordre des lignes de R sont arbitraires.** Seuls `R'R`, ses valeurs singulières et V comptent. Ne jamais comparer deux R élément par élément.
- **macOS, ta machine d'après le README : je n'ai pas pu la tester.** Cette étape supprime le grand QR de chaque `fit`. Il en reste un petit (2m × m) par jeu de statistiques, et plus aucun par candidat de gridsearch après l'ADR-010. Le repli garde un seul bloc quand la base est stockée. Lancer `test_gridsearch_memory.py` en premier : c'est lui qui avait révélé le plantage d'Accelerate.
- **`_legacy_stats`** n'a plus d'appelant hors des tests. À garder tant que `test_sparse_core.py:154` la vise ; la supprimer est ta décision.

### Tests

Rouge attendu : 6 échecs, 50 verts. Le plus parlant : `test_statistics_never_factor_the_n_rows`.

```bash
uv run --no-sync pytest origam/tests/test_design.py -q -k r_factor
uv run --no-sync pytest origam/tests/test_pirls_design.py origam/tests/test_golden_outputs.py -q
uv run --no-sync pytest origam/tests/test_perf_m3.py -q
```

`test_r_factor_is_as_accurate_as_a_qr` rapproche deux variables de 1,0 à 0, donc de l'indépendance à la confusion exacte, et compare les valeurs singulières à celles d'un vrai QR.

### Critères de succès

| Critère | Seuil | Obtenu |
|---|---|---|
| valeurs singulières contre QR | ≤ 1e-13 relatif | ≤ 4,4e-14 |
| `se` contre 160 bits, 5 modèles difficiles | ≤ 1e-7 | 4e-9 à 4e-8 |
| 17 références, `normal_log_link` compris | vertes | vertes, sans aucun repli |
| QR sur n lignes | 0 sur les modèles ordinaires | 0 |
| pic mémoire, fit linéaire 1e5 | ≤ 60 Mo | 49 Mo (avant : 659 Mo) |
| fit linéaire 1e5, contre l'étape précédente | ≥ 2 × | × 10 en C, × 4,9 en NumPy |

### Variante sans code compilé

Même code : LAPACK fait le travail en m³, `scatter` et BLAS celui en n.

### En parallèle

**Peut** avancer en même temps que l'ADR-012 : l'une ajoute une méthode, l'autre modifie les boucles existantes. **Doit** attendre les ADR-004 et 005, sinon l'oracle mélange deux causes.

### Alternatives rejetées

- **Filtrer N** : essayé trois fois dans le dépôt, trois échecs documentés.
- **TSQR par blocs** : précis, mais plante Accelerate sur macOS, et 5 à 10 fois plus lent.
- **Double-double sur N** : précis, mais demanderait un noyau C obligatoire.

## ADR-010 — Un gridsearch qui ne refait rien

| | |
|---|---|
| **Statut** | proposé |
| **Branche** | `perf/gridsearch-share` |
| **Dépend de** | [ADR-009](#adr-009--les-statistiques-sans-qr-de-la-matrice-complète), [ADR-005](#adr-005--des-statistiques-calculées-une-fois-et-insensibles-à-larrondi) |
| **Débloque** | ADR-011 |
| **Fichiers** | `origam/_design.py`, `origam/origam.py`, `origam/tests/test_shared_design.py` ; hors annexe : `origam/terms.py`, `benchmarks/differential.py` (isolation de l'oracle) |
| **Taille** | +239 / −41 lignes, tests compris |
| **Patch complet** | [Annexe P-010](#annexe-p-010--gridsearch-partagé) |

### Contexte

Chaque candidat recopie le modèle, recompile ses termes, refait X'WX, factorise, puis calcule covariance, p-values, REML et pseudo-R². Un seul candidat sera gardé.

Pour un modèle gaussien, ni X'WX ni R ne dépendent de λ.

### Décision

1. **Partager** : `gram_cached` et `r_factor_cached` retiennent le dernier produit. Tant que `w2` est identique, N et R servent à tous les candidats.
2. **Ne calculer que le score** : `_score_only` arrête un candidat après edof, échelle et GCV/UBRE (plus AIC si demandé). Le gagnant complète ses statistiques à la fin, depuis `_final_state`.
3. **Ne plus recompiler** : les candidats partent d'une sonde déjà compilée sur X.
4. **En parallèle** (`n_jobs`) : les workers ne renvoient plus le `Design`, et tous partent des coefficients du premier candidat.

### Lignes à modifier

| Ligne | Changement |
|---|---|
| `origam.py:306-331` | le worker retire `design` de `_final_state` : 41 Mo → 3,7 Mo par candidat |
| `origam.py:623`, `668` | paramètre `compile=True` |
| `origam.py:1572-1593` | `_final_state`, `_final_r`, `_estimate_score`, `_estimate_statistics` |
| `origam.py:2054` | `compile=_modelmat is None` |
| `origam.py:3542-3549` | `base = probe`, `probe._score_only = objective` |
| `origam.py:3561-3580` | premier candidat dans le parent, puis les workers |
| `origam.py:3586` | `deepcopy(base)` au lieu de `deepcopy(self)` |
| `origam.py:3632` | statistiques complètes du seul gagnant |
| `origam.py:4565`, avant `5374` | `TGAM` et `ZeroInflatedPoissonGAM` refusent le mode score |

### Lignes à problème

- **`return_scores=True`** rend tous les modèles à l'utilisateur : ils doivent être complets. Le mode score est alors coupé.
- **`TGAM` et le Poisson à excès de zéros** retouchent `statistics_` après `fit()`. Le mode score les fausserait : `_score_only_supported = False`.
- **`_last` se lit en une fois.** Avec un backend à threads, un autre candidat peut le remplacer entre deux lectures, et on attribuerait à N le facteur R d'un voisin. D'où la variable locale `last`.
- **`_last[1] is not N`** : comparaison d'identité, pas de valeurs. Elle dit si ce N est bien celui du cache.
- **Un échec tardif** : si les statistiques du gagnant échouent (R non fini), l'erreur remonte au lieu de passer au candidat suivant. Cas théorique : X et y sont déjà validés.
- **Le résultat parallèle change au niveau de `tol`**, puisque le point de départ change. Il reste déterministe, et indépendant de l'ordre des workers. Le partage du point de départ vaut aussi en séquentiel : le signe des coefficients quasi nuls (dominés par la pénalité) se fixe au premier candidat, ce qui déplace prédictions et IC de ~4-5e-4 relatif — même classe, entrées de tolérance `search:predict`/`search:predict_out`/`search:ci` à 2e-3 dans le differential (gagnant, score et magnitudes inchangés).
- **Le `Q` des `ti()` est gelé par le cache** : son invariance à λ doit être numérique, pas seulement mathématique — la pénalité est normalisée avant `eigh` (base arbitraire au sein d'un cluster d'valeurs propres dégénérées). Test de régression : `test_range_q_does_not_depend_on_which_lambda_ran_first`.

### Tests

Rouge attendu : 7 échecs, 2 verts. Les tests déjà verts sont des garde-fous.

```bash
uv run --no-sync pytest origam/tests/test_shared_design.py origam/tests/test_gridsearch.py -q
uv run --no-sync pytest origam/tests/test_gridsearch_parallel.py origam/tests/test_gridsearch_reuse.py -q
uv run --no-sync pytest origam/tests/test_gridsearch_memory.py -q    # seul, machine au repos
```

### Critères de succès

| Critère | Seuil | Obtenu |
|---|---|---|
| gridsearch gaussien, 4 λ : `gram`, `r_factor`, p-values | 1 appel chacun | 1, 1, 1 |
| gagnant contre un `fit` direct au même λ | 17 statistiques égales | égales |
| gridsearch 7 λ, linéaire 1e5, contre l'étape précédente | ≥ 1,5 × | × 2,0 en C, × 2,0 en NumPy |
| réponse d'un worker | ≤ 5 Mo pour n = 1e5 | 3,7 Mo |
| gridsearch Poisson, 24 λ, `n_jobs=2` | pas plus lent que `n_jobs=1` | 2,2 s contre 2,4 s (avant : 4,2 s contre 3,3 s) |

### Variante sans code compilé

Même code.

### En parallèle (exécution)

- Avec un modèle gaussien, `n_jobs=1` suffit : le démarrage des processus coûte plus que le calcul.
- Avec le noyau C, `joblib.parallel_backend("threading")` est maintenant le meilleur choix : le C relâche le GIL et le `Design` est partagé sans copie. Sur 24 λ et 2 cœurs, 0,87 s contre 1,04 s en séquentiel (linéaire), 1,9 à 2,1 s contre 2,4 s (Poisson).
- Ne pas cumuler `n_jobs=8` et `ORIGAM_NUM_THREADS=8`. Les workers joblib posent `OMP_NUM_THREADS`, que l'ADR-012 respecte.

### En parallèle (développement)

**Seule.** Elle dépend des ADR-005 et 009 et réécrit la fin de `_pirls`.

### Alternatives rejetées

- **Un vrai cache LRU de produits** : seul le dernier sert.
- **Refaire un `fit` complet du gagnant** : plus simple, mais le résultat dépendrait du départ, donc différerait du candidat noté.

## ADR-011 — Les boucles externes partagent leur matrice

| | |
|---|---|
| **Statut** | proposé |
| **Branche** | `perf/shared-refits` |
| **Dépend de** | [ADR-010](#adr-010--un-gridsearch-qui-ne-refait-rien) |
| **Débloque** | rien |
| **Fichiers** | `origam/origam.py`, `origam/tests/test_shared_design.py` |
| **Taille** | +152 / −72 lignes, tests compris |
| **Patch complet** | [Annexe P-011](#annexe-p-011--boucles-externes) |

### Contexte

Quatre méthodes rappellent `fit()` en boucle sur le même X, et refont tout à chaque tour : base, contrainte, covariance, p-values.

| Boucle | Tours | Ligne |
|---|---|---|
| `fit_fs` (lissage automatique) | jusqu'à 30 | `origam.py:1027-1106` |
| `TGAM.fit` (échelle robuste) | jusqu'à 10 | `origam.py:4622` |
| `ZeroInflatedPoissonGAM.fit` (EM) | jusqu'à 50 | `origam.py:5480` |
| `ExpectileGAM.fit_quantile` (bissection) | jusqu'à 20 | `origam.py:6214` |

### Décision

Un gestionnaire de contexte, `GAM._refits(X)` : il compile et évalue la base une fois, met le modèle en mode score, puis calcule les statistiques complètes à la sortie.

```python
with self._refits(X, _modelmat) as design:
    for _ in range(10):
        super().fit(X, y, weights=weights, _modelmat=design)
        ...
```

Pour `fit_fs`, X'WX ne dépend pas de λ : il est formé une fois, hors de la boucle.

### Lignes à modifier

| Ligne | Changement |
|---|---|
| après `origam.py:1593` | `_refits`, 20 lignes |
| `origam.py:1027-1038` | corps déplacé tel quel dans `_fellner_schall` ; N formée une fois |
| `origam.py:1098`, `1102` | `_modelmat=design` |
| `origam.py:4620-4631` | boucle de `TGAM` |
| `origam.py:5466-5495` | boucle EM |
| `origam.py:6210-6229` | bissection |
| `origam.py:2211` | paramètre `estimate_scale` |

### Lignes à problème

- **`TDist.phi` n'est pas idempotente** (`distributions.py:862`). Elle fait **un pas** de l'algorithme de Lange et al. à partir de l'échelle courante. L'appeler pour le score puis pour les statistiques fait deux pas : l'échelle bouge de 4e-5. D'où `estimate_scale="scale" not in self.statistics_`. Aucun test existant ne le voyait.
- **`try / finally` obligatoire** dans `_refits`. Une exception dans la boucle laisserait `_score_only` sur l'instance, et tous les `fit` suivants rendraient un modèle sans p-values ni covariance.
- **`fit_quantile` calcule son premier ratio avant de recompiler.** Si le modèle a été ajusté sur un autre X, recompiler d'abord changerait les nœuds sous les anciens coefficients.
- **Le Poisson à excès de zéros corrige ses statistiques après l'EM** (`5496` et suivantes) : ces lignes doivent rester **après** la sortie du `with`.
- **`fit_fs` : déplacer le corps, ne pas l'indenter.** Sortir la boucle dans `_fellner_schall` garde un diff de 10 lignes au lieu de 80.
- **Dernière itération de `fit_quantile`** : l'ancien code comparait l'avertissement final à l'avant-dernier ratio. Le nouveau utilise le dernier.

### Tests

Rouge attendu : 4 échecs, 11 verts, par exemple « 7 matrices construites au lieu de 2 ».

```bash
uv run --no-sync pytest origam/tests/test_shared_design.py -q
uv run --no-sync pytest origam/tests/test_x3_reml.py origam/tests/test_x9_tdist.py origam/tests/test_x11_zi.py origam/tests/test_x15_select.py -q
```

### Critères de succès

| Opération | Avant | Seuil | Après (C) | Après (NumPy) |
|---|---|---|---|---|
| `fit_fs`, n = 1e5 | 25,1 s | ≤ 1 s | 0,26 s | 0,73 s |
| `TGAM`, n = 2e4 | 8,71 s | ≤ 1,5 s | 0,41 s | 0,94 s |
| Poisson à excès de zéros, n = 2e4 | 31,1 s | ≤ 5 s | 1,33 s | 3,12 s |
| `fit_quantile`, n = 2e4 | 15,8 s | ≤ 2 s | 0,37 s | 1,10 s |

Et : une matrice et un jeu de statistiques par appel ; mêmes λ et mêmes coefficients que l'ancien code à 1e-12 près ; échelle de `TGAM` à 1e-9.

### Variante sans code compilé

Même code. L'EM du Poisson à excès de zéros a jusqu'à 50 tours de PIRLS non gaussien : c'est l'un des cas où le C compte le plus.

### En parallèle

**Peut** être partagée en deux si l'on y tient (`fit_fs` d'un côté, les trois autres de l'autre) une fois `_refits` fusionné. Le gain de temps est faible : les quatre boucles suivent le même patron.

### Alternatives rejetées

- **Partager aussi dans `sample()`** (bootstrap, `origam.py:3868`) : après l'ADR-010, il ne reste que deux évaluations de base par tirage. Pas rentable.

## ADR-012 — Le parallélisme à l'exécution

| | |
|---|---|
| **Statut** | proposé |
| **Branche** | `perf/threads` |
| **Dépend de** | [ADR-008](#adr-008--pirls-sur-design) |
| **Débloque** | rien |
| **Fichiers** | `origam/_design.py`, `origam/tests/test_design.py` |
| **Taille** | +108 / −13 lignes, tests compris |
| **Patch complet** | [Annexe P-012](#annexe-p-012--threads) |

### Contexte

Les noyaux relâchent le GIL. Couper les lignes en tranches et les donner à des threads Python est donc direct. La question n'est pas « comment », mais **où** et **à quel prix** : une somme flottante change avec l'ordre des additions.

### Décision

1. **Des groupes de lignes fixes**, qui ne dépendent que de n : au plus 8, d'au moins 10 000 lignes. Chaque groupe a son accumulateur, et les accumulateurs s'additionnent toujours dans le même ordre. **Le résultat est identique au bit près avec 1, 2 ou 8 threads.**
2. **`ThreadPoolExecutor`** de la bibliothèque standard.
3. **Désactivé par défaut.** `ORIGAM_NUM_THREADS`, sinon `OMP_NUM_THREADS`, sinon 1.

### Ce qui peut, doit et ne doit pas tourner en parallèle

| Calcul | Verdict | Raison |
|---|---|---|
| évaluer la base (`_fill`) | **oui** | lignes indépendantes, le plus gros morceau après `gram` |
| `gram` | **oui**, un accumulateur par groupe | jamais deux threads sur la même matrice N |
| `dot`, `quadform` | **oui** | chaque thread écrit sa tranche |
| `rmatvec` | **oui** | accumulateurs de taille M, négligeables |
| second passage de `r_factor` | non | déjà dans BLAS |
| `eigh`, SVD, Cholesky (m × m) | non | LAPACK s'en charge ; 5 ms pour m = 150 |
| lien, variance, déviance | pas encore | NumPy garde le GIL sur les petites opérations ; premier poste restant à 2 threads |
| candidats du gridsearch | oui, par `n_jobs` | pour les GLM surtout ; voir ADR-010 |
| tours de PIRLS, tours d'EM, chaîne des démarrages à chaud | **jamais** | chaque tour dépend du précédent |

### Mesures

| | 1 thread | 2 threads |
|---|---|---|
| `fit` linéaire 1e5, C | 0,11 s | 95 ms |
| `fit` Poisson 1e5, C | 0,34 s | 0,25 s |
| `fit` Poisson 1e5, NumPy | 1,18 s | 0,88 s |
| intervalles 1e5, C | 47 ms | 29 ms |
| `fit` linéaire 1e6, C | 0,83 s | 0,69 s |
| `fit` Poisson 1e6, C | 3,50 s | 2,43 s |

Machine à 2 cœurs. **Je n'ai rien mesuré au-delà** ; à refaire sur ta machine avant d'annoncer un chiffre.

### Lignes à problème

- **Un accumulateur M × M par groupe** : pour un tenseur à 5 000 colonnes, 8 × 200 Mo. `ACCUMULATORS = 64 Mo` réduit le nombre de groupes. Il dépend de M, pas des threads : le déterminisme tient.
- **Threads × threads.** `ORIGAM_NUM_THREADS=8` avec `n_jobs=8` et OpenBLAS à 8 threads, c'est 512 threads. joblib pose `OMP_NUM_THREADS` dans ses workers ; c'est pour cela que `n_threads()` le lit. OpenBLAS seul fait déjà perdre du temps : à 2 threads, un `fit` linéaire passe de 0,11 à 0,15 s.
- **Le déterminisme s'arrête à BLAS.** Changer `OPENBLAS_NUM_THREADS` peut changer le dernier bit de la covariance. Le test fixe donc nos threads, pas ceux de BLAS.
- **En dessous de 20 000 lignes**, un seul groupe : créer les threads coûterait plus que le calcul.
- **Python sans GIL** : la suite passe sur 3.14t avec 2 threads.
- **Durcissements de la revue sécurité, hors annexe** : `n_threads()` exige des chiffres ASCII (`isdigit()` accepte « 2³ », que `int()` rejette — le fit plantait au lieu du repli à 1), et `_map` plafonne le pool à 64 workers (le nombre de groupes de `gram` = `ACCUMULATORS // 8M²` dépasse 8 pour M < 1024 ; un `OMP_NUM_THREADS` hostile engendrait O(n/10 000) threads). Épinglés par deux tests, écrits avant leurs correctifs.
- **Le commentaire de contrat des noyaux** (`_kernels.c`) dit désormais « plages [a, b) disjointes » au lieu de « jamais de partage de tampon » : le chemin stocké partage volontairement `out`. Commentaire seul ; reconstruction et tests noyaux refaits (`ORIGAM_REQUIRE_NATIVE=1`, 36 verts).

### Tests

Rouge attendu : 2 échecs, 49 verts, faute de `n_threads` et `_map`. Le test d'égalité au bit près sert ensuite de garde-fou.

```bash
uv run --no-sync pytest origam/tests/test_design.py -q -k "threads or thread_count or accumulators"
ORIGAM_NUM_THREADS=2 uv run --no-sync pytest origam/tests -q --ignore=origam/tests/test_benchmarks.py
```

### Critères de succès

| Critère | Seuil | Obtenu |
|---|---|---|
| N, X'Wz, X'x, Xβ, diag(XCX') à 1, 2 et 4 threads | `np.array_equal` | égaux |
| suite avec 2 threads | verte | verte |
| 1 thread, contre l'étape précédente | ≤ 1,05 × | 1,00 × (Poisson) |
| 2 threads, fit Poisson 1e5 | ≥ 1,2 × | × 1,3 |
| 2 threads, fit Poisson 1e6 | ≥ 1,3 × | × 1,4 |

### Variante sans code compilé

Le même code gagne moins : les noyaux NumPy ne relâchent le GIL que par morceaux (1,3 × en Poisson à 2 threads).

### En parallèle

**Peut** avancer en même temps que l'ADR-009, dès l'ADR-008 fusionnée. Les deux touchent les mêmes fichiers, mais se fusionnent sans conflit.

### Alternatives rejetées

- **OpenMP dans le C** : `libomp` n'est pas livrée avec le compilateur d'Apple, il faudrait l'embarquer dans les wheels, et deux bibliothèques OpenMP dans un même processus (la nôtre et celle de scikit-learn ou MKL) est une source connue de blocages.
- **`n_jobs` en paramètre de `fit`** : un réglage de machine n'a pas sa place dans les paramètres d'un modèle scikit-learn.
- **Activé par défaut** : prendrait tous les cœurs d'un pod Kubernetes qui n'en a réservé qu'un.

## ADR-013 — Construire, tester et publier les wheels

| | |
|---|---|
| **Statut** | proposé |
| **Branche** | `ci/wheels` |
| **Dépend de** | [ADR-003](#adr-003--le-noyau-c) |
| **Débloque** | rien |
| **Fichiers** | `.github/workflows/ci.yml`, `.github/workflows/pypi.yml`, `pyproject.toml`, `setup.py` |
| **Taille** | +120 / −63 lignes, tests compris |
| **Patch complet** | [Annexe P-013](#annexe-p-013--wheels-et-ci) |

### Contexte

Trois choses cassent dès qu'une extension C existe :

1. `pypi.yml:33` construit un wheel `linux_x86_64`, que PyPI refuse (il faut `manylinux`).
2. `pypi.yml:74` et `78` cherchent un wheel `none-any`, qui n'existe plus.
3. `pypi.yml:85` lance `python -m pytest` **à la racine du dépôt** : Python importe `./origam`, pas le wheel. Aujourd'hui, ce job ne teste donc pas ce qu'il publie. Avec le C, il testerait les noyaux NumPy et resterait vert.

### Décision

- **`cibuildwheel`**, configuré dans `pyproject.toml` : un wheel `cp311-abi3` par plateforme, plus un wheel pour Python 3.14 sans GIL. Chaque wheel est testé une fois installé, hors du dépôt.
- **Un wheel pur** (`ORIGAM_PURE_PYTHON=1`) pour toutes les autres plateformes. pip préfère toujours le wheel binaire quand il existe.
- **Deux jobs de plus en CI** : « sans compilateur », et « ASan + UBSan ».
- **`ORIGAM_REQUIRE_NATIVE=1`** dans la matrice existante : une compilation ratée devient une erreur sur les 15 combinaisons.

### Lignes à modifier

| Fichier | Changement |
|---|---|
| `.github/workflows/pypi.yml` | réécrit : `binary_wheels`, `portable`, `test_wheels`, `deploy` |
| `.github/workflows/ci.yml:127-129` | variable `ORIGAM_REQUIRE_NATIVE`, puis deux jobs |
| `pyproject.toml` | section `[tool.cibuildwheel]` |
| `setup.py` | variable `ORIGAM_PURE_PYTHON` |

### Lignes à problème

- **Un wheel sans extension garde son étiquette native.** Avec `CC` cassé, `uv build` produit un `cp311-abi3-linux_x86_64.whl` **sans** le `.so` dedans, à cause d'`optional=True`. Il faut vérifier le contenu, pas le nom. C'est la première ligne de `test-command`.
- **`test-requires` doit contenir pandas** : `conftest.py` charge les jeux de données, même pour tester les noyaux.
- **Les références ne sont pas dans le wheel** (`package-data` ne liste que csv et txt) : 10 tests, dont ceux de `test_golden_outputs.py`, ne tournent que depuis le dépôt. D'où la liste courte de fichiers dans `test-command`.
- **ASan et pytest** : sans `-s`, le rapport disparaît avec le processus et le job échoue sans un mot.
- **`codecov-action@v3`** (`ci.yml:112`) est signalé comme trop ancien par actionlint. Existant, à traiter à part.

### Tests

```bash
uvx --from actionlint-py actionlint .github/workflows/pypi.yml        # rien à signaler
uvx cibuildwheel --platform linux --archs x86_64 --print-build-identifiers
ORIGAM_PURE_PYTHON=1 uv build --wheel -o /tmp/pure .                   # py3-none-any
uv build --wheel && uvx abi3audit --strict dist/origam-*-abi3-*.whl

# dans un clone neuf : un ancien .so fausserait le résultat
uv venv && CC=/nonexistent uv pip install -e ".[dev]"
uv run --no-sync python -c "from origam import _design as d; assert d._kernels is None"
```

Puis `workflow_dispatch` sur `pypi.yml` : tout sauf l'envoi à PyPI.

### Critères de succès

| Critère | Seuil | Obtenu ici |
|---|---|---|
| `actionlint` sur `pypi.yml` | 0 alerte | 0 |
| job « sans compilateur », rejoué en local | suite verte | 577 verts, 2 ignorés |
| job « ASan + UBSan », rejoué en local | 0 erreur | 94 verts |
| pip choisit le wheel binaire quand les deux sont présents | oui | oui |
| wheel Linux | manylinux | compatible `manylinux_2_5` selon auditwheel |
| wheels macOS et Windows | construits et testés | **non testé : à voir sur GitHub Actions** |

### Variante sans code compilé

Si tu ne fais pas l'ADR-003, tu n'as pas besoin de celle-ci. Corrige quand même `pypi.yml:85`, qui ne teste pas le wheel publié.

### En parallèle

**Doit** avancer avec l'ADR-003. **Peut** être faite par quelqu'un qui ne touche pas au Python. **Bloque** la prochaine publication sur PyPI, rien d'autre.

### Alternatives rejetées

- **Un wheel par version de Python** : 5 fois plus de builds, pour aucun gain mesurable.
- **Ne publier que le sdist** : chaque utilisateur compile, et ceux qui n'ont pas de compilateur perdent le C sans le savoir.

## ADR-014 — Démarrer PIRLS depuis les données (à arbitrer)

| | |
|---|---|
| **Statut** | à arbitrer |
| **Branche** | `perf/glm-start` |
| **Dépend de** | [ADR-008](#adr-008--pirls-sur-design) |
| **Débloque** | rien |
| **Fichiers** | `origam/distributions.py`, `origam/origam.py`, `origam/tests/test_glm_start.py` |
| **Taille** | +119 / −65 lignes, tests compris |
| **Patch complet** | [Annexe P-014](#annexe-p-014--départ-glm) |

### Contexte

Pour un GLM, origam part d'une régression **non pondérée et non pénalisée** de `g(y)` (`origam.py:1254-1265`), en déplaçant les zéros de 0,01. Sur un Poisson, `log(0,01) = -4,6` : des points très faux, avec autant de poids que les autres.

Le départ classique d'un GLM (McCullagh et Nelder, 1989, section 2.5) prend la moyenne initiale dans les données (`y + 0,1` pour un Poisson, `(y + 1/2) / 2` pour un logistique) et fait tout de suite un vrai pas de PIRLS, pondéré et pénalisé.

| n = 1e5, 8 termes | Produits X'WX avant | après |
|---|---|---|
| Poisson | 9 | 5 |
| logistique | 6 | 5 |

### Décision proposée

`Distribution.start(y)` par famille, et un premier pas de PIRLS pris à cette moyenne. Un produit X'WX est économisé d'office, plus les itérations gagnées.

### Pourquoi c'est à toi de décider

Le point fixe est le même : à `tol=1e-11`, les deux départs coïncident à 1e-12 sur les 17 scénarios, et l'oracle est d'accord sur 299 modèles sur 300. Mais à la tolérance par défaut, chacun s'arrête à une distance différente de ce point. **12 des 17 références sont à réenregistrer**, avec des écarts de 1e-8 à 6e-5.

Les références actuelles ne sont pas plus justes : elles sont elles-mêmes à 1e-6 de leur propre limite.

### Lignes à modifier

| Ligne | Changement |
|---|---|
| `distributions.py:101`, `289`, `397`, `516`, `1089` | méthode `start` |
| `origam.py:1220-1268` | `_initial_estimate` rend `(coef, mu)` |
| `origam.py:1485-1492` | variable `start` |
| `origam.py:1525-1527` | premier pas à `mu = start` |

### Lignes à problème

- **Lien identité avec un Poisson** : 8 itérations au lieu de 5. Le nouveau départ n'est pas toujours gagnant.
- **Offset démesuré** : le premier pas utilise `g(mu) - offset`. Avec des offsets d'écart-type 20, il converge encore, et plus vite que l'ancien. Mais une observation impossible (y = 2 là où l'offset impose une moyenne de `exp(-10000)`) le fait diverger, et `_pirls` n'a pas de demi-pas pour se rattraper.
- **Plusieurs points fixes** (cas 201 de l'oracle, 2 écarts) : une spline sous contrainte monotone qui double une spline libre de la même variable. Le partage entre les deux n'est pas déterminé, et le départ choisit. Les prédictions coïncident à 2e-6, pas les `se` de ces coefficients.
- **Familles maison** : sans méthode `start`, la version de base reprend le comportement actuel.

### Tests

Rouge attendu : 5 échecs, 2 verts ; les tests déjà verts vérifient que le point fixe ne bouge pas.

```bash
uv run --no-sync pytest origam/tests/test_glm_start.py -q
uv run --no-sync python -m origam.tests.golden_harness verify    # 12 DRIFT attendus
uv run --no-sync python -m origam.tests.golden_harness record    # dans un commit séparé
```

### Critères de succès

| Critère | Seuil | Obtenu |
|---|---|---|
| point fixe à `tol=1e-11` | identique à 1e-9 | 1e-12 |
| oracle | 2 écarts, tous deux sur le cas 201 | 2, avec chaque noyau |
| Poisson 4 termes : itérations | ≤ 6 | 5 (7 avant) |
| fit Poisson 1e5 | ≥ 1,3 × | × 1,5 en C, × 1,6 en NumPy |
| fit logistique 1e5 | pas plus lent | × 1,1 |

### Variante sans code compilé

Le gain y est **plus** intéressant : une itération économisée coûte cinq fois plus cher en NumPy qu'en C.

### En parallèle

**Peut** démarrer dès l'ADR-008, dans une branche à part, pendant que 009 à 013 avancent : écrite sur 008 puis fusionnée après 013, elle ne crée aucun conflit. **Ne doit pas** être mélangée à une autre PR : le réenregistrement des références masquerait toute autre différence.

## ADR-015 — La suite : proposé, pas dans les patchs

**Statut** : propositions. Rien de ceci n'est dans les annexes P-001 à P-014. Classé par intérêt.

### a. Toute la grille de λ pour le prix d'un `fit`

Quand un gridsearch gaussien fait varier **un seul λ commun à tous les termes**, une décomposition propre généralisée de (X'X, S) donne GCV et edof de chaque λ en O(m). Prototype testé sur la série finale :

| n = 1e5, 8 termes | Temps |
|---|---|
| `gridsearch`, 7 λ, après ADR-010 | 0,36 s |
| prototype, 7 λ | 58 ms |
| prototype, 1 000 λ | 66 ms, base et produit compris |

Écart de GCV avec les vrais ajustements : 1e-9.

```python
import numpy as np
import scipy as sp

from origam import LinearGAM, s


def gcv_path(gam, X, y, lams, gamma=1.4):
    """GCV and edof of a Gaussian GAM for every lam shared by all the terms.

    One generalized eigendecomposition of (X'X, S), then O(m) per lam.
    """
    gam._validate_data_dep_params(X)
    design = gam._design(X)
    N, r = design.gram(np.ones(len(y)), y)
    for term in gam.terms:
        if not term.isintercept:
            term.lam = [1.0]
    S = gam.terms.build_penalties().toarray()
    L = sp.linalg.cholesky(N + 1.5e-8 * np.eye(len(N)), lower=True)
    half = sp.linalg.solve_triangular(L, S, lower=True)
    D, U = np.linalg.eigh(sp.linalg.solve_triangular(L, half.T, lower=True))
    c = U.T @ sp.linalg.solve_triangular(L, r, lower=True)
    q = 1 / (1 + np.outer(lams, D.clip(min=0)))
    edof = q.sum(axis=1)
    rss = y @ y - 2 * (q * c**2).sum(axis=1) + (q**2 * c**2).sum(axis=1)
    return len(y) * rss / (len(y) - gamma * edof) ** 2, edof
```

À décider avant de l'intégrer : l'API (`gridsearch` le choisit tout seul, ou une méthode à part ?), et les cas exclus : contraintes, plusieurs λ, familles non gaussiennes, objectifs AIC.

### b. Poids en float64

`origam.py:2045` et six autres lignes convertissent les poids en float32. Remplacer `astype("f")` par `dtype=float` rend les ajustements pondérés justes à 1e-16 au lieu de 6e-8, et économise un produit par `fit` pondéré. Testé : la suite passe, sauf 3 références pondérées qui bougent de 9e-9 au plus. À faire dans une PR à part, avec réenregistrement.

### c. Raccourci gaussien

Avec un lien identité et des poids constants, la réponse de travail vaut toujours `y - offset`. Une seule résolution suffit, donc ni seconde itération ni second X'Wz. Gain mesuré en arrêtant PIRLS après une itération : 10 % d'un `fit` (102 → 92 ms en C, 248 → 222 ms en NumPy).

### d. Latence d'une prédiction unitaire

0,79 ms par appel, dont les trois quarts pour reconstruire T avec SciPy. Mémoriser `_run_transform()` sur le terme à la compilation l'éviterait. Utile seulement si tu sers des prédictions ligne à ligne.

### e. Tirages reproductibles dans `sample()`

`np.random.multivariate_normal` (`origam.py:3947`) passe par une SVD. Une permutation des lignes de X change la covariance de 3e-15, et les tirages d'un écart-type, parce qu'un vecteur singulier change de signe. `random_state` ne garantit donc rien d'une machine à l'autre. Un tirage par Cholesky réglerait la question.

### f. Au-delà de 10 millions de lignes

La base stockée pèse 300 octets par ligne pour 8 termes : 3 Go pour n = 1e7. `chunk_size` la réévalue à la volée au lieu de la garder, ce qui coûte 1,6 fois le temps d'un `fit` linéaire et 1,2 fois celui d'un Poisson. Aller plus loin demanderait une discrétisation à la `bam`, donc une perte de précision à documenter.

### g. Deux défauts existants, sans rapport avec la vitesse

Trouvés en vérifiant les patchs. Ils sont déjà dans `baf65a4`, et je ne les ai pas corrigés dans la série, pour garder une cause par PR. Les deux correctifs ci-dessous sont testés ensemble : suite verte sur `baf65a4` (467) et sur la série finale (593).

**`gridsearch(constraints=…)` perd des candidats en silence.** Avec `constraints=[None, "monotonic_inc"]` et 2 valeurs de λ, il rend 2 modèles au lieu de 4 : tous les candidats contraints ont échoué, sans avertissement. De même, `set_params(constraints=…)` puis un second `fit` lève `ValueError: matmul: dimension mismatch`.

Deux causes : `terms.py:1178` garde l'ancienne contrainte somme-nulle quand le terme n'y a plus droit, et `origam.py:282-295` ignore que `constraints` change la matrice du modèle.

```python
# terms.py:1178, dans SplineTerm.compile
if self._sum_to_zero_eligible():
    self._sum_to_zero_Z_ = self._build_sum_to_zero_Z(X, verbose)
elif getattr(self, "_sum_to_zero_Z_", None) is not None:
    del self._sum_to_zero_Z_  # left by an earlier, eligible compile

# origam.py:293, à ajouter à _MODEL_MAT_PARAMS
"constraints",
```

Test à écrire d'abord : avec `return_scores=True`, autant de modèles que de candidats.

**`fit_fs` dépend de l'ordre des lignes quand des termes sont confondus.** `origam.py:1046` calcule `solve(A, I)` alors que A est singulière. Sur deux des huit modèles `fit_fs` de l'oracle, la réponse change avec l'ordre des lignes. Le pire (cas 142), sur 16 permutations : GCV entre 0,70 et 0,85, un même λ tantôt à 1e-8, tantôt à 1e7, et 9 ajustements sans convergence.

Une direction nulle de A l'est aussi pour chaque pénalité : elle ne compte pas dans la trace cherchée. Une inverse généralisée suffit donc, et elle est exacte :

```python
# origam.py:1045-1049, à la place du try / except
d = np.sqrt(np.where(np.diag(A) > 0, np.diag(A), 1.0))
values, U = np.linalg.eigh(A / d / d[:, None])
kept = values > 1e-13 * values[-1]
U = U[:, kept] / d[:, None]
Ainv = (U / values[kept]) @ U.T
```

Après correctif, les 16 permutations donnent les mêmes λ, en 13 itérations. Les six modèles déjà stables ne bougent pas. Test à écrire d'abord : le cas 142 de `differential.py`, sur lignes permutées.

### h. Documentation à remettre à jour

- `README.md:98-128` : le tableau de performance, le paragraphe « 2–2.4× slower » que pyGAM et « Why is origam slower? ».
- `docs/benchmarks-baseline.md` : cité par `bench.py` et `origam.py:1333`, absent du dépôt.
- CHANGELOG : p-values corrigées (ADR-004), `se` et REML (ADR-005), callbacks remplis avec `chunk_size` et variables disparues (ADR-008).

## ADR-016 — Essayé ou étudié, puis écarté

**Statut** : rejeté. À relire avant de rouvrir l'une de ces pistes.

### Mesuré

| Piste | Mesure | Verdict |
|---|---|---|
| noyaux compilés pour AVX2 ou `-march=native`, avec aiguillage à l'exécution | aucun noyau plus rapide, `gram` 5 % plus lent | aucun gain : les accès indirects dominent |
| float32 dans les noyaux | erreurs de 1e-4 sur les coefficients | incompatible avec les références |
| discrétisation à 256 classes | × 4, mais 8e-4 d'erreur sur les prédictions | pas par défaut |
| discrétisation à 1 000 classes | plus lente que les suites | non |
| trier les données par variable | `gram` : 19,6 ms triées, 17,9 ms non triées | non |
| BLAS à 2 threads | le nouveau `fit` **ralentit** : 0,11 → 0,15 s en C, 0,26 → 0,35 s en NumPy | matrices trop petites (m ≈ 150) ; servir avec `OPENBLAS_NUM_THREADS=1` |
| `scipy.special.log_wright_bessel` pour Tweedie | 339 ms contre 292 ms aujourd'hui | non |
| `gridsearch(n_jobs=2)` par processus, modèle gaussien, 24 λ | 1,0 s, comme en séquentiel, et 1,7 s au premier appel | possible, sans intérêt |

### Écarté sans mesure

| Piste | Raison |
|---|---|
| GPU | m ≈ 150 et n ≤ 1e6 : les transferts coûteraient plus que 19,7 ms de calcul ; dépendance lourde |
| Cholesky creux (CHOLMOD) | X'WX est dense dès deux termes : rien à exploiter |
| Numba, Cython, pybind11, Rust | voir ADR-002 et ADR-003 |
| écrire PIRLS entier en C | les familles, liens et callbacks sont en Python et doivent le rester ; hors noyaux, il ne reste que 65 ms sur un `fit` linéaire et 130 ms sur un Poisson, surtout du NumPy et du LAPACK |

## Ce qui a été vérifié

**Machine** : VM Linux x86-64, 2 cœurs Xeon à 2,3 GHz, Python 3.13.18, NumPy 2.5.5, SciPy 1.16.3, OpenBLAS sur 1 thread, gcc 13.3. Temps : meilleur de 3 à 7 essais. D'un essai à l'autre, le nouveau code varie de 10 à 30 %, l'ancien beaucoup plus : de 5,8 à 10 s pour le même `fit`, parce qu'il remplit 600 Mo. Les rapports partent de son meilleur temps, donc le gain annoncé est plutôt pessimiste.

### Oui

- **Chaque étape** : ses tests vus rouges avant, verts après (001 et 013 n'en ajoutent pas), puis suite complète.
- **La série, à l'étape 013** : 594 tests verts, 1 ignoré avec le noyau C, 594 verts en NumPy, sur Python 3.13 (601 verts à l'étape 014). Avec le C, même résultat sur 3.11, 3.12, 3.14 et 3.15b4, et sur 3.14 sans GIL.
- **Oracle** : 4 704 sorties comparées sur 300 modèles aléatoires, 0 échec à chaque étape de 004 à 013. Avec le C partout, et aussi en NumPy aux étapes 008, 009 et 013. À l'étape 014, 2 écarts, expliqués dans son ADR. 216 sorties sont écartées parce que la référence n'est pas stable avec elle-même. Comparé à lui-même sur lignes permutées, le nouveau code échoue 90 fois, l'ancien 142 : ce qui reste tient aux modèles confondus, dont certaines sorties ne sont pas déterminées en double précision.
- **Cas limites** : une quarantaine d'appels inhabituels (X vide, une ligne, listes, DataFrame, matrices creuses, NaN, n < m, y constant, `chunk_size=1`, ordre 17, pickle), même réponse à 1e-9 près ou même erreur que l'ancien code. Seule exception : les tirages de `sample()`, voir l'ADR-015.
- **Le C** : ASan et UBSan sans erreur ; `abi3audit` sans remarque.
- **Les branches parallèles** : chaque étape coupée depuis ses seules dépendances, puis toutes fusionnées. Aucun conflit, et exactement le même arbre à l'arrivée. Chaque branche passe aussi la suite entière avec ses seules dépendances.
- **Ce document** : son script, appliqué aux annexes dans l'ordre sur `baf65a4`, redonne exactement la série testée. Chaque annexe s'applique aussi sur une branche qui ne contient que ses dépendances.
- **Mutations** : 36 bugs plantés sur 36 sont attrapés ([annexe T](#annexe-t--mutations)).
- **Les commandes** de chaque ADR : lancées telles quelles sur l'étape correspondante.

### Non

- **macOS**, alors que le README a été mesuré dessus. À faire en premier de ton côté : `test_kernels.py`, `test_design.py`, puis `test_gridsearch_memory.py` (voir la note sur Accelerate dans l'ADR-009).
- **Windows et arm64.** Le code évite les pièges connus de MSVC, mais seule la CI le dira.
- **Plus de 2 cœurs.**
- **GitHub Actions** : les workflows passent actionlint. J'ai rejoué en local les deux jobs ajoutés à `ci.yml` et la construction des wheels, mais pas cibuildwheel lui-même, qui demande Docker. Rien n'a tourné chez GitHub.
- **PyPI**, évidemment.
- **mgcv** : aucune comparaison nouvelle. Les tests existants qui s'y réfèrent passent.
- **Des données réelles à grande échelle** : trois jeux du dépôt seulement, tous petits.

## Annexe M — Mesures

Machine et versions : voir [Ce qui a été vérifié](#ce-qui-a-été-vérifié). n = 1e5 sauf mention contraire, 8 variables, 20 splines, OpenBLAS à 1 thread, meilleur de 3 à 7 essais. Une case vide n'a pas été mesurée à cette étape.

**Temps, avec le noyau C** (à partir de l'ADR-006, premier client des noyaux)

| | `baf65a4` | 006 | 007 | 008 | 009 | 010 | 011 | 012 | 012, 2 threads | 014 |
|---|---|---|---|---|---|---|---|---|---|---|
| `fit` LinearGAM | 5,83 s | 4,29 s | 4,56 s | 1,05 s | 0,11 s | 0,11 s | 0,10 s | 0,11 s | 95 ms | 0,10 s |
| `fit` PoissonGAM | 14,6 s | 11,2 s | 11,3 s | 1,32 s | 0,34 s | 0,35 s | 0,34 s | 0,34 s | 0,25 s | 0,22 s |
| `fit` LogisticGAM | 10,0 s |  |  | 1,27 s | 0,28 s | 0,30 s | 0,28 s | 0,28 s | 0,27 s | 0,26 s |
| `gridsearch` 7 λ, linéaire | 41,7 s | 33,7 s | 38,0 s | 8,51 s | 0,66 s | 0,34 s | 0,40 s | 0,36 s | 0,32 s | 0,36 s |
| `gridsearch` 7 λ, Poisson | 51,8 s |  |  | 8,27 s | 1,14 s | 1,01 s | 1,00 s | 0,89 s | 0,73 s | 0,76 s |
| `fit_fs` | 25,1 s |  |  | 8,29 s | 4,32 s | 4,26 s | 0,26 s | 0,28 s | 0,20 s | 0,26 s |
| `predict` | 0,79 s | 81 ms | 13 ms | 13 ms | 13 ms | 14 ms | 14 ms | 14 ms | 9,4 ms | 15 ms |
| `confidence_intervals` | 1,28 s | 0,51 s | 46 ms | 47 ms | 48 ms | 50 ms | 48 ms | 47 ms | 29 ms | 51 ms |
| `predict`, 1 ligne | 2,2 ms | 1,20 ms | 0,84 ms | 0,79 ms | 0,77 ms | 0,86 ms | 0,80 ms | 0,79 ms | 0,81 ms | 0,88 ms |
| `TGAM`, n = 2e4 | 8,71 s |  |  |  |  |  | 0,41 s | 0,36 s | 0,36 s | 0,46 s |
| Poisson à excès de zéros, n = 2e4 | 31,1 s |  |  |  |  |  | 1,33 s | 1,11 s | 1,08 s | 1,07 s |
| `fit_quantile`, n = 2e4 | 15,8 s |  |  |  |  |  | 0,37 s | 0,36 s | 0,39 s | 0,41 s |

**Temps, noyaux NumPy**

| | `baf65a4` | 006 | 007 | 008 | 009 | 010 | 011 | 012 | 012, 2 threads | 014 |
|---|---|---|---|---|---|---|---|---|---|---|
| `fit` LinearGAM | 5,83 s | 4,45 s | 4,24 s | 1,32 s | 0,27 s | 0,27 s | 0,26 s | 0,25 s | 0,22 s | 0,26 s |
| `fit` PoissonGAM | 14,6 s | 11,0 s | 10,2 s | 2,30 s | 1,23 s | 1,18 s | 1,22 s | 1,18 s | 0,88 s | 0,72 s |
| `fit` LogisticGAM | 10,0 s |  |  | 1,96 s | 1,07 s | 0,86 s | 0,88 s | 0,86 s | 0,65 s | 0,73 s |
| `gridsearch` 7 λ, linéaire | 41,7 s | 49,5 s | 55,9 s | 9,85 s | 1,73 s | 0,85 s | 1,15 s | 0,77 s | 0,76 s | 0,77 s |
| `gridsearch` 7 λ, Poisson | 51,8 s |  |  | 11,1 s | 3,56 s | 3,33 s | 3,73 s | 3,56 s | 2,39 s | 2,77 s |
| `fit_fs` | 25,1 s |  |  | 8,04 s | 4,66 s | 4,70 s | 0,73 s | 0,61 s | 0,47 s | 0,61 s |
| `predict` | 0,79 s | 0,17 s | 42 ms | 49 ms | 44 ms | 62 ms | 49 ms | 42 ms | 51 ms | 50 ms |
| `confidence_intervals` | 1,28 s | 0,78 s | 0,22 s | 0,25 s | 0,22 s | 0,22 s | 0,22 s | 0,23 s | 0,17 s | 0,26 s |
| `predict`, 1 ligne | 2,2 ms | 1,89 ms | 1,15 ms | 1,25 ms | 1,18 ms | 1,18 ms | 1,20 ms | 1,21 ms | 1,17 ms | 1,20 ms |
| `TGAM`, n = 2e4 | 8,71 s |  |  |  |  |  | 0,94 s | 0,93 s | 0,73 s | 0,96 s |
| Poisson à excès de zéros, n = 2e4 | 31,1 s |  |  |  |  |  | 3,12 s | 3,30 s | 2,61 s | 3,04 s |
| `fit_quantile`, n = 2e4 | 15,8 s |  |  |  |  |  | 1,10 s | 1,08 s | 0,88 s | 1,09 s |

Les étapes 006 et 007 ne touchent ni à PIRLS ni au gridsearch : sur ces lignes, leurs écarts avec `baf65a4` sont la base plus rapide, et surtout le bruit de la machine.

**Pic mémoire en Mo, avec le noyau C** (tracemalloc)

| | `baf65a4` | 006 | 007 | 008 | 009 | 010 | 011 | 012 | 012, 2 threads | 014 |
|---|---|---|---|---|---|---|---|---|---|---|
| `fit` LinearGAM | 598 | 598 | 598 | 659 | 49 | 49 | 49 | 49 | 49 | 49 |
| `fit` PoissonGAM | 599 | 599 | 599 | 661 | 52 | 52 | 52 | 52 | 52 | 52 |
| `fit` LogisticGAM | 598 |  |  | 660 | 54 | 54 | 54 | 54 | 54 | 54 |
| `gridsearch` 7 λ, linéaire | 599 | 599 | 599 | 660 | 51 | 48 | 48 | 48 | 48 | 48 |
| `gridsearch` 7 λ, Poisson | 602 |  |  | 664 | 55 | 52 | 52 | 52 | 52 | 52 |
| `fit_fs` | 674 |  |  | 735 | 226 | 226 | 47 | 47 | 47 | 47 |
| `predict` | 172 | 147 | 16 | 16 | 16 | 16 | 16 | 7,9 | 15 | 7,9 |
| `confidence_intervals` | 299 | 299 | 17 | 17 | 17 | 17 | 17 | 9,1 | 16 | 9,1 |
| `TGAM`, n = 2e4 | 121 |  |  |  |  |  | 12 | 12 | 12 | 12 |
| Poisson à excès de zéros, n = 2e4 | 121 |  |  |  |  |  | 18 | 14 | 19 | 14 |
| `fit_quantile`, n = 2e4 | 120 |  |  |  |  |  | 18 | 13 | 19 | 13 |

**À un million de lignes** : `fit` linéaire en 0,83 s et 650 Mo de mémoire résidente, données comprises, contre 150 s et 6,2 Go avec `baf65a4`.

**Face à pyGAM 0.12.0** sur la même machine : `fit` linéaire 5,9 s, Poisson 20,5 s, logistique 11,3 s pour pyGAM ; 0,11 s, 0,34 s et 0,28 s pour origam après la série, avec le C. Le README annonce aujourd'hui un origam 2 à 2,4 fois plus lent que pyGAM.

**Où passe le temps qui reste**, `fit` linéaire et Poisson, noyau C :

| | linéaire | Poisson |
|---|---|---|
| noyaux C : gram | 15 % | 47 % |
| reste (NumPy, Python) | 31 % | 18 % |
| petites matrices creuses (T, pénalités) | 18 % | 5 % |
| noyaux C : matvec | 9 % | 10 % |
| algèbre m × m (LAPACK) | 9 % | 6 % |
| noyaux C : basis | 9 % | 3 % |
| validation des données | 1 % | 7 % |
| noyaux C : rmatvec | 5 % | 1 % |
| familles, liens, vraisemblances | 3 % | 4 % |

Pour refaire ces mesures : `uv run --no-sync python benchmarks/bench.py --json bench.json`, machine au repos, avec `OPENBLAS_NUM_THREADS=1`.

## Annexe T — Mutations

Une suite verte ne prouve rien si elle reste verte quand on casse le code. J'ai donc planté 36 bugs, un par un, dans la version finale (étape 013), et regardé qui les attrape.

| Bug planté | Fichier | Attrapé par |
|---|---|---|
| base : NaN envoyé vers la conversion en entier | `_kernels.c` | test_kernels · test_basis_is_defined_everywhere |
| base : plus d'extrapolation à droite | `_kernels.c` | test_kernels · test_basis_extrapolates_linearly |
| base : repli périodique sans correction du signe | `_kernels.c` | test_design · test_design_matches_the_model_matrix |
| gram : une ligne sur 256 oubliée | `_kernels.c` | test_kernels · test_products_match_dense_algebra |
| gram : w2 à la place de wz | `_kernels.c` | test_kernels · test_products_match_dense_algebra |
| quadform : blocs hors diagonale comptés une fois | `_kernels.c` | test_kernels · test_products_match_dense_algebra |
| matvec : mauvais poids sur la 4e colonne | `_kernels.c` | test_kernels · test_products_match_dense_algebra |
| rmatvec : ignore le début de tranche | `_kernels.c` | test_kernels · test_products_match_dense_algebra |
| ordre 0 : pas de recalage aux nœuds | `_kernels.c` | test_kernels · test_order_zero_bins_start_at_the_knots |
| frontière : tampons non contigus acceptés | `_kernels.c` | test_kernels · test_bad_buffers_raise_instead_of_crashing |
| NumPy : NaN converti en entier | `_kernels_py.py` | test_kernels · test_basis_is_defined_everywhere |
| contrainte : indices int64 | `_design.py` | test_design · test_sum_to_zero_is_compact |
| contrainte : zéros explicites gardés | `_design.py` | test_design · test_sum_to_zero_is_compact |
| contrainte : pivot au dernier bit près | `_design.py` | test_design · test_sum_to_zero_pivot_ignores_rounding |
| gram : colonnes vides laissées au bruit | `_design.py` | test_design · test_null_columns_are_exactly_null |
| garde de bornes retirée | `_design.py` | test_design · test_rows_outside_of_the_basis_never_reach_the_kernels |
| facteur by : lignes des autres niveaux non masquées | `_design.py` | test_design · test_one_term_at_a_time |
| facteur R : directions faibles supprimées | `_design.py` | test_design · test_r_factor_is_as_accurate_as_a_qr |
| blocs denses : poids oubliés | `_design.py` | test_design · test_design_matches_the_model_matrix |
| threads : découpage dépendant du nombre de threads | `_design.py` | test_design · test_results_do_not_depend_on_the_number_of_threads |
| cache : produit réutilisé avec d'autres poids | `_design.py` | test_pirls_design · test_a_chunked_fit_is_the_same_fit |
| ordres élevés envoyés au C | `_design.py` | test_design · test_high_orders_use_the_numpy_kernels |
| REML d'ExpectileGAM : mauvaise matrice | `origam.py` | test_pirls_design · test_reml_uses_the_sample_weights_not_the_working_weights |
| PIRLS : X'WX jamais rafraîchie | `origam.py` | test_pirls_design · test_a_chunked_fit_is_the_same_fit |
| PIRLS : lignes masquées non remises à zéro | `origam.py` | test_pirls_design · test_masked_rows_contribute_exact_zeros |
| TGAM : échelle estimée deux fois | `origam.py` | test_shared_design · test_robust_scale_is_estimated_once_per_pass |
| mode score oublié sur l'instance | `origam.py` | test_shared_design · test_outer_loops_build_one_design_and_one_set_of_statistics |
| worker : renvoie sa matrice | `origam.py` | test_shared_design · test_workers_do_not_send_the_design_back |
| confusions : crête trop forte | `origam.py` | oracle : 12 écarts |
| p-values : seuil trop fort | `origam.py` | test_x1_pvalues · test_spline_pvalue_matches_own_fit_partial_f |
| se : variance négative | `origam.py` | test_statistics_rounding · test_standard_errors_are_never_nan |
| REML : signe du bruit | `origam.py` | test_statistics_rounding · test_reml_does_not_depend_on_the_order_of_the_rows |
| pseudo-R2 : mauvaise vraisemblance | `origam.py` | test_statistics_rounding · test_the_statistics_of_a_glm_are_unchanged |
| facteur by : contrainte sur toutes les lignes | `terms.py` | test_x4_by · test_factor_by_expansion_layout |
| tenseur : suites dans le désordre | `terms.py` | test_design · test_design_matches_the_model_matrix |
| facteur by : table indexée par le code du niveau | `_design.py` | test_design · test_factor_codes_may_start_anywhere |

Un seul échappe à toute la suite : la crête trop forte dans les bases de confusion, que l'oracle voit (12 écarts). C'est l'argument pour écrire l'ADR-001 en premier. Une campagne précédente avait laissé passer plusieurs bugs ; les six tests ajoutés ou renforcés depuis sont dans les patchs.

## Annexes P — Les patchs

Un patch par ADR, dans l'ordre, chacun s'appliquant après le précédent. Les blocs marqués « Nouveau fichier » contiennent le fichier entier.

### Annexe P-001 — Oracle différentiel

Branche `test/perf-oracle`, retour à [l'ADR-001](#adr-001--un-oracle-avant-doptimiser).

**Code**

Patch de `benchmarks/bench.py` :

```diff
diff --git a/benchmarks/bench.py b/benchmarks/bench.py
--- a/benchmarks/bench.py
+++ b/benchmarks/bench.py
@@ -6,6 +6,7 @@ confidence_intervals workloads. Every M3 optimization task verifies
 against the numbers recorded in docs/benchmarks-baseline.md.
 
 Run:  uv run --no-sync python benchmarks/bench.py [--json out.json]
+      [--scenario linear_8x20_n1e5 ...] [--repeats 1]
 """
 
 import argparse
@@ -15,7 +16,7 @@ import tracemalloc
 
 import numpy as np
 
-from origam import LinearGAM, s
+from origam import LinearGAM, LogisticGAM, PoissonGAM, s
 
 N_SPLINES = 20
 N_FEATURES = 8
@@ -23,34 +24,42 @@ N_FEATURES = 8
 SCENARIOS = {
     "linear_8x20_n1e4": {"n": 10_000},
     "linear_8x20_n1e5": {"n": 100_000},
+    "poisson_8x20_n1e5": {"n": 100_000, "model": PoissonGAM},
+    "logistic_8x20_n1e5": {"n": 100_000, "model": LogisticGAM},
 }
-OPS = ("fit", "gridsearch", "confidence_intervals")
+OPS = ("fit", "gridsearch", "predict", "confidence_intervals")
 
 
-def make_data(n, seed=0):
+def make_data(n, seed=0, model=LinearGAM):
     rng = np.random.default_rng(seed)
     X = rng.uniform(0, 1, (n, N_FEATURES))
-    y = np.sin(2 * np.pi * X).sum(axis=1) + rng.normal(0, 0.1, n)
-    return X, y
+    eta = np.sin(2 * np.pi * X).sum(axis=1)
+    if model is PoissonGAM:
+        return X, rng.poisson(np.exp(eta / 4))
+    if model is LogisticGAM:
+        return X, (rng.uniform(size=n) < 1 / (1 + np.exp(-eta))).astype(int)
+    return X, eta + rng.normal(0, 0.1, n)
 
 
-def make_model():
+def make_model(model=LinearGAM):
     terms = s(0, n_splines=N_SPLINES)
     for i in range(1, N_FEATURES):
         terms = terms + s(i, n_splines=N_SPLINES)
-    return LinearGAM(terms)
+    return model(terms)
 
 
-def _measure(op, repeats, **kwargs):
+def _measure(op, repeats, model=LinearGAM, **kwargs):
     """Best-of-repeats wall time, plus peak allocated memory on one pass."""
 
     def once():
         if op == "fit":
-            make_model().fit(kwargs["X"], kwargs["y"])
+            make_model(model).fit(kwargs["X"], kwargs["y"])
         elif op == "gridsearch":
-            make_model().gridsearch(
+            make_model(model).gridsearch(
                 kwargs["X"], kwargs["y"], lam=kwargs["lam"], progress=False
             )
+        elif op == "predict":
+            kwargs["gam"].predict(kwargs["X"])
         elif op == "confidence_intervals":
             kwargs["gam"].confidence_intervals(kwargs["X"], width=0.95)
 
@@ -67,36 +76,39 @@ def _measure(op, repeats, **kwargs):
     return {"time_s": best, "peak_mem_mb": peak / 1e6}
 
 
-def run(quick=False, repeats=None):
+def run(quick=False, repeats=None, only=None):
     if quick:
-        scenarios = {name: {"n": 600} for name in SCENARIOS}
+        scenarios = {name: {**cfg, "n": 600} for name, cfg in SCENARIOS.items()}
         repeats = 1
         lam_grid = np.logspace(-1, 1, 2)
     else:
-        scenarios = SCENARIOS
+        scenarios = {name: SCENARIOS[name] for name in only or SCENARIOS}
         repeats = repeats or 3
         lam_grid = np.logspace(-3, 3, 7)
 
     results = {}
     for name, cfg in scenarios.items():
-        X, y = make_data(cfg["n"])
-        fitted = make_model().fit(X, y)
-        results[name] = {
-            "fit": _measure("fit", repeats, X=X, y=y),
-            "gridsearch": _measure("gridsearch", repeats, X=X, y=y, lam=lam_grid),
-            "confidence_intervals": _measure(
-                "confidence_intervals", repeats, X=X, gam=fitted
-            ),
+        model = cfg.get("model", LinearGAM)
+        X, y = make_data(cfg["n"], model=model)
+        fitted = make_model(model).fit(X, y)
+        work = {
+            "fit": {"X": X, "y": y},
+            "gridsearch": {"X": X, "y": y, "lam": lam_grid},
+            "predict": {"X": X, "gam": fitted},
+            "confidence_intervals": {"X": X, "gam": fitted},
         }
+        results[name] = {op: _measure(op, repeats, model, **work[op]) for op in OPS}
     return results
 
 
 def main():
     parser = argparse.ArgumentParser(description=__doc__)
     parser.add_argument("--json", type=str, default=None, help="write results as json")
+    parser.add_argument("--scenario", nargs="+", choices=SCENARIOS, help="only these")
+    parser.add_argument("--repeats", type=int, default=None)
     args = parser.parse_args()
 
-    results = run()
+    results = run(repeats=args.repeats, only=args.scenario)
     header = f"{'scenario':<22}{'operation':<26}{'time_s':>10}{'peak_mem_mb':>14}"
     print(header)
     print("-" * len(header))
```

Nouveau fichier `benchmarks/differential.py` :

```python file=benchmarks/differential.py
"""Differential oracle: the same random models on two checkouts of origam.

    git worktree add ../origam-ref <reference commit>
    python benchmarks/differential.py run ref.npz --path ../origam-ref
    python benchmarks/differential.py run noise.npz --path ../origam-ref --shuffle
    python benchmarks/differential.py run new.npz
    python benchmarks/differential.py compare ref.npz new.npz noise.npz

Random models include exactly confounded ones, whose p-values, REML and
standard errors are rounding noise in the reference itself. ``--shuffle`` fits
the reference on permuted rows: an output that moves there by more than a
tenth of the tolerance cannot judge the new code: it is skipped and counted.
"""

import argparse
import os
import subprocess
import sys
import warnings
from copy import deepcopy

import numpy as np

# largest relative difference allowed per output (max abs diff / max abs ref)
TOLERANCES = {
    "predict": 1e-7,
    "predict_out": 1e-7,
    "edof_per_coef": 1e-7,
    "se": 1e-5,
    "ci": 1e-6,
    "score": 1e-8,
    "AIC": 1e-8,
    "loglikelihood": 1e-8,
    "explained_deviance": 1e-7,
    "p_values": 1e-5,
    "REML": 1e-6,
    "lam": 1e-5,
}

# outputs where the reference commit is wrong, with the arbitration that says so
KNOWN_REFERENCE_ERRORS = {
    "113/p_values": "pinv(N_rr) tilts the confound subspace by 2e-3 (ADR-004)",
}


def random_term(rng, og):
    kind = rng.choice(["s", "s", "s", "l", "f", "te", "ti", "num", "fac"])
    j = int(rng.integers(0, 3))
    lam = float(10 ** rng.uniform(-2, 3))
    if kind == "l":
        return og.l(j, lam=lam)
    if kind == "f":
        return og.f(int(rng.integers(3, 5)), lam=lam)
    if kind in ("te", "ti"):
        build = og.te if kind == "te" else og.ti
        sizes = [int(v) for v in rng.integers(5, 9, 2)]
        return build(j, (j + 1) % 3, n_splines=sizes, lam=lam)
    order = int(rng.integers(1, 5))
    kwargs = {
        "n_splines": int(rng.integers(order + 2, 22)),
        "spline_order": order,
        "lam": lam,
    }
    if kind == "num":
        return og.s(j, by=(j + 1) % 3, **kwargs)
    if kind == "fac":
        return og.s(j, by=int(rng.integers(3, 5)), by_dtype="factor", **kwargs)
    if rng.uniform() < 0.25:
        kwargs["basis"] = "cp"
    elif rng.uniform() < 0.2:
        kwargs["constraints"] = str(
            rng.choice(["monotonic_inc", "monotonic_dec", "convex", "concave"])
        )
    return og.s(j, **kwargs)


def random_case(seed, og):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(150, 1500))
    X = rng.uniform(0, 1, (n, 5))
    X[:, 3] = rng.integers(0, int(rng.integers(2, 7)), n)
    X[:, 4] = rng.integers(2, 2 + int(rng.integers(2, 5)), n)
    terms = random_term(rng, og)
    for _ in range(int(rng.integers(0, 4))):
        terms = terms + random_term(rng, og)
    eta = np.sin(2 * np.pi * X[:, 0]) + X[:, 1] * X[:, 2] + 0.2 * X[:, 3]
    family = str(
        rng.choice(
            ["linear", "poisson", "logistic", "gamma", "expectile", "normal_log"]
        )
    )
    if family in ("linear", "expectile"):
        y = eta + rng.normal(0, 0.3, n)
        gam = (
            og.LinearGAM(terms)
            if family == "linear"
            else og.ExpectileGAM(terms, expectile=float(rng.uniform(0.2, 0.8)))
        )
    elif family == "poisson":
        y, gam = rng.poisson(np.exp(eta / 2)), og.PoissonGAM(terms)
    elif family == "logistic":
        y = (rng.uniform(size=n) < 1 / (1 + np.exp(-eta))).astype(int)
        gam = og.LogisticGAM(terms)
    elif family == "gamma":
        y, gam = rng.gamma(5.0, np.exp(eta / 2) / 5.0), og.GammaGAM(terms)
    else:
        y = np.exp(eta / 2) + rng.normal(0, 0.05, n)
        gam = og.GAM(terms, distribution="normal", link="log")
    kwargs = {}
    if rng.uniform() < 0.4:
        kwargs["weights"] = rng.uniform(0.2, 2.0, n)
        if rng.uniform() < 0.5:
            kwargs["weights"][rng.uniform(size=n) < 0.1] = 0.0
    if family in ("linear", "poisson") and rng.uniform() < 0.3:
        kwargs["offset"] = rng.normal(0, 0.2, n)
    if family in ("linear", "poisson") and rng.uniform() < 0.25:
        kwargs["chunk_size"] = int(rng.integers(50, 2 * n))
    return rng, family, gam, X, y, kwargs


def statistics(gam, grid, outside):
    stats = gam.statistics_
    score = stats["GCV"] if stats["GCV"] is not None else stats["UBRE"]
    reml = stats["REML"]
    return {
        "predict": gam.predict_mu(grid),
        "predict_out": gam.predict_mu(outside),
        "edof_per_coef": np.asarray(stats["edof_per_coef"]),
        "se": np.asarray(stats["se"]),
        "ci": gam.confidence_intervals(grid),
        "score": np.array(float(score)),
        "AIC": np.array(float(stats["AIC"])),
        "loglikelihood": np.array(float(stats["loglikelihood"])),
        "explained_deviance": np.array(float(stats["pseudo_r2"]["explained_deviance"])),
        "p_values": np.array(stats["p_values"], dtype=float),
        "REML": np.array(np.nan if reml is None else float(reml)),
        "lam": np.concatenate(
            [np.ravel(t.lam) for t in gam.terms if not t.isintercept]
        ),
    }


def outputs(seed, shuffle):
    import origam as og

    rng, family, gam, X, y, kwargs = random_case(seed, og)
    # converge fully: at the default tol two correct solvers differ by ~tol
    gam.set_params(tol=1e-9, max_iter=200)
    grid = X[:60].copy()
    outside = grid.copy()
    outside[:, :3] = rng.uniform(-0.3, 1.3, (60, 3))
    if shuffle:
        order = np.random.default_rng(seed).permutation(len(y))
        X, y = X[order], y[order]
        kwargs = {
            k: v[order] if isinstance(v, np.ndarray) else v for k, v in kwargs.items()
        }
    found = {"family": np.array(family), "terms": np.array(repr(gam.terms))}
    weights = {k: v for k, v in kwargs.items() if k == "weights"}
    calls = {"": lambda model: model.fit(X, y, **kwargs)}
    if seed % 3 == 0:
        calls["search:"] = lambda model: model.gridsearch(
            X, y, lam=[0.1, 10.0, 1000.0], progress=False, **weights
        )
    if seed % 3 == 1 and family == "linear":
        calls["fs:"] = lambda model: model.fit_fs(X, y, **weights)
    for prefix, call in calls.items():
        model = deepcopy(gam)
        try:
            call(model)
            values = statistics(model, grid, outside)
        except Exception as error:  # both checkouts must fail the same way
            values = {"error": np.array(type(error).__name__)}
        found.update({prefix + key: value for key, value in values.items()})
    return found


def difference(x, y):
    """Relative difference, inf when the finite entries do not match."""
    if x.shape != y.shape or not np.array_equal(np.isfinite(x), np.isfinite(y)):
        return np.inf
    ok = np.isfinite(x)
    if not ok.any():
        return 0.0
    return float(np.abs(x[ok] - y[ok]).max() / max(np.abs(x[ok]).max(), 1e-300))


def compare(ref, new, noise=None):
    a, b = np.load(ref), np.load(new)
    c = np.load(noise) if noise else {}
    failures, fixed, worst, unstable, judged = [], [], {}, {}, 0
    for name in a.files:
        seed, key = name.split("/")
        if name not in b.files:
            failures.append(f"{name}: missing")
            continue
        x, y = a[name], b[name]
        if x.dtype.kind in "US":
            if str(x) != str(y):
                failures.append(f"{name}: {x} != {y}")
            continue
        judged += 1
        allowed = TOLERANCES[key.split(":")[-1]]
        if name in c and difference(x, c[name]) > allowed / 10:
            unstable.setdefault(key, []).append(seed)
            continue
        if name in KNOWN_REFERENCE_ERRORS or (np.isnan(x) & np.isfinite(y)).any():
            fixed.append(name)
            continue
        diff = difference(x, y)
        if diff > worst.get(key, (-1.0, ""))[0]:
            worst[key] = (diff, seed, allowed)
        if diff > allowed:
            label = f"[{a[seed + '/family']}] {a[seed + '/terms']}"
            failures.append(f"{name}: {diff:.1e} > {allowed:.0e} {label}")
    failures += [f"{name}: unexpected" for name in b.files if name not in a.files]
    for key, (diff, seed, allowed) in worst.items():
        print(f"{key:26s} worst {diff:.1e} (case {seed}), allowed {allowed:.0e}")
    for key, seeds in unstable.items():
        print(f"{key:26s} {len(seeds)} case(s) skipped: unstable in the reference")
    skipped = sum(len(seeds) for seeds in unstable.values())
    print(f"{judged} outputs, {skipped} skipped, {len(fixed)} fixed: {fixed}")
    print(f"{len(failures)} failure(s)")
    print("\n".join(failures[:40]))
    return bool(failures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("out")
    run.add_argument("--path", help="checkout to import origam from")
    run.add_argument("--cases", type=int, default=300)
    run.add_argument("--first", type=int, default=0)
    run.add_argument("--shuffle", action="store_true")
    cmp = sub.add_parser("compare")
    cmp.add_argument("ref")
    cmp.add_argument("new")
    cmp.add_argument("noise", nargs="?")
    args = parser.parse_args()
    if args.command == "compare":
        sys.exit(compare(args.ref, args.new, args.noise))
    if args.path and os.environ.get("PYTHONPATH") != os.path.abspath(args.path):
        env = dict(os.environ, PYTHONPATH=os.path.abspath(args.path))
        sys.exit(subprocess.call([sys.executable, *sys.argv], env=env))  # noqa: S603
    warnings.simplefilter("ignore")
    import origam

    print("origam from", os.path.dirname(origam.__file__))
    results = {}
    for seed in range(args.first, args.first + args.cases):
        for key, value in outputs(seed, args.shuffle).items():
            results[f"{seed}/{key}"] = value
    np.savez(args.out, **results)


if __name__ == "__main__":
    main()
```

### Annexe P-002 — Noyaux NumPy et contrat

Branche `feat/kernels-numpy`, retour à [l'ADR-002](#adr-002--le-contrat-des-noyaux-et-leur-version-numpy).

**Tests, à appliquer en premier**

Nouveau fichier `origam/tests/test_kernels.py` :

```python file=origam/tests/test_kernels.py
"""The NumPy kernels and their C twins: same contract, same numbers."""

import os

import numpy as np
import pytest
from scipy.interpolate import BSpline

from origam import _kernels_py

TWINS = [_kernels_py]
try:
    from origam import _kernels
except ImportError:
    pass
else:
    TWINS.append(_kernels)
both = pytest.mark.parametrize("kernels", TWINS, ids=lambda k: k.__name__)


def runs(rng, n, lengths, widths):
    """Random runs: one block of columns per run."""
    offsets = np.r_[0, np.cumsum(widths)]
    start = np.stack(
        [rng.integers(o, o + w - k + 1, n) for o, w, k in zip(offsets, widths, lengths)]
    ).astype(np.int32)
    val = rng.normal(size=n * sum(lengths))
    return start, val, np.array(lengths, dtype=np.int32), int(offsets[-1])


def dense(start, val, lengths, M):
    n = start.shape[1]
    B, offset = np.zeros((n, M)), 0
    for p, k in enumerate(lengths):
        for i in range(n):
            j = start[p, i]
            B[i, j : j + k] += val[offset + i * k : offset + (i + 1) * k]
        offset += n * k
    return B


@both
@pytest.mark.parametrize("order", [1, 2, 3, 4, 5])
def test_basis_matches_scipy(kernels, order):
    rng = np.random.default_rng(order)
    cells, n = 7, 500
    x = np.r_[0.0, 1.0, np.arange(1, cells) / cells, rng.uniform(0, 1, n)]
    start = np.empty(len(x), dtype=np.int32)
    val = np.empty(len(x) * (order + 1))
    kernels.basis(x, 0.0, 1.0, cells, order, 0, 0, start, val)
    knots = np.arange(-order, cells + order + 1) / cells
    expected = BSpline.design_matrix(x, knots, order).toarray()
    got = dense(start[None], val, [order + 1], cells + order)
    np.testing.assert_allclose(got, expected, atol=1e-14)


@both
@pytest.mark.parametrize("order", [1, 3])
def test_basis_extrapolates_linearly(kernels, order):
    """Past the edge knots the basis continues along its tangent."""
    cells = 5

    def value(x):
        start = np.empty(len(x), dtype=np.int32)
        val = np.empty(len(x) * (order + 1))
        kernels.basis(x, 0.0, 1.0, cells, order, 0, 0, start, val)
        return dense(start[None], val, [order + 1], cells + order)

    for edge, side in ((0.0, -1.0), (1.0, 1.0)):
        x = np.array([edge, edge - side * 1e-7, edge + side * 0.5])
        at, inside, far = value(x)
        slope = (at - inside) / 1e-7
        assert np.abs(slope).max() > 1
        np.testing.assert_allclose(far, at + 0.5 * slope, atol=1e-4)


@both
@pytest.mark.parametrize("cells", [10, 49, 98, 103])
def test_order_zero_bins_start_at_the_knots(kernels, cells):
    """floor(x * cells) puts some knots, like 1 / 49, in the bin before."""
    x = np.arange(cells) * (1.0 / cells)
    start, val = np.empty(cells, dtype=np.int32), np.empty(cells)
    kernels.basis(x, 0.0, 1.0, cells, 0, 0, 0, start, val)
    assert np.array_equal(start, np.arange(cells))
    assert (val == 1.0).all()


@both
def test_basis_is_defined_everywhere(kernels):
    """NaN and huge inputs never leave the columns of the term."""
    x = np.array([np.nan, np.inf, -np.inf, 1e300, -1e300, 0.5])
    for order in (0, 3):
        for periodic in (0, 1):
            start = np.empty(len(x), dtype=np.int32)
            val = np.empty(len(x) * (order + 1))
            with np.errstate(all="ignore"):
                kernels.basis(x, 0.0, 1.0, 6, order, periodic, 2, start, val)
            assert start.min() >= 2
            assert start.max() <= 2 + 5


@both
@pytest.mark.parametrize("lengths", [(4, 4, 1), (4, 1, 3, 6), (1, 1)])
def test_products_match_dense_algebra(kernels, lengths):
    rng = np.random.default_rng(0)
    n, a, b = 700, 13, 655  # a..b crosses the internal blocks
    start, val, lens, M = runs(rng, n, lengths, [k + 5 for k in lengths])
    B, args = dense(start, val, lens, M), (start, val, lens, n, a, b)
    w, z, beta = rng.uniform(0, 2, n), rng.normal(size=n), rng.normal(size=M)

    N, r = np.zeros((M, M)), np.zeros(M)
    kernels.gram(*args, w, z, N, r)
    expected = B[a:b].T @ (w[a:b, None] * B[a:b])
    np.testing.assert_allclose(np.triu(N), np.triu(expected), atol=1e-10)
    np.testing.assert_allclose(r, B[a:b].T @ z[a:b], atol=1e-10)

    out = np.full(n, 7.0)
    kernels.matvec(*args, beta, out)
    np.testing.assert_allclose(out[a:b], B[a:b] @ beta, atol=1e-12)
    assert (out[:a] == 7.0).all()
    assert (out[b:] == 7.0).all()

    r = np.zeros(M)
    kernels.rmatvec(*args, z, r)
    np.testing.assert_allclose(r, B[a:b].T @ z[a:b], atol=1e-10)

    C = rng.normal(size=(M, M))
    C = C @ C.T
    kernels.quadform(*args, C, M, out)
    np.testing.assert_allclose(out[a:b], np.sum(B[a:b] @ C * B[a:b], axis=1))

    D = np.full((b - a, M), 7.0)
    kernels.scatter(*args, w, M, D)
    np.testing.assert_allclose(D, w[a:b, None] * B[a:b])


@pytest.mark.skipif(len(TWINS) == 1, reason="no compiled kernels")
def test_bad_buffers_raise_instead_of_crashing():
    kernels = TWINS[1]
    rng = np.random.default_rng(0)
    n = 50
    start, val, lens, M = runs(rng, n, (4, 1), (8, 3))
    out, beta = np.empty(n), np.zeros(M)
    with pytest.raises(TypeError, match="float64"):
        kernels.matvec(start, val.astype("f"), lens, n, 0, n, beta, out)
    with pytest.raises(TypeError, match="int32"):
        kernels.matvec(start.astype(np.int64), val, lens, n, 0, n, beta, out)
    with pytest.raises((BufferError, ValueError), match="contiguous"):
        kernels.matvec(start, val, lens, n, 0, n, beta, np.empty(2 * n)[::2])
    with pytest.raises(ValueError, match="inconsistent"):
        kernels.matvec(start, val[:-1], lens, n, 0, n, beta, out)
    with pytest.raises(ValueError, match="inconsistent"):
        kernels.matvec(start, val, lens, n, 0, n + 1, beta, out)
    with pytest.raises(ValueError, match="wrong size"):
        kernels.gram(start, val, lens, n, 0, n, out, out, np.zeros((M, M - 1)), beta)
    with pytest.raises(ValueError, match="unsupported"):
        kernels.basis(out, 0.0, 1.0, 5, 16, 0, 0, start[0], val)


def test_compiled_kernels_are_there_when_expected():
    """A failed build is silent (optional=True): CI sets this variable."""
    if os.environ.get("ORIGAM_REQUIRE_NATIVE"):
        assert len(TWINS) == 2
```

**Code**

Nouveau fichier `origam/_kernels_py.py` :

```python file=origam/_kernels_py.py
"""NumPy twins of origam/_kernels.c: same names, same arguments, same results.

Used when the extension is missing (no compiler, PyPy, ORIGAM_DISABLE_NATIVE=1)
and as the oracle of the C kernels in the test suite.
"""

import numpy as np
import scipy as sp

MAX_ORDER = 1_000_000  # no limit here; the C twin stops at 15
_ROWS = 4096  # dense rows per BLAS call: 4096 x 160 doubles fit in L2/L3


def _runs(val, lens, n):
    """Yield (run, val block of shape (n, len))."""
    offset = 0
    for p, length in enumerate(lens):
        yield p, val[offset : offset + n * length].reshape(n, length)
        offset += n * length


def basis(x, lo, hi, cells, order, periodic, col0, start, val):
    """The order + 1 non-zero uniform B-splines of every row (local de Boor)."""
    scale = hi - lo if hi > lo else 1.0
    s = (x - lo) / scale
    if periodic:
        s = s % (1 + 1e-9)
    t = s * cells
    # nan counts as left of the domain: it must never reach the int cast
    k = np.where(s >= 0, np.clip(np.floor(t), 0, cells - 1), 0.0)
    outside = ~((s >= 0) & (s <= 1))
    any_outside = bool(outside.any())
    N = val.reshape(len(x), order + 1)
    if order == 0:
        # indicator basis: same bins as the knot comparisons it replaces
        step = 1.0 / cells
        k -= (k > 0) & (s < k * step)
        k += (k + 1 < cells) & (s >= (k + 1) * step)
        N[:, 0] = (s >= 0) & (s < 1 + 1e-9)
    else:
        u = np.where(outside, (s > 1).astype(float), t - k) if any_outside else t - k
        N[:, 0] = 1.0
        lower = None
        for j in range(1, order + 1):
            if j == order and any_outside:
                lower = N[outside, :order].copy()
            saved = 0.0
            for r in range(j):
                tmp = N[:, r] / j
                N[:, r] = saved + (r + 1 - u) * tmp
                saved = (u + (j - r - 1)) * tmp
            N[:, j] = saved
        if any_outside:  # linear extrapolation past the edge knots
            d = (t - k - u)[outside, None]
            slope = np.zeros((len(d), order + 1))
            slope[:, :order] -= lower
            slope[:, 1:] += lower
            N[outside] += d * slope
    start[:] = k.astype(np.int32) + col0


def scatter(start, val, lens, n, a, b, sw, M, D):
    """Dense rows a..b of diag(sw) B. Runs never share a column: plain writes."""
    D[:] = 0.0
    flat, row = D.reshape(-1), np.arange(b - a) * M
    for p, v in _runs(val, lens, n):
        at = row + start[p, a:b]
        for e in range(lens[p]):
            flat[at + e] = sw[a:b] * v[a:b, e]


def gram(start, val, lens, n, a, b, w2, wz, N, r):
    """N += B' diag(w2) B and r += B' wz over the rows a..b."""
    M = len(r)
    rmatvec(start, val, lens, n, a, b, wz, r)
    k = int(np.sum(lens))
    if 60 * k**2 < M**2 / 2:
        # very sparse rows (large factors): the sparse product wins
        cols = np.concatenate(
            [start[p, a:b, None] + np.arange(lens[p]) for p in range(len(lens))], axis=1
        )
        data = np.concatenate([v[a:b] for _, v in _runs(val, lens, n)], axis=1)
        indptr = np.arange(0, (b - a) * k + 1, k)
        B = sp.sparse.csr_array((data.ravel(), cols.ravel(), indptr), shape=(b - a, M))
        N += (B.T @ (sp.sparse.diags(w2[a:b]) @ B)).toarray()
        return
    sw = np.sqrt(w2)
    D = np.empty((min(_ROWS, b - a), M))
    for lo in range(a, b, _ROWS):
        hi = min(lo + _ROWS, b)
        block = D[: hi - lo]
        scatter(start, val, lens, n, lo, hi, sw, M, block)
        N += block.T @ block


def matvec(start, val, lens, n, a, b, beta, out):
    """out[a:b] = (B beta)[a:b]."""
    out[a:b] = 0.0
    for p, v in _runs(val, lens, n):
        for e in range(lens[p]):
            out[a:b] += beta[start[p, a:b] + e] * v[a:b, e]


def rmatvec(start, val, lens, n, a, b, x, r):
    """r += B[a:b]' x[a:b]."""
    for p, v in _runs(val, lens, n):
        for e in range(lens[p]):
            r += np.bincount(
                start[p, a:b] + e, weights=x[a:b] * v[a:b, e], minlength=len(r)
            )


def quadform(start, val, lens, n, a, b, C, M, out):
    """out[a:b] = diag(B C B')[a:b]."""
    D = np.empty((min(_ROWS, b - a), M))
    ones = np.ones(n)
    for lo in range(a, b, _ROWS):
        hi = min(lo + _ROWS, b)
        block = D[: hi - lo]
        scatter(start, val, lens, n, lo, hi, ones, M, block)
        out[lo:hi] = np.einsum("ij,ij->i", block @ C, block)
```

### Annexe P-003 — Noyau C

Branche `feat/kernels-c`, retour à [l'ADR-003](#adr-003--le-noyau-c).

**Code**

Patch de `.gitignore` :

```diff
diff --git a/.gitignore b/.gitignore
--- a/.gitignore
+++ b/.gitignore
@@ -55,3 +55,8 @@ _build/
 # PyCharm
 #########
 .idea/
+
+# Compiled extension #
+######################
+*.so
+*.pyd
```

Nouveau fichier `origam/_kernels.c` :

```c file=origam/_kernels.c
/* origam/_kernels.c - uniform B-spline kernels.
 *
 * Every term is stored as "runs": for run r and row i, len[r] consecutive
 * columns starting at start[r][i], with values val_r[i][0..len[r]-1].
 *   cubic spline  -> 1 run of 4        linear / factor / intercept -> 1 run of 1
 *   te(a, b)      -> (order_a + 1) runs of (order_b + 1)
 * Two runs never touch the same column in the same row.
 *
 * Contracts (enforced by the Python side, see origam/_design.py):
 *   - no allocation here: every output buffer belongs to the caller;
 *   - the GIL is released: callers never share an output buffer between threads;
 *   - 0 <= start and start + len <= M, checked once when the design is built;
 *   - masked rows carry w2 = 0 AND wz = 0 (0 * inf would be NaN).
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define OG_MAX_ORDER 15 /* highest spline order handled in C */
#define OG_BLOCK 256    /* rows per cache block */

#if defined(_MSC_VER)
#define OG_RESTRICT __restrict
#else
#define OG_RESTRICT restrict
#endif

/* ------------------------------------------------------------------ basis */

/* The p + 1 non-zero B-splines of order p at offset u of a unit cell. */
static inline void local_deboor(double u, int p, double *N)
{
    N[0] = 1.0;
    for (int j = 1; j <= p; ++j) {
        double saved = 0.0;
        for (int r = 0; r < j; ++r) {
            const double t = N[r] / j;
            N[r] = saved + (r + 1 - u) * t;
            saved = (u + (j - r - 1)) * t;
        }
        N[j] = saved;
    }
}

static inline void basis_rows(const double *OG_RESTRICT x, ptrdiff_t n, double lo,
                              double hi, int cells, const int p, int periodic,
                              int32_t col0, int32_t *OG_RESTRICT start,
                              double *OG_RESTRICT val)
{
    const double scale = (hi > lo) ? hi - lo : 1.0;
    const double period = 1.0 + 1e-9; /* same wrap as utils.b_spline_basis */
    const double step = 1.0 / cells;
    for (ptrdiff_t i = 0; i < n; ++i) {
        double s = (x[i] - lo) / scale;
        if (periodic && !(s >= 0.0 && s < period)) {
            s = fmod(s, period);
            if (s < 0.0)
                s += period;
        }
        const double t = s * cells;
        double u, d = 0.0;
        int k;
        if (!(s >= 0.0)) { /* left of the domain, or NaN: never cast NaN to int */
            k = 0;
            u = 0.0;
            d = t;
        } else if (s > 1.0) {
            k = cells - 1;
            u = 1.0;
            d = t - cells;
        } else {
            k = (int)t;
            if (k >= cells)
                k = cells - 1;
            u = t - k;
        }
        double *w = val + i * (p + 1);
        if (p == 0) {
            /* indicator basis: same bins as the knot comparisons it replaces */
            if (k > 0 && s < k * step)
                --k;
            else if (k + 1 < cells && s >= (k + 1) * step)
                ++k;
            w[0] = (s >= 0.0 && s < 1.0 + 1e-9) ? 1.0 : 0.0;
        } else {
            local_deboor(u, p, w);
            if (d != 0.0) { /* linear extrapolation past the edge knots */
                double q[OG_MAX_ORDER + 1];
                local_deboor(u, p - 1, q);
                for (int l = 0; l <= p; ++l)
                    w[l] += d * ((l > 0 ? q[l - 1] : 0.0) - (l < p ? q[l] : 0.0));
            }
        }
        start[i] = col0 + k;
    }
}

static void basis(const double *x, ptrdiff_t n, double lo, double hi, int cells,
                  int p, int periodic, int32_t col0, int32_t *start, double *val)
{
    if (p == 3) /* constant propagation unrolls the cubic case */
        basis_rows(x, n, lo, hi, cells, 3, periodic, col0, start, val);
    else
        basis_rows(x, n, lo, hi, cells, p, periodic, col0, start, val);
}

/* ------------------------------------------------- B' diag(w2) B and B' wz */

static inline void gram_pair(const int la, const int lb, const int32_t *OG_RESTRICT sa,
                             const int32_t *OG_RESTRICT sb, const double *OG_RESTRICT wa,
                             const double *OG_RESTRICT vb, ptrdiff_t cnt, ptrdiff_t M,
                             double *OG_RESTRICT N)
{
    for (ptrdiff_t i = 0; i < cnt; ++i) {
        double *row = N + (ptrdiff_t)sa[i] * M + sb[i];
        const double *a = wa + i * la, *b = vb + i * lb;
        for (int c = 0; c < la; ++c, row += M)
            for (int e = 0; e < lb; ++e)
                row[e] += a[c] * b[e];
    }
}

/* Accumulates the upper block triangle of N (M x M, row-major) and r (M). */
static void gram(const int32_t *start, const double *val, const int32_t *len,
                 ptrdiff_t R, ptrdiff_t n, ptrdiff_t a, ptrdiff_t b,
                 const double *w2, const double *wz, ptrdiff_t M, double *N, double *r)
{
    double wv[OG_BLOCK * (OG_MAX_ORDER + 1)];
    for (ptrdiff_t lo = a; lo < b; lo += OG_BLOCK) {
        const ptrdiff_t cnt = (b - lo < OG_BLOCK) ? b - lo : OG_BLOCK;
        const double *va = val;
        for (ptrdiff_t p = 0; p < R; ++p) {
            const int la = len[p];
            const int32_t *sa = start + p * n + lo;
            const double *xa = va + lo * la;
            for (ptrdiff_t i = 0; i < cnt; ++i)
                for (int c = 0; c < la; ++c) {
                    wv[i * la + c] = w2[lo + i] * xa[i * la + c];
                    r[sa[i] + c] += wz[lo + i] * xa[i * la + c];
                }
            const double *vb = va;
            for (ptrdiff_t q = p; q < R; ++q) {
                const int lb = len[q];
                const int32_t *sb = start + q * n + lo;
                const double *xb = vb + lo * lb;
                if (la == 4 && lb == 4)
                    gram_pair(4, 4, sa, sb, wv, xb, cnt, M, N);
                else if (la == 4 && lb == 1)
                    gram_pair(4, 1, sa, sb, wv, xb, cnt, M, N);
                else if (la == 1 && lb == 4)
                    gram_pair(1, 4, sa, sb, wv, xb, cnt, M, N);
                else
                    gram_pair(la, lb, sa, sb, wv, xb, cnt, M, N);
                vb += n * lb;
            }
            va += n * la;
        }
    }
}

/* ------------------------------------------------------- products by vectors */

static void matvec(const int32_t *start, const double *val, const int32_t *len,
                   ptrdiff_t R, ptrdiff_t n, ptrdiff_t a, ptrdiff_t b,
                   const double *beta, double *out)
{
    for (ptrdiff_t i = a; i < b; ++i)
        out[i] = 0.0;
    for (ptrdiff_t lo = a; lo < b; lo += 4 * OG_BLOCK) {
        const ptrdiff_t hi = (b - lo < 4 * OG_BLOCK) ? b : lo + 4 * OG_BLOCK;
        const double *v = val;
        for (ptrdiff_t p = 0; p < R; ++p) {
            const int l = len[p];
            const int32_t *s = start + p * n;
            if (l == 4)
                for (ptrdiff_t i = lo; i < hi; ++i) {
                    const double *c = beta + s[i], *w = v + 4 * i;
                    out[i] += c[0] * w[0] + c[1] * w[1] + c[2] * w[2] + c[3] * w[3];
                }
            else
                for (ptrdiff_t i = lo; i < hi; ++i)
                    for (int e = 0; e < l; ++e)
                        out[i] += beta[s[i] + e] * v[i * l + e];
            v += n * l;
        }
    }
}

static void rmatvec(const int32_t *start, const double *val, const int32_t *len,
                    ptrdiff_t R, ptrdiff_t n, ptrdiff_t a, ptrdiff_t b,
                    const double *x, double *r)
{
    for (ptrdiff_t p = 0; p < R; ++p) {
        const int l = len[p];
        const int32_t *s = start + p * n;
        for (ptrdiff_t i = a; i < b; ++i)
            for (int e = 0; e < l; ++e)
                r[s[i] + e] += x[i] * val[i * l + e];
        val += n * l;
    }
}

/* -------------------------------------------------------- diag(B C B') */

static inline void quad_pair(const int la, const int lb, const double scale,
                             const int32_t *OG_RESTRICT sa, const int32_t *OG_RESTRICT sb,
                             const double *OG_RESTRICT va, const double *OG_RESTRICT vb,
                             ptrdiff_t cnt, ptrdiff_t M, const double *OG_RESTRICT C,
                             double *OG_RESTRICT out)
{
    for (ptrdiff_t i = 0; i < cnt; ++i) {
        const double *row = C + (ptrdiff_t)sa[i] * M + sb[i];
        const double *a = va + i * la, *b = vb + i * lb;
        double acc = 0.0;
        for (int c = 0; c < la; ++c, row += M) {
            double t = 0.0;
            for (int e = 0; e < lb; ++e)
                t += row[e] * b[e];
            acc += a[c] * t;
        }
        out[i] += scale * acc;
    }
}

static void quadform(const int32_t *start, const double *val, const int32_t *len,
                     ptrdiff_t R, ptrdiff_t n, ptrdiff_t a, ptrdiff_t b, ptrdiff_t M,
                     const double *C, double *out)
{
    for (ptrdiff_t i = a; i < b; ++i)
        out[i] = 0.0;
    for (ptrdiff_t lo = a; lo < b; lo += OG_BLOCK) {
        const ptrdiff_t cnt = (b - lo < OG_BLOCK) ? b - lo : OG_BLOCK;
        const double *va = val;
        for (ptrdiff_t p = 0; p < R; ++p) {
            const int la = len[p];
            const int32_t *sa = start + p * n + lo;
            const double *vb = va;
            for (ptrdiff_t q = p; q < R; ++q) {
                const int lb = len[q];
                const int32_t *sb = start + q * n + lo;
                const double f = (p == q) ? 1.0 : 2.0;
                if (la == 4 && lb == 4)
                    quad_pair(4, 4, f, sa, sb, va + lo * 4, vb + lo * 4, cnt, M, C, out + lo);
                else
                    quad_pair(la, lb, f, sa, sb, va + lo * la, vb + lo * lb, cnt, M, C, out + lo);
                vb += n * lb;
            }
            va += n * la;
        }
    }
}

/* ------------------------------------------- dense rows sqrt(w) * B (rows x M) */

static void scatter(const int32_t *start, const double *val, const int32_t *len,
                    ptrdiff_t R, ptrdiff_t n, ptrdiff_t a, ptrdiff_t b,
                    const double *sw, ptrdiff_t M, double *D)
{
    memset(D, 0, (size_t)(b - a) * (size_t)M * sizeof(double));
    for (ptrdiff_t p = 0; p < R; ++p) {
        const int l = len[p];
        const int32_t *s = start + p * n;
        for (ptrdiff_t i = a; i < b; ++i)
            for (int e = 0; e < l; ++e)
                D[(i - a) * M + s[i] + e] = sw[i] * val[i * l + e];
        val += n * l;
    }
}

/* ================================================== Python binding (abi3) */

enum { RO = 0, RW = 1 };

static int get_buf(PyObject *o, Py_buffer *v, char kind, int rw, const char *name)
{
    if (PyObject_GetBuffer(o, v, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | (rw ? PyBUF_WRITABLE : 0)))
        return -1;
    const char *f = v->format ? v->format : "B";
    if (*f == '@' || *f == '=')
        ++f;
    const int ok = (kind == 'd') ? (*f == 'd' && v->itemsize == 8)
                                 : ((*f == 'i' || *f == 'l') && v->itemsize == 4);
    if (!ok || f[1] != '\0') {
        PyErr_Format(PyExc_TypeError, "%s: expected a C-contiguous %s array", name,
                     kind == 'd' ? "float64" : "int32");
        PyBuffer_Release(v);
        return -1;
    }
    return 0;
}

typedef struct {
    Py_buffer v[8];
    int n;
} Bufs;

static void release(Bufs *b)
{
    while (b->n > 0)
        PyBuffer_Release(&b->v[--b->n]);
}

/* returns the element count, or -1 with an exception set (buffers released) */
static ptrdiff_t take(Bufs *b, PyObject *o, char kind, int rw, const char *name)
{
    if (get_buf(o, &b->v[b->n], kind, rw, name)) {
        release(b);
        return -1;
    }
    const Py_buffer *v = &b->v[b->n++];
    return v->len / v->itemsize;
}

#define PTR(b, i, T) ((T *)(b).v[i].buf)

/* start (R x n), val (n * sum(len)), len (R): shared by every design kernel */
typedef struct {
    const int32_t *start, *len;
    const double *val;
    ptrdiff_t R, n;
} Runs;

static int take_runs(Bufs *b, PyObject *start, PyObject *val, PyObject *len, Py_ssize_t n,
                     Py_ssize_t a, Py_ssize_t e, Runs *r)
{
    const ptrdiff_t cs = take(b, start, 'i', RO, "start");
    if (cs < 0)
        return -1;
    const ptrdiff_t cv = take(b, val, 'd', RO, "val");
    if (cv < 0)
        return -1;
    const ptrdiff_t R = take(b, len, 'i', RO, "len");
    if (R < 0)
        return -1;
    const int32_t *l = PTR(*b, 2, int32_t);
    ptrdiff_t K = 0;
    int ok = (n >= 0 && a >= 0 && a <= e && e <= n && cs == R * n);
    for (ptrdiff_t p = 0; p < R; ++p) {
        ok = ok && l[p] >= 1 && l[p] <= OG_MAX_ORDER + 1;
        K += l[p];
    }
    if (!ok || cv != n * K) {
        PyErr_SetString(PyExc_ValueError, "inconsistent run buffers");
        release(b);
        return -1;
    }
    r->start = PTR(*b, 0, int32_t);
    r->val = PTR(*b, 1, double);
    r->len = l;
    r->R = R;
    r->n = n;
    return 0;
}

static PyObject *bad_size(Bufs *b, const char *what)
{
    PyErr_Format(PyExc_ValueError, "wrong size for %s", what);
    release(b);
    return NULL;
}

static PyObject *py_basis(PyObject *self, PyObject *args)
{
    PyObject *ox, *os, *ov;
    double lo, hi;
    int cells, p, periodic, col0;
    Bufs b = {.n = 0};
    (void)self;
    if (!PyArg_ParseTuple(args, "OddiiiiOO", &ox, &lo, &hi, &cells, &p, &periodic, &col0, &os, &ov))
        return NULL;
    if (p < 0 || p > OG_MAX_ORDER || cells < 1 || col0 < 0)
        return PyErr_Format(PyExc_ValueError, "unsupported basis: order %d, %d cells", p, cells);
    const ptrdiff_t n = take(&b, ox, 'd', RO, "x");
    if (n < 0)
        return NULL;
    const ptrdiff_t cs = take(&b, os, 'i', RW, "start");
    if (cs < 0)
        return NULL;
    const ptrdiff_t cv = take(&b, ov, 'd', RW, "val");
    if (cv < 0)
        return NULL;
    if (cs != n || cv != n * (p + 1))
        return bad_size(&b, "start/val");
    Py_BEGIN_ALLOW_THREADS
    basis(PTR(b, 0, double), n, lo, hi, cells, p, periodic, col0, PTR(b, 1, int32_t),
          PTR(b, 2, double));
    Py_END_ALLOW_THREADS
    release(&b);
    Py_RETURN_NONE;
}

static PyObject *py_gram(PyObject *self, PyObject *args)
{
    PyObject *os, *ov, *ol, *ow, *oz, *oN, *orr;
    Py_ssize_t n, a, e;
    Bufs b = {.n = 0};
    Runs r;
    (void)self;
    if (!PyArg_ParseTuple(args, "OOOnnnOOOO", &os, &ov, &ol, &n, &a, &e, &ow, &oz, &oN, &orr))
        return NULL;
    if (take_runs(&b, os, ov, ol, n, a, e, &r))
        return NULL;
    const ptrdiff_t cw = take(&b, ow, 'd', RO, "w2");
    if (cw < 0)
        return NULL;
    const ptrdiff_t cz = take(&b, oz, 'd', RO, "wz");
    if (cz < 0)
        return NULL;
    const ptrdiff_t cN = take(&b, oN, 'd', RW, "N");
    if (cN < 0)
        return NULL;
    const ptrdiff_t M = take(&b, orr, 'd', RW, "r");
    if (M < 0)
        return NULL;
    if (cw != n || cz != n || cN != M * M)
        return bad_size(&b, "w2/wz/N/r");
    Py_BEGIN_ALLOW_THREADS
    gram(r.start, r.val, r.len, r.R, n, a, e, PTR(b, 3, double), PTR(b, 4, double), M,
         PTR(b, 5, double), PTR(b, 6, double));
    Py_END_ALLOW_THREADS
    release(&b);
    Py_RETURN_NONE;
}

/* matvec(start, val, len, n, a, b, beta, out) / rmatvec(start, val, len, n, a, b, x, r) */
static PyObject *py_product(PyObject *args, int transpose)
{
    PyObject *os, *ov, *ol, *oi, *oo;
    Py_ssize_t n, a, e;
    Bufs b = {.n = 0};
    Runs r;
    if (!PyArg_ParseTuple(args, "OOOnnnOO", &os, &ov, &ol, &n, &a, &e, &oi, &oo))
        return NULL;
    if (take_runs(&b, os, ov, ol, n, a, e, &r))
        return NULL;
    const ptrdiff_t ci = take(&b, oi, 'd', RO, "input vector");
    if (ci < 0)
        return NULL;
    const ptrdiff_t co = take(&b, oo, 'd', RW, "output vector");
    if (co < 0)
        return NULL;
    if ((transpose ? ci : co) != n)
        return bad_size(&b, "the length-n vector");
    Py_BEGIN_ALLOW_THREADS
    if (transpose)
        rmatvec(r.start, r.val, r.len, r.R, n, a, e, PTR(b, 3, double), PTR(b, 4, double));
    else
        matvec(r.start, r.val, r.len, r.R, n, a, e, PTR(b, 3, double), PTR(b, 4, double));
    Py_END_ALLOW_THREADS
    release(&b);
    Py_RETURN_NONE;
}

static PyObject *py_matvec(PyObject *self, PyObject *args)
{
    (void)self;
    return py_product(args, 0);
}

static PyObject *py_rmatvec(PyObject *self, PyObject *args)
{
    (void)self;
    return py_product(args, 1);
}

/* quadform(start, val, len, n, a, b, C, out) / scatter(start, val, len, n, a, b, sw, D) */
static PyObject *py_quadform(PyObject *self, PyObject *args)
{
    PyObject *os, *ov, *ol, *oC, *oo;
    Py_ssize_t n, a, e, M;
    Bufs b = {.n = 0};
    Runs r;
    (void)self;
    if (!PyArg_ParseTuple(args, "OOOnnnOnO", &os, &ov, &ol, &n, &a, &e, &oC, &M, &oo))
        return NULL;
    if (take_runs(&b, os, ov, ol, n, a, e, &r))
        return NULL;
    const ptrdiff_t cC = take(&b, oC, 'd', RO, "C");
    if (cC < 0)
        return NULL;
    const ptrdiff_t co = take(&b, oo, 'd', RW, "out");
    if (co < 0)
        return NULL;
    if (M < 1 || cC != M * M || co != n)
        return bad_size(&b, "C/out");
    Py_BEGIN_ALLOW_THREADS
    quadform(r.start, r.val, r.len, r.R, n, a, e, M, PTR(b, 3, double), PTR(b, 4, double));
    Py_END_ALLOW_THREADS
    release(&b);
    Py_RETURN_NONE;
}

static PyObject *py_scatter(PyObject *self, PyObject *args)
{
    PyObject *os, *ov, *ol, *ow, *oD;
    Py_ssize_t n, a, e, M;
    Bufs b = {.n = 0};
    Runs r;
    (void)self;
    if (!PyArg_ParseTuple(args, "OOOnnnOnO", &os, &ov, &ol, &n, &a, &e, &ow, &M, &oD))
        return NULL;
    if (take_runs(&b, os, ov, ol, n, a, e, &r))
        return NULL;
    const ptrdiff_t cw = take(&b, ow, 'd', RO, "sw");
    if (cw < 0)
        return NULL;
    const ptrdiff_t cD = take(&b, oD, 'd', RW, "D");
    if (cD < 0)
        return NULL;
    if (M < 1 || cw != n || cD != (e - a) * M)
        return bad_size(&b, "sw/D");
    Py_BEGIN_ALLOW_THREADS
    scatter(r.start, r.val, r.len, r.R, n, a, e, PTR(b, 3, double), M, PTR(b, 4, double));
    Py_END_ALLOW_THREADS
    release(&b);
    Py_RETURN_NONE;
}

static PyMethodDef methods[] = {
    {"basis", py_basis, METH_VARARGS, "basis(x, lo, hi, cells, order, periodic, col0, start, val)"},
    {"gram", py_gram, METH_VARARGS, "gram(start, val, len, n, a, b, w2, wz, N, r)"},
    {"matvec", py_matvec, METH_VARARGS, "matvec(start, val, len, n, a, b, beta, out)"},
    {"rmatvec", py_rmatvec, METH_VARARGS, "rmatvec(start, val, len, n, a, b, x, r)"},
    {"quadform", py_quadform, METH_VARARGS, "quadform(start, val, len, n, a, b, C, M, out)"},
    {"scatter", py_scatter, METH_VARARGS, "scatter(start, val, len, n, a, b, sw, M, D)"},
    {NULL, NULL, 0, NULL}};

static int exec_module(PyObject *m)
{
    return PyModule_AddIntConstant(m, "MAX_ORDER", OG_MAX_ORDER);
}

static PyModuleDef_Slot slots[] = {
    {Py_mod_exec, (void *)exec_module},
#ifdef Py_GIL_DISABLED
    {Py_mod_gil, Py_MOD_GIL_NOT_USED},
#endif
    {0, NULL}};

static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_kernels",
                                    "Uniform B-spline kernels for origam.", 0,
                                    methods, slots, NULL, NULL, NULL};

PyMODINIT_FUNC PyInit__kernels(void)
{
    return PyModuleDef_Init(&module);
}
```

Patch de `pyproject.toml` :

```diff
diff --git a/pyproject.toml b/pyproject.toml
--- a/pyproject.toml
+++ b/pyproject.toml
@@ -65,6 +65,7 @@ include = ["origam*"]    # Only find 'origam' packages
 
 [tool.setuptools.package-data]
 origam = [
+  "_kernels.c",
   "**/*.csv",
   "**/*.csv.gz",
   "**/*.txt",
```

Nouveau fichier `setup.py` :

```python file=setup.py
"""Build the optional C kernels; every other setting lives in pyproject.toml."""

import sys
import sysconfig

from setuptools import Extension, setup

# The free-threaded builds have no stable ABI: they get a version-specific wheel.
FREE_THREADED = bool(sysconfig.get_config_var("Py_GIL_DISABLED"))
MSVC = sys.platform == "win32"

kernels = Extension(
    "origam._kernels",
    sources=["origam/_kernels.c"],
    define_macros=[] if FREE_THREADED else [("Py_LIMITED_API", "0x030B0000")],
    py_limited_api=not FREE_THREADED,
    extra_compile_args=["/O2", "/std:c11"] if MSVC else ["-std=c11", "-O3"],
    # a missing compiler must not break `pip install git+...`: the NumPy
    # fallback in origam/_design.py takes over
    optional=True,
)

setup(
    ext_modules=[kernels],
    options=({} if FREE_THREADED else {"bdist_wheel": {"py_limited_api": "cp311"}}),
)
```

### Annexe P-004 — Bases de confusion

Branche `fix/confound-bases`, retour à [l'ADR-004](#adr-004--corriger-les-bases-de-confusion-et-les-p-values).

**Tests, à appliquer en premier**

Nouveau fichier `origam/tests/test_confounded_models.py` :

```python file=origam/tests/test_confounded_models.py
"""Statistics of models whose terms can explain each other.

``s(0) + te(0, 1) + s(1)`` or ``l(0) + te(0, 1)`` contain directions that
several terms share exactly: rounding decides everything the code does not.
"""

import numpy as np
import pytest

from origam import LinearGAM, s, te


def data(seed, n=300):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 1, (n, 2))
    return rng, X, np.sin(6 * X[:, 1]) + rng.normal(0, 0.3, n)


def exact_confounds(gam, X):
    """Per-term confound bases from least-squares residuals of the design."""
    A = gam._modelmat(X).toarray()
    d = np.linalg.norm(A, axis=0)
    d[d == 0] = 1.0
    A = A / d
    bases = []
    for i in range(len(gam.terms)):
        own = np.asarray(gam.terms.get_coef_indices(i))
        rest = np.setdiff1d(np.arange(A.shape[1]), own)
        fitted = np.linalg.lstsq(A[:, rest], A[:, own], rcond=1e-9)[0]
        residual = A[:, own] - A[:, rest] @ fitted
        ev, U = np.linalg.eigh(residual.T @ residual)
        Z = U[:, ev <= 0.08]
        bases.append(np.linalg.qr(Z / d[own, None])[0] if Z.shape[1] else None)
    return bases


@pytest.mark.parametrize("seed", range(4))
def test_confound_bases_are_those_of_the_design(seed):
    """Main effects plus tensor: a pseudo-inverse of the other terms' Gram
    tilted these subspaces by 1e-3, enough to turn a p-value around."""
    _, X, y = data(seed, 400)
    terms = s(0, n_splines=8 + seed) + te(0, 1, n_splines=[6, 5]) + s(1, n_splines=8)
    gam = LinearGAM(terms).fit(X, y)
    for found, exact in zip(gam.statistics_["confound_bases"], exact_confounds(gam, X)):
        if exact is None:
            assert found is None
            continue
        assert found.shape == exact.shape
        assert np.linalg.norm(found - exact @ (exact.T @ found), 2) < 1e-6
```

**Code**

Patch de `origam/origam.py` :

```diff
diff --git a/origam/origam.py b/origam/origam.py
--- a/origam/origam.py
+++ b/origam/origam.py
@@ -1410,42 +1410,38 @@ class GAM(Core, MetaTermMixin):
         of is treated as untestable. Measured on the X1b fixtures
         (n=300): flagged directions at 0.046-0.052, kept directions at
         >= 0.124 (~1.6x margin on each side); fully-confounded 1x1
-        blocks land at ~1e-16. The Gram squares the QR factor's
-        condition number, so for kappa(R) ~> ~1e7 the verdict can
-        misclassify silently in either direction (designs that
-        ill-conditioned are outside the supported envelope); below
-        that, misclassification is absent in practice, and where it
-        occurs at all it is overwhelmingly conservative (a testable
-        direction dropped, p inflated).
+        blocks land at ~1e-16. The spectra are read off the inverse of
+        the R factor itself, never off a pseudo-inverse of N_rr: near
+        confounds among the *other* terms sit right at a pseudo-inverse
+        cut-off, and a wrong rank there corrupts the verdict.
         Terms without a confound map to None, leaving their statistics
         untouched.
         """
-        N = R.T @ R
-        d = np.sqrt(np.diag(N).clip(min=np.finfo(float).tiny))
-        d_inv = 1.0 / d
-        N_eq = N * d_inv[:, None] * d_inv[None, :]
-        all_idx = np.arange(N.shape[0])
+        m = R.shape[1]
+        d = np.linalg.norm(R, axis=0)
+        d_inv = 1.0 / np.where(d > 0, d, 1.0)
+        # One factorization for all the terms: the residualized information of
+        # term i is the inverse of the i-th diagonal block of (R'R)^-1 = K K',
+        # so its eigenvalues are 1 / sv^2 with sv the singular values of the rows
+        # K_i. The 1e-8 ridge (1e-16 on the Gram scale) keeps K finite: an
+        # exactly confounded direction shows up as sv ~ 1e8.
+        ridged = np.linalg.qr(np.vstack([R * d_inv, 1e-8 * np.eye(m)]), mode="r")
+        K = sp.linalg.solve_triangular(ridged, np.eye(m), check_finite=False)
         bases = []
-        for term_i in range(len(self.terms)):
-            idxs = self.terms.get_coef_indices(term_i)
-            rest = np.setdiff1d(all_idx, idxs)
-            if len(rest) == 0:
+        stop = 0
+        for term in self.terms:
+            start, stop = stop, stop + term.n_coefs
+            if stop - start == m:  # a single term: nothing to confound it with
                 bases.append(None)
                 continue
-            N_ii = N_eq[np.ix_(idxs, idxs)]
-            N_ir = N_eq[np.ix_(idxs, rest)]
-            N_rr = N_eq[np.ix_(rest, rest)]
-            M = N_ii - N_ir.dot(np.linalg.pinv(N_rr)).dot(N_ir.T)
-            M = (M + M.T) / 2.0
-            ev, U = np.linalg.eigh(M)
-            Z = U[:, ev <= 0.08]
+            U, sv, _ = np.linalg.svd(K[start:stop], full_matrices=False)
+            Z = U[:, sv**-2.0 <= 0.08]
             if not Z.shape[1]:
                 bases.append(None)
                 continue
             # congruent map back: v_orig in null(M_orig) iff D v in
             # null(M_eq), with M_orig = D M_eq D
-            Z_orig = Z * d_inv[idxs, None]
-            q, _ = np.linalg.qr(Z_orig)
+            q, _ = np.linalg.qr(Z * d_inv[start:stop, None])
             bases.append(q)
         return bases
 
@@ -2635,7 +2631,12 @@ class GAM(Core, MetaTermMixin):
             # score silently drops those directions while the reference
             # df stays at the arithmetic rank - a conservative bias,
             # never a false positive
-            score = float(c_est @ np.linalg.pinv(LV) @ c_est)
+            # rcond just above rounding: a direction whose variance is noise
+            # (~1e-15 relative) would otherwise dominate the score
+            LV = (LV + LV.T) / 2.0
+            score = float(
+                c_est @ np.linalg.pinv(LV, rcond=1e-13, hermitian=True) @ c_est
+            )
 
         # compute p-values
         if self.distribution._known_scale:
```

### Annexe P-005 — Statistiques robustes

Branche `fix/statistics`, retour à [l'ADR-005](#adr-005--des-statistiques-calculées-une-fois-et-insensibles-à-larrondi).

**Tests, à appliquer en premier**

Nouveau fichier `origam/tests/test_statistics_rounding.py` :

```python file=origam/tests/test_statistics_rounding.py
"""Statistics that must not hang on the last bit, nor be computed twice."""

import numpy as np
import pytest

from origam import LinearGAM, PoissonGAM, l, s, te
from origam.origam import GAM


def data(seed, n=300):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 1, (n, 2))
    return rng, X, np.sin(6 * X[:, 1]) + rng.normal(0, 0.3, n)


def test_standard_errors_are_never_nan():
    """An exactly confounded coefficient has a zero variance, up to a
    rounding error of either sign."""
    for seed in range(40):
        rng, X, y = data(seed)
        lam = float(10 ** rng.uniform(-2, 3))
        gam = LinearGAM(s(0, lam=lam) + l(0, lam=lam)).fit(X, y)
        assert np.isfinite(gam.statistics_["se"]).all(), f"seed {seed}"


def test_reml_does_not_depend_on_the_order_of_the_rows():
    """The determinant of a singular matrix is noise: inf, or a number, but
    the same one whatever the rounding."""
    for seed in range(8):
        rng, X, y = data(seed)
        order = rng.permutation(len(y))
        terms = s(1) + te(0, 1, n_splines=6) + l(1)
        one = LinearGAM(terms).fit(X, y).statistics_["REML"]
        other = LinearGAM(terms).fit(X[order], y[order]).statistics_["REML"]
        assert one == pytest.approx(other, rel=1e-8), f"seed {seed}"


def test_the_likelihood_of_the_model_is_computed_once(monkeypatch):
    """AIC, AICc, pseudo R2 and loglikelihood share one evaluation; the
    second one is the null model of the pseudo R2."""
    rng, X, y = data(0)
    calls = []
    original = GAM._loglikelihood
    monkeypatch.setattr(
        GAM,
        "_loglikelihood",
        lambda self, *args, **kw: calls.append(1) or original(self, *args, **kw),
    )
    LinearGAM(s(0)).fit(X, y)
    assert len(calls) == 2


def test_the_statistics_of_a_glm_are_unchanged():
    """The shared evaluation must be the one of the model, not of the null."""
    rng, X, y = data(0)
    counts = rng.poisson(np.exp(y))
    gam = PoissonGAM(s(0) + s(1)).fit(X, counts)
    loglik = gam.loglikelihood(X, counts)
    edof = gam.statistics_["edof"]
    assert gam.statistics_["loglikelihood"] == pytest.approx(loglik)
    assert gam.statistics_["AIC"] == pytest.approx(-2 * loglik + 2 * edof)
    null = PoissonGAM(l(0, lam=1e12)).fit(X, counts)
    mcfadden = 1 - loglik / null.statistics_["loglikelihood"]
    assert gam.statistics_["pseudo_r2"]["McFadden"] == pytest.approx(mcfadden, rel=1e-3)
```

**Code**

Patch de `origam/origam.py` :

```diff
diff --git a/origam/origam.py b/origam/origam.py
--- a/origam/origam.py
+++ b/origam/origam.py
@@ -2213,19 +2213,24 @@ class GAM(Core, MetaTermMixin):
             )
         self.statistics_["scale"] = self.distribution.scale
         self.statistics_["cov"] = cov_base * self.distribution.scale**2
-        self.statistics_["se"] = self.statistics_["cov"].diagonal() ** 0.5
+        # exactly confounded coefficients have a zero variance, up to a
+        # rounding error of either sign
+        self.statistics_["se"] = self.statistics_["cov"].diagonal().clip(min=0) ** 0.5
         self.statistics_["confound_bases"] = (
             confound_bases if confound_bases is not None else [None] * len(self.terms)
         )
-        self.statistics_["AIC"] = self._estimate_AIC(y=y, mu=mu, weights=weights)
+        loglik = self._loglikelihood(y, mu, weights=weights)
+        self.statistics_["AIC"] = self._estimate_AIC(
+            y=y, mu=mu, weights=weights, loglik=loglik
+        )
         self.statistics_["AICc"] = self._estimate_AICc(y=y, mu=mu, weights=weights)
         self.statistics_["pseudo_r2"] = self._estimate_r2(
-            y=y, mu=mu, weights=weights, offset=offset
+            y=y, mu=mu, weights=weights, offset=offset, loglik=loglik
         )
         self.statistics_["GCV"], self.statistics_["UBRE"] = self._estimate_GCV_UBRE(
-            modelmat=modelmat, y=y, weights=weights, gamma=self.gamma, offset=offset
+            y=y, weights=weights, gamma=self.gamma, mu=mu
         )
-        self.statistics_["loglikelihood"] = self._loglikelihood(y, mu, weights=weights)
+        self.statistics_["loglikelihood"] = loglik
         self.statistics_["deviance"] = self.distribution.deviance(
             y=y, mu=mu, weights=weights
         ).sum()
@@ -2237,7 +2242,7 @@ class GAM(Core, MetaTermMixin):
         )
         self.statistics_["p_values"] = self._estimate_p_values()
 
-    def _estimate_AIC(self, y, mu, weights=None):
+    def _estimate_AIC(self, y, mu, weights=None, loglik=None):
         """
         Estimate the Akaike Information Criterion.
 
@@ -2258,8 +2263,10 @@ class GAM(Core, MetaTermMixin):
         estimated_scale = not (
             self.distribution._known_scale
         )  # if we estimate the scale, that adds 2 dof
+        if loglik is None:
+            loglik = self._loglikelihood(y=y, mu=mu, weights=weights)
         return (
-            -2 * self._loglikelihood(y=y, mu=mu, weights=weights)
+            -2 * loglik
             + 2 * self.statistics_["edof"]
             + 2 * estimated_scale
         )
@@ -2292,7 +2299,9 @@ class GAM(Core, MetaTermMixin):
             y.shape[0] - edof - 2
         )
 
-    def _estimate_r2(self, X=None, y=None, mu=None, weights=None, offset=None):
+    def _estimate_r2(
+        self, X=None, y=None, mu=None, weights=None, offset=None, loglik=None
+    ):
         """
         Estimate some pseudo R^2 values.
 
@@ -2332,7 +2341,9 @@ class GAM(Core, MetaTermMixin):
         full_d = self.distribution.deviance(y=y, mu=mu, weights=weights)
 
         null_ll = self._loglikelihood(y=y, mu=null_mu, weights=weights)
-        full_ll = self._loglikelihood(y=y, mu=mu, weights=weights)
+        full_ll = loglik
+        if full_ll is None:
+            full_ll = self._loglikelihood(y=y, mu=mu, weights=weights)
 
         r2 = OrderedDict()
         r2["explained_deviance"] = 1.0 - full_d.sum() / null_d.sum()
@@ -2454,13 +2465,20 @@ class GAM(Core, MetaTermMixin):
         else:
             Lam = p_vals[:0]  # exactly unpenalized: no Occam term
 
-        sign, logdet_A = np.linalg.slogdet(A)
+        # a singular A has no determinant, only rounding noise of either sign:
+        # decide on the condition number of the unit-diagonal matrix
+        d = np.sqrt(np.diag(A).clip(min=np.finfo(float).tiny))
+        A = A / d / d[:, None]
+        spectrum = np.linalg.eigvalsh(A)
+        if spectrum[0] <= 1e-13 * spectrum[-1]:
+            return np.inf
+        logdet_A = np.log(spectrum).sum() + 2.0 * np.log(d).sum()
         # pyGAM's statistics deviance is scaled by the estimated phi
         # (= scale**2 for Gaussian); the criterion uses the phi = 1
         # convention, for which the determinant terms are derived
         data_part = deviance * scale**2
         reml = data_part + beta_P_beta + logdet_A - np.log(Lam).sum()
-        if sign <= 0 or not np.isfinite(reml):
+        if not np.isfinite(reml):
             # fail closed for a minimization criterion without killing
             # the fit: rank-deficient designs keep finite statistics
             # elsewhere (svd-mask convention)
@@ -2476,6 +2494,7 @@ class GAM(Core, MetaTermMixin):
         add_scale=True,
         weights=None,
         offset=None,
+        mu=None,
     ):
         """
         Generalized Cross Validation and Un-Biased Risk Estimator.
@@ -2521,16 +2540,16 @@ class GAM(Core, MetaTermMixin):
                 f"gamma scaling should be greater than 1, but found gamma = {gamma}"
             )
 
-        if modelmat is None:
-            modelmat = self._modelmat(X)
-
         if weights is None:
             weights = np.ones_like(y).astype("float64")
 
-        lp = self._linear_predictor(modelmat=modelmat)
-        if offset is not None:
-            lp = lp + offset
-        mu = self.link.mu(lp, self.distribution)
+        if mu is None:
+            if modelmat is None:
+                modelmat = self._modelmat(X)
+            lp = self._linear_predictor(modelmat=modelmat)
+            if offset is not None:
+                lp = lp + offset
+            mu = self.link.mu(lp, self.distribution)
         n = y.shape[0]
         edof = self.statistics_["edof"]
 
```

### Annexe P-006 — Base et contrainte

Branche `perf/basis-runs`, retour à [l'ADR-006](#adr-006--la-base-et-la-contrainte-en-temps-linéaire).

**Tests, à appliquer en premier**

Patch de `origam/tests/test_basis_impl.py` :

```diff
diff --git a/origam/tests/test_basis_impl.py b/origam/tests/test_basis_impl.py
--- a/origam/tests/test_basis_impl.py
+++ b/origam/tests/test_basis_impl.py
@@ -1,9 +1,9 @@
-"""_basis_impl flag: scipy BSpline.design_matrix path (M3-06, #408).
+"""_basis_impl flag: the three evaluations of the basis agree (M3-06, #408).
 
-The default "deboor" implementation is unchanged. The "scipy" path uses
-scipy.interpolate.BSpline.design_matrix (C) for in-range points and the
-de Boor core for extrapolated points, so outputs are equivalent on the
-interpolation region and extrapolation behaves identically.
+"deboor" is the historical implementation and the reference here. The
+"scipy" path uses scipy.interpolate.BSpline.design_matrix (C) for in-range
+points and the de Boor core for extrapolated points. The default "runs"
+path only computes the order + 1 non-zeros of every row.
 """
 
 import numpy as np
@@ -104,6 +104,20 @@ def test_scipy_path_fit_equivalence(monkeypatch):
     assert np.max(np.abs(pred_a - pred_b)) / pred_scale < 1e-6
 
 
+@pytest.mark.parametrize("periodic", [False, True])
+@pytest.mark.parametrize("order", range(6))
+def test_runs_match_deboor(order, periodic):
+    rng = np.random.default_rng(order)
+    knots = np.array([-2.0, 3.0])
+    x = np.r_[knots, np.linspace(-2, 3, 13), rng.uniform(-4, 5, 400)]
+    kwargs = {"n_splines": 12, "spline_order": order, "periodic": periodic}
+    expected = b_spline_basis(x, knots, impl="deboor", **kwargs)
+    got = b_spline_basis(x, knots, impl="runs", **kwargs)
+    assert got.shape == expected.shape
+    assert got.indices.dtype == np.int32
+    np.testing.assert_allclose(got.toarray(), expected.toarray(), atol=1e-12)
+
+
 def test_unknown_impl_raises():
     with pytest.raises(ValueError, match="basis implementation"):
         b_spline_basis(np.linspace(0, 1, 10), np.array([0.0, 1.0]), impl="torch")
@@ -113,7 +127,7 @@ def test_empty_input_returns_empty_basis(monkeypatch):
     """b_spline_basis([]) must return an (0, m) basis, not crash on the
     assembly (post-m3 follow-up; unreachable via fit, which validates
     sample counts)."""
-    for impl in ("deboor", "scipy"):
+    for impl in ("runs", "deboor", "scipy"):
         monkeypatch.setattr(utils, "_basis_impl", impl)
         for periodic in (True, False):
             basis = b_spline_basis(
```

Nouveau fichier `origam/tests/test_design.py` :

```python file=origam/tests/test_design.py
"""The structured design X = B T against the sparse model matrix it replaces."""

import numpy as np

from origam._design import sum_to_zero


def test_sum_to_zero_is_compact():
    """int32 indices (int64 would spread to the model matrix) and no
    explicit zeros (they make Z'PZ dense)."""
    c = np.array([1.0, 0.0, 3.0, 0.0, 2.0])
    Z = sum_to_zero(c)
    assert Z.indices.dtype == np.int32
    assert Z.indptr.dtype == np.int32
    assert Z.nnz == 4 + 2
    np.testing.assert_allclose(c @ Z.toarray(), 0.0, atol=1e-15)


def test_sum_to_zero_pivot_ignores_rounding():
    """Symmetric data tie several columns: the choice of the pivot, hence the
    meaning of every coefficient, must not hang on the last bit."""
    c = np.array([1.0, 2.0, 2.0, 1.0])
    noisy = c * (1 + np.array([0, 0, 4, 0]) * np.finfo(float).eps)
    assert np.array_equal(
        sum_to_zero(c).toarray() != 0, sum_to_zero(noisy).toarray() != 0
    )
```

**Code**

Nouveau fichier `origam/_design.py` :

```python file=origam/_design.py
"""The model matrix kept as short runs of non-zeros instead of a sparse matrix.

A row of a cubic spline has 4 consecutive non-zeros. The sum-to-zero
transform destroys that structure (it doubles the density of the design), so
the raw basis B is kept and the transform T is applied to the small products:

    X = B T        X'WX = T' (B'WB) T        X beta = B (T beta)

The heavy loops live in origam/_kernels.c; origam/_kernels_py.py is the
drop-in NumPy version.
"""

import os

import numpy as np
import scipy as sp

from origam import _kernels_py

try:
    if os.environ.get("ORIGAM_DISABLE_NATIVE"):
        raise ImportError("native kernels disabled by ORIGAM_DISABLE_NATIVE")
    from origam import _kernels
except ImportError:
    _kernels = None

KERNELS = _kernels if _kernels is not None else _kernels_py

ROWS = 16_384  # rows evaluated at once


def spline_runs(x, edge_knots, n_splines, order, periodic):
    """(start, val) of one spline run; raw columns: see raw_columns()."""
    lo, hi = np.sort(np.asarray(edge_knots, dtype=float))[[0, -1]]
    x = np.ascontiguousarray(x, dtype=float)
    start = np.empty(len(x), dtype=np.int32)
    val = np.empty(len(x) * (order + 1))
    cells = n_splines if periodic else n_splines - order
    kernels = KERNELS if order <= KERNELS.MAX_ORDER else _kernels_py
    kernels.basis(x, lo, hi, cells, order, int(periodic), 0, start, val)
    return start, val.reshape(len(x), order + 1)


def raw_columns(n_splines, order, periodic):
    """Raw width of a spline: a periodic basis is stored unwrapped."""
    return n_splines + order * periodic


def fold(n_splines, order, periodic):
    """Maps the unwrapped periodic columns back onto n_splines columns."""
    if not (periodic and order):
        return sp.sparse.eye_array(n_splines, format="csc")
    raw = np.arange(n_splines + order, dtype=np.int32)
    return sp.sparse.csc_array(
        (np.ones(len(raw)), (raw, raw % n_splines)), shape=(len(raw), n_splines)
    )


def column_sums(x, edge_knots, n_splines, order, periodic):
    """B' 1 for one spline, evaluated by blocks: O(n), no matrix."""
    total = np.zeros(raw_columns(n_splines, order, periodic))
    length = np.array([order + 1], dtype=np.int32)
    kernels = KERNELS if order <= KERNELS.MAX_ORDER else _kernels_py
    for lo in range(0, len(x), ROWS):
        start, val = spline_runs(
            x[lo : lo + ROWS], edge_knots, n_splines, order, periodic
        )
        n = len(start)
        kernels.rmatvec(start[None], val, length, n, 0, n, np.ones(n), total)
    return fold(n_splines, order, periodic).T @ total


def sum_to_zero(c):
    """Sparse basis of the null space of c' (pivot absorption, #530).

    Column j is e_j - (c_j / c_p) e_p. The pivot is the first entry within
    1e-9 of max|c|: on symmetric data several entries tie up to rounding, and
    a bare argmax would let the kernel or the CPU choose the parametrization.
    """
    c = np.asarray(c, dtype=float).ravel()
    norm = np.linalg.norm(c)
    if not np.isfinite(norm) or norm == 0.0:
        raise ValueError(
            "degenerate sum-to-zero constraint direction: the basis columns sum to zero"
        )
    c = c / norm
    size = np.abs(c)
    p = int(np.argmax(size >= size.max() * (1 - 1e-9)))
    # int32 on purpose: int64 indices here would spread to the whole model matrix
    keep = np.delete(np.arange(len(c), dtype=np.int32), p)
    j = np.arange(len(c) - 1, dtype=np.int32)
    Z = sp.sparse.csc_array(
        (
            np.r_[np.ones(len(j)), -c[keep] / c[p]],
            (np.r_[keep, np.full(len(j), p, dtype=np.int32)], np.r_[j, j]),
        ),
        shape=(len(c), len(j)),
    )
    Z.eliminate_zeros()  # empty basis columns: keep Z' P Z sparse (#294)
    return Z
```

Patch de `origam/terms.py` :

```diff
diff --git a/origam/terms.py b/origam/terms.py
--- a/origam/terms.py
+++ b/origam/terms.py
@@ -13,6 +13,7 @@ import scipy as sp
 # coefficient count
 MAX_FACTOR_BY_LEVELS = 1000
 
+from origam import _design
 from origam.core import Core, nice_repr
 from origam.penalties import CONSTRAINTS, PENALTIES
 
@@ -1196,23 +1197,16 @@ class SplineTerm(Term):
         a dense Householder basis materializes O(m^2) memory). The
         constraint direction is computed from the sparse column sums
         (O(nnz), never densifying the raw basis)."""
-        c = np.asarray(self._raw_columns(X, verbose=verbose).sum(axis=0)).ravel()
-        c = c.astype(float)
-        norm = np.linalg.norm(c)
-        if not np.isfinite(norm) or norm == 0.0:
-            raise ValueError(
-                "degenerate sum-to-zero constraint direction: the basis "
-                "columns sum to zero"
-            )
-        c /= norm
-        m = len(c)
-        p = int(np.argmax(np.abs(c)))
-        Z = sp.sparse.lil_array((m, m - 1))
-        cols = [j for j in range(m) if j != p]
-        for out_j, j in enumerate(cols):
-            Z[j, out_j] = 1.0
-            Z[p, out_j] = -c[j] / c[p]
-        return sp.sparse.csc_array(Z)
+        return _design.sum_to_zero(self._column_sums(X))
+
+    def _column_sums(self, X):
+        """Column sums of the plain basis over the term's own rows."""
+        x = dense_col(X[:, self.feature])
+        if self.by_level is not None:  # factor level: its rows only
+            x = x[dense_col(X[:, self.by]) == self.by_level]
+        return _design.column_sums(
+            x, self.edge_knots_, self.n_splines, self.spline_order, self.basis == "cp"
+        )
 
     def _raw_columns(self, X, verbose=False):
         """The term's basis before the sum-to-zero transform."""
@@ -1824,29 +1818,11 @@ class TensorTerm(SplineTerm, MetaTermMixin):
         - the kron of the marginal constant representations (each
         marginal's column-sum direction). O(prod(m_i)) memory via the
         2-nonzero-per-column form."""
-        c_factors = []
+        c = np.ones(1)
         for term in self._terms:
-            c_i = np.asarray(term._raw_columns(X, verbose=False).sum(axis=0)).ravel()
-            c_i = c_i.astype(float)
-            norm = np.linalg.norm(c_i)
-            if not np.isfinite(norm) or norm == 0.0:
-                raise ValueError(
-                    "degenerate sum-to-zero constraint direction: the "
-                    "basis columns sum to zero"
-                )
-            c_i /= norm
-            c_factors.append(c_i)
-        c = c_factors[0]
-        for c_i in c_factors[1:]:
-            c = np.kron(c, c_i)
-        m = len(c)
-        p = int(np.argmax(np.abs(c)))
-        Z = sp.sparse.lil_array((m, m - 1))
-        cols = [j for j in range(m) if j != p]
-        for out_j, j in enumerate(cols):
-            Z[j, out_j] = 1.0
-            Z[p, out_j] = -c[j] / c[p]
-        return sp.sparse.csc_array(Z)
+            c_i = term._column_sums(X)
+            c = np.kron(c, c_i / np.linalg.norm(c_i))
+        return _design.sum_to_zero(c)
 
     def build_columns(self, X, verbose=False):
         """Construct the model matrix columns for the term.
```

Patch de `origam/utils.py` :

```diff
diff --git a/origam/utils.py b/origam/utils.py
--- a/origam/utils.py
+++ b/origam/utils.py
@@ -719,10 +719,11 @@ def gen_edge_knots(data, dtype, verbose=True):
 
 
 # which implementation builds the B-spline basis (M3-06, #408):
+#   "runs"   - order + 1 local values per row (C kernel or NumPy twin)
 #   "deboor" - vectorized De Boor recursion in numpy (historical)
 #   "scipy"  - C scipy.interpolate.BSpline.design_matrix for in-range
 #              points, De Boor core for extrapolated ones
-_basis_impl = "deboor"
+_basis_impl = "runs"
 
 
 def _deboor_basis_core(x, aug_knots, spline_order, periodic):
@@ -844,11 +845,12 @@ def b_spline_basis(
     verbose : bool, default: True
         whether to print warnings
     impl : str, optional (default: None)
-        basis implementation: 'deboor' (the historical vectorized numpy
+        basis implementation: 'runs' (order + 1 local values per row, the
+        default), 'deboor' (the historical vectorized numpy
         recursion) or 'scipy' (C ``scipy.interpolate.BSpline.design_matrix``
         for in-range points, De Boor core for extrapolated ones - outputs
         are equivalent, extrapolation included). None uses the module-level
-        ``_basis_impl`` default ('deboor').
+        ``_basis_impl`` default ('runs').
 
     Returns
     -------
@@ -905,9 +907,10 @@ def b_spline_basis(
     aug_knots[-1] += 1e-9  # want last knot inclusive
 
     impl = _basis_impl if impl is None else impl
-    if impl not in ("deboor", "scipy"):
+    if impl not in ("runs", "deboor", "scipy"):
         raise ValueError(
-            f"unknown basis implementation {impl!r}: use 'deboor' or 'scipy'"
+            f"unknown basis implementation {impl!r}: "
+            "use 'runs', 'deboor' or 'scipy'"
         )
 
     if len(x) == 0:
@@ -917,7 +920,28 @@ def b_spline_basis(
             return sp.sparse.csc_array((0, columns))
         return np.zeros((0, columns))
 
-    if impl == "deboor":
+    if impl == "runs":
+        from origam import _design
+
+        # x is already rescaled to [0, 1]
+        columns = n_splines - spline_order * periodic
+        start, val = _design.spline_runs(
+            x, (0.0, 1.0), columns, spline_order, periodic
+        )
+        width = spline_order + 1
+        cols = start[:, None] + np.arange(width, dtype=np.int32)
+        bases = sp.sparse.csr_array(
+            (
+                val.ravel(),
+                cols.ravel(),
+                np.arange(0, val.size + 1, width, dtype=np.int32),
+            ),
+            shape=(len(x), _design.raw_columns(columns, spline_order, periodic)),
+        )
+        if periodic and spline_order:
+            bases = bases @ _design.fold(columns, spline_order, periodic)
+        bases = bases.tocsc()
+    elif impl == "deboor":
         bases = _deboor_basis_core(x, aug_knots, spline_order, periodic)
     else:
         # C implementation for in-range points (#408); extrapolated points
```

### Annexe P-007 — `Design` et prédiction

Branche `perf/predict-design`, retour à [l'ADR-007](#adr-007--design-et-son-premier-client--la-prédiction).

**Tests, à appliquer en premier**

Patch de `origam/tests/test_design.py` :

```diff
diff --git a/origam/tests/test_design.py b/origam/tests/test_design.py
--- a/origam/tests/test_design.py
+++ b/origam/tests/test_design.py
@@ -1,8 +1,113 @@
 """The structured design X = B T against the sparse model matrix it replaces."""
 
+import tracemalloc
+
 import numpy as np
+import pytest
+
+from origam import LinearGAM, f, l, s, te, ti
+from origam._design import Design, sum_to_zero
+
+MODELS = {
+    "splines": s(0) + s(1, n_splines=7),
+    "orders": s(0, spline_order=0, n_splines=6)
+    + s(1, spline_order=1)
+    + s(2, spline_order=4),
+    "periodic": s(0, basis="cp") + s(1, basis="cp", n_splines=5),
+    "linear and factor": l(0) + f(3) + s(1),
+    "by numeric": s(0, by=1) + s(2),
+    "by factor": s(0, by=3, by_dtype="factor") + l(1),
+    "tensor": te(0, 1, n_splines=6) + s(2),
+    "tensor of three": te(0, 1, 2, n_splines=[5, 4, 6]),
+    "tensor periodic": te(s(0, basis="cp", n_splines=6), l(1)),
+    "tensor by": te(0, 1, by=2, n_splines=5),
+    "interaction": s(0) + s(1) + ti(0, 1, n_splines=6),
+    "constraints": s(0, constraints="monotonic_inc") + s(1, constraints="convex"),
+}
+models = pytest.mark.parametrize("terms", MODELS.values(), ids=MODELS)
+
+
+def data(n=900):
+    rng = np.random.default_rng(0)
+    X = rng.uniform(0, 1, (n, 4))
+    X[:, 3] = rng.integers(0, 5, n)
+    return rng, X, np.sin(6 * X[:, 0]) + X[:, 1] + rng.normal(0, 0.1, n)
+
+
+@models
+def test_design_matches_the_model_matrix(terms):
+    rng, X, y = data()
+    gam = LinearGAM(terms).fit(X, y)
+    X[:, :3] = rng.uniform(-0.2, 1.3, (len(X), 3))  # extrapolation included
+    mm = gam._modelmat(X).toarray()
+    design = Design(gam.terms, X, rows=200)
+    m = mm.shape[1]
+    beta, cov = rng.normal(size=m), np.eye(m) + 0.1
+    assert design.shape == mm.shape
+    np.testing.assert_allclose(design.dot(beta), mm @ beta, atol=1e-10)
+    expected = np.sum(mm @ cov * mm, axis=1)
+    np.testing.assert_allclose(design.quadform(cov), expected, rtol=1e-10)
+
+
+@models
+def test_one_term_at_a_time(terms):
+    """Partial dependence: one term, even a single level of a factor."""
+    _, X, y = data()
+    gam = LinearGAM(terms).fit(X, y)
+    for i, term in enumerate(gam.terms):
+        if not term.isintercept:
+            own = gam.coef_[gam.terms.get_coef_indices(i)]
+            np.testing.assert_allclose(
+                gam.partial_dependence(i, X=X),
+                gam._modelmat(X, term=i) @ own,
+                atol=1e-10,
+            )
+
+
+def test_factor_codes_may_start_anywhere():
+    """Codes are contiguous, not small: the days of a month are 20240101, ..."""
+    _, X, y = data()
+    terms = s(0, by=3, by_dtype="factor", n_splines=6) + l(1)
+    low = LinearGAM(terms).fit(X, y).predict(X)
+    X[:, 3] += 20240101
+    gam = LinearGAM(terms).fit(X, y)
+    tracemalloc.start()
+    high = gam.predict(X)
+    peak = tracemalloc.get_traced_memory()[1]
+    tracemalloc.stop()
+    np.testing.assert_allclose(high, low, rtol=1e-9)
+    assert peak < 5e6  # a table indexed by the code itself takes 160 MB
+
+
+def test_intervals_do_not_build_a_dense_design():
+    """The dense n x m product took 8 n m bytes (300 MB for 1e5 x 153)."""
+    rng = np.random.default_rng(0)
+    X = rng.uniform(0, 1, (50_000, 4))
+    gam = LinearGAM(s(0) + s(1) + s(2) + s(3)).fit(X[:2000], X[:2000, 0])
+    tracemalloc.start()
+    gam.confidence_intervals(X)
+    peak = tracemalloc.get_traced_memory()[1]
+    tracemalloc.stop()
+    assert peak < 8 * len(X) * len(gam.coef_) / 2
+
+
+def test_rows_outside_of_the_basis_never_reach_the_kernels(monkeypatch):
+    """The C kernels do not check columns: a faulty term must raise here."""
+    _, X, y = data()
+    gam = LinearGAM(l(0) + s(1)).fit(X, y)
+    beyond = np.full(len(X), 1000, dtype=np.int32)
+    monkeypatch.setattr(
+        type(gam.terms[0]), "_runs", lambda self, X: ([beyond], [X[:, :1]])
+    )
+    with pytest.raises(IndexError):
+        gam.predict(X)
+
 
-from origam._design import sum_to_zero
+def test_high_orders_use_the_numpy_kernels():
+    """Spline orders beyond the C kernels must still work."""
+    X = np.random.default_rng(0).uniform(0, 1, (300, 1))
+    gam = LinearGAM(s(0, spline_order=17, n_splines=25)).fit(X, X[:, 0] ** 2)
+    np.testing.assert_allclose(gam.predict(X), X[:, 0] ** 2, atol=0.05)
 
 
 def test_sum_to_zero_is_compact():
```

**Code**

Patch de `origam/_design.py` :

```diff
diff --git a/origam/_design.py b/origam/_design.py
--- a/origam/_design.py
+++ b/origam/_design.py
@@ -16,6 +16,7 @@ import numpy as np
 import scipy as sp
 
 from origam import _kernels_py
+from origam.utils import dense_col
 
 try:
     if os.environ.get("ORIGAM_DISABLE_NATIVE"):
@@ -98,3 +99,134 @@ def sum_to_zero(c):
     )
     Z.eliminate_zeros()  # empty basis columns: keep Z' P Z sparse (#294)
     return Z
+
+
+class Design:
+    """X = B T with B evaluated as runs, ``rows`` rows at a time.
+
+    Parameters
+    ----------
+    terms : iterable of compiled terms
+    X : validated input data, dense or scipy.sparse CSC
+    rows : rows evaluated at once
+    """
+
+    def __init__(self, terms, X, rows=ROWS):
+        self.groups = _group_factor_by(list(terms))
+        # row slices of a CSC matrix cost O(nnz) each
+        self.X = X.tocsr() if sp.sparse.issparse(X) else X
+        self.n = X.shape[0]
+        self.rows = int(rows)
+        widths, lens, transforms = [], [], []
+        for group in self.groups:
+            head = group[0]
+            widths.append(head._raw_width() * len(group))
+            lens += head._run_lengths()
+            transforms += [t._run_transform() for t in group]
+        self.offsets = np.r_[0, np.cumsum(widths)].astype(int)
+        self.M = int(self.offsets[-1])
+        self.lens = np.asarray(lens, dtype=np.int32)
+        self.T = sp.sparse.block_diag(transforms, format="csc")
+        self.m = self.T.shape[1]
+        self.shape = (self.n, self.m)
+
+    @property
+    def kernels(self):
+        """The C kernels, or their twins when a spline order is beyond them.
+
+        A property: a module kept as an attribute cannot be pickled.
+        """
+        return KERNELS if self.lens.max() <= KERNELS.MAX_ORDER + 1 else _kernels_py
+
+    # -- evaluation ---------------------------------------------------------
+
+    def _evaluate(self, a, b):
+        """Runs of the rows a..b: start (R, b - a), list of (b - a, len) values."""
+        X = self.X[a:b]
+        starts, vals = [], []
+        for group, offset in zip(self.groups, self.offsets):
+            s, v = _group_runs(group, X)
+            starts += [row + np.int32(offset) for row in s]
+            vals += v
+        start = np.stack(starts).astype(np.int32, copy=False)
+        # the only guard of the C kernels against an out-of-bounds access
+        if b > a and (
+            start.min() < 0 or (start.max(axis=1) + self.lens).max() > self.M
+        ):
+            raise IndexError("a row refers to a column outside of the basis")
+        return start, vals
+
+    def _pieces(self):
+        """Yield (kernel arguments, slice of the length-n vectors)."""
+        for lo in range(0, self.n, self.rows):
+            hi = min(lo + self.rows, self.n)
+            start, vals = self._evaluate(lo, hi)
+            val = np.concatenate([v.ravel() for v in vals])
+            yield (start, val, self.lens, hi - lo, 0, hi - lo), slice(lo, hi)
+
+    # -- products -----------------------------------------------------------
+
+    def dot(self, coef):
+        """X @ coef."""
+        beta = np.ascontiguousarray(self.T @ np.asarray(coef, dtype=float).ravel())
+        out = np.empty(self.n)
+        for args, rows in self._pieces():
+            self.kernels.matvec(*args, beta, out[rows])
+        return out
+
+    def quadform(self, cov):
+        """diag(X cov X')."""
+        C = np.ascontiguousarray(self.T @ (self.T @ cov).T)
+        out = np.empty(self.n)
+        for args, rows in self._pieces():
+            self.kernels.quadform(*args, C, self.M, out[rows])
+        return out
+
+
+def _group_factor_by(terms):
+    """Expanded factor-by levels share one basis: one group per by-term."""
+    groups = []
+    for term in terms:
+        key = _by_key(term)
+        if key is not None and groups and _by_key(groups[-1][0]) == key:
+            groups[-1].append(term)
+        else:
+            groups.append([term])
+    return groups
+
+
+def _by_key(term):
+    if getattr(term, "by_level", None) is None:
+        return None
+    return (
+        term.feature,
+        term.by,
+        term.n_splines,
+        term.spline_order,
+        term.basis,
+        tuple(np.ravel(term.edge_knots_)),
+        tuple(term.by_levels),
+    )
+
+
+def _group_runs(group, X):
+    head = group[0]
+    if getattr(head, "by_level", None) is None:
+        return head._runs(X)
+    # one run for the whole factor: the row's level selects the column block
+    codes = dense_col(X[:, head.by])
+    if not np.all(np.isin(codes, head.by_levels)):
+        unknown = np.setdiff1d(np.unique(codes), head.by_levels)
+        raise ValueError(
+            "factor by-variable contains level codes unseen at "
+            f"fit time: {unknown.tolist()}"
+        )
+    start, val = head._basis_runs(X)
+    first = min(head.by_levels)  # codes are contiguous, not small
+    position = np.full(max(head.by_levels) - first + 1, -1)
+    position[[t.by_level - first for t in group]] = np.arange(len(group))
+    level = position[codes.astype(int) - first]
+    if (level < 0).any():  # a single level of the factor (partial dependence)
+        val = val * (level >= 0)[:, None]
+        level = np.maximum(level, 0)
+    return [start + (level * head._raw_width()).astype(np.int32)], [val]
```

Patch de `origam/origam.py` :

```diff
diff --git a/origam/origam.py b/origam/origam.py
--- a/origam/origam.py
+++ b/origam/origam.py
@@ -73,6 +73,7 @@ from origam.terms import (  # noqa: F401  # noqa: F401  # noqa: F401  # noqa: F4
     s,
     te,
 )
+from origam._design import Design
 from origam.sparse_core import solve_normal_equations
 from origam.utils import (
     NotPositiveDefiniteError,
@@ -787,7 +788,7 @@ class GAM(Core, MetaTermMixin):
             verbose=self.verbose,
         )
 
-        lp = self._linear_predictor(X)
+        lp = self._term_design(X).dot(self.coef_)
         if offset is not None:
             lp = lp + np.asarray(offset, dtype=float).ravel()
         return self.link.mu(lp, self.distribution)
@@ -868,6 +869,11 @@ class GAM(Core, MetaTermMixin):
 
         return self.terms.build_columns(X, term=term)
 
+    def _term_design(self, X, term=-1):
+        """The design of the model, or of one term, evaluated on the fly."""
+        terms = self.terms if term == -1 else [self.terms[term]]
+        return Design(terms, X)
+
     def _cholesky(self, A, **kwargs):
         """
         Method to handle potential problems with the cholesky decomposition.
@@ -2711,7 +2717,6 @@ class GAM(Core, MetaTermMixin):
         X,
         width,
         quantiles,
-        modelmat=None,
         lp=None,
         prediction=False,
         xform=True,
@@ -2728,7 +2733,6 @@ class GAM(Core, MetaTermMixin):
         quantiles : array-like of floats on (0, 1)
             instead of specifying the prediction width, one can specify the
             quantiles. so width=.95 is equivalent to quantiles=[.025, .975]
-        modelmat : array of shape or None, default: None
         lp : array or None, default: None
         prediction : bool, default: True.
             whether to compute prediction intervals (True)
@@ -2765,22 +2769,13 @@ class GAM(Core, MetaTermMixin):
             if (quantile >= 1) or (quantile <= 0):
                 raise ValueError(f"quantiles must be in (0, 1), but found {quantiles}")
 
-        if modelmat is None:
-            modelmat = self._modelmat(X, term=term)
-        if lp is None:
-            lp = self._linear_predictor(modelmat=modelmat, term=term)
-
         idxs = self.terms.get_coef_indices(term)
-        cov = self.statistics_["cov"][idxs][:, idxs]
+        design = self._term_design(X, term)
+        if lp is None:
+            lp = design.dot(self.coef_[idxs])
 
-        # diag(modelmat cov modelmat') without a second dense n x m array
-        # (#575): gather the dense product along the sparse pattern and
-        # reduce per row (sparse.multiply would densify internally)
-        modelmat = modelmat.tocsr()
-        product = modelmat.dot(cov)  # dense (n, m)
-        rows = np.repeat(np.arange(product.shape[0]), np.diff(modelmat.indptr))
-        gathered = product[rows, modelmat.indices] * modelmat.data
-        var = np.bincount(rows, weights=gathered, minlength=product.shape[0])
+        # diag(X cov X') row by row on the runs: no dense n x m array (#575)
+        var = design.quadform(self.statistics_["cov"][np.ix_(idxs, idxs)])
         if prediction:
             var += self.distribution.scale**2
 
@@ -3033,17 +3028,17 @@ class GAM(Core, MetaTermMixin):
             shape = X[0].shape
 
             X = self._flatten_mesh(X, term=term)
-            X = check_X(
-                X,
-                n_feats=self.statistics_["m_features"],
-                edge_knots=self.edge_knots_,
-                dtypes=self.dtype,
-                features=self.feature,
-                verbose=self.verbose,
-            )
 
-        modelmat = self._modelmat(X, term=term)
-        pdep = self._linear_predictor(modelmat=modelmat, term=term)
+        X = check_X(
+            X,
+            n_feats=self.statistics_["m_features"],
+            edge_knots=self.edge_knots_,
+            dtypes=self.dtype,
+            features=self.feature,
+            verbose=self.verbose,
+        )
+        idxs = self.terms.get_coef_indices(term)
+        pdep = self._term_design(X, term).dot(self.coef_[idxs])
         if probability or exposure is not None:
             # the response-scale contribution: the inverse link applied
             # to the term's linear-predictor contribution
@@ -3064,7 +3059,6 @@ class GAM(Core, MetaTermMixin):
                 X,
                 width=width,
                 quantiles=quantiles,
-                modelmat=modelmat,
                 lp=pdep,
                 term=term,
                 xform=False,
```

Patch de `origam/terms.py` :

```diff
diff --git a/origam/terms.py b/origam/terms.py
--- a/origam/terms.py
+++ b/origam/terms.py
@@ -348,6 +348,24 @@ class Term(Core):
         """Coefficient count before the sum-to-zero reduction."""
         return self.n_coefs
 
+    # -- run representation, see origam/_design.py --------------------------
+
+    def _raw_width(self):
+        """Number of raw columns stored by the runs (one by default)."""
+        return 1
+
+    def _run_lengths(self):
+        """Consecutive non-zeros per row of every run."""
+        return [1]
+
+    def _run_transform(self):
+        """Sparse (raw width, n_coefs) map from coefficients to raw columns."""
+        return sp.sparse.eye_array(1, format="csc")
+
+    def _runs(self, X):
+        """(starts, vals): one start vector and one (n, length) block per run."""
+        raise NotImplementedError
+
     def build_penalties(self, verbose=False):
         """
         Builds the GAM block-diagonal penalty matrix in quadratic form
@@ -712,6 +730,10 @@ class Intercept(Term):
         """
         return sp.sparse.csc_array(np.ones((X.shape[0], 1)))
 
+    def _runs(self, X):
+        n = X.shape[0]
+        return [np.zeros(n, dtype=np.int32)], [np.ones((n, 1))]
+
 
 class LinearTerm(Term):
     """Creates an instance of a LinearTerm.
@@ -831,6 +853,10 @@ class LinearTerm(Term):
         """
         return sp.sparse.csc_array(dense_col(X[:, self.feature])[:, np.newaxis])
 
+    def _runs(self, X):
+        x = dense_col(X[:, self.feature]).astype(float)
+        return [np.zeros(len(x), dtype=np.int32)], [x[:, np.newaxis]]
+
 
 class SplineTerm(Term):
     """Creates an instance of a SplineTerm.
@@ -1208,6 +1234,40 @@ class SplineTerm(Term):
             x, self.edge_knots_, self.n_splines, self.spline_order, self.basis == "cp"
         )
 
+    def _raw_width(self):
+        return _design.raw_columns(
+            self.n_splines, self.spline_order, self.basis == "cp"
+        )
+
+    def _run_lengths(self):
+        return [self.spline_order + 1]
+
+    def _fold(self):
+        """Raw columns -> basis functions (periodic bases are stored unwrapped)."""
+        return _design.fold(self.n_splines, self.spline_order, self.basis == "cp")
+
+    def _run_transform(self):
+        Z = getattr(self, "_sum_to_zero_Z_", None)
+        if Z is None or getattr(self, "_suppress_sum_to_zero", False):
+            return self._fold()
+        return self._fold() @ Z
+
+    def _basis_runs(self, X):
+        """(start, val) of the plain basis: no by-variable, no transform."""
+        return _design.spline_runs(
+            dense_col(X[:, self.feature]),
+            self.edge_knots_,
+            self.n_splines,
+            self.spline_order,
+            self.basis == "cp",
+        )
+
+    def _runs(self, X):
+        start, val = self._basis_runs(X)
+        if self.by is not None:  # numeric by; factor levels: _design._group_runs
+            val = val * dense_col(X[:, self.by])[:, np.newaxis]
+        return [start], [val]
+
     def _raw_columns(self, X, verbose=False):
         """The term's basis before the sum-to-zero transform."""
         x = dense_col(X[:, self.feature])
@@ -1425,6 +1485,18 @@ class FactorTerm(SplineTerm):
         return super(FactorTerm, self).build_columns(X, verbose=verbose)
 
 
+def _kron_all(matrices):
+    out = matrices[0]
+    for M in matrices[1:]:
+        out = sp.sparse.kron(out, M, format="csc")
+    return sp.sparse.csc_array(out)
+
+
+def _marginal_fold(term):
+    """Fold of a marginal: marginals never carry their own transform."""
+    return term._fold() if isinstance(term, SplineTerm) else term._run_transform()
+
+
 class TensorTerm(SplineTerm, MetaTermMixin):
     """Creates an instance of a Tensor Term.
 
@@ -1860,6 +1932,42 @@ class TensorTerm(SplineTerm, MetaTermMixin):
 
         return sp.sparse.csc_array(splines)
 
+    def _raw_width(self):
+        return int(np.prod([t._raw_width() for t in self._terms]))
+
+    def _run_lengths(self):
+        lengths = [t._run_lengths()[0] for t in self._terms]
+        return [lengths[-1]] * int(np.prod(lengths[:-1]))
+
+    def _run_transform(self):
+        F = _kron_all([_marginal_fold(t) for t in self._terms])
+        Z = getattr(self, "_sum_to_zero_Z_", None)
+        if Z is None or getattr(self, "_suppress_sum_to_zero", False):
+            return F
+        return F @ Z
+
+    def _runs(self, X):
+        """Row-wise Kronecker product, kept as runs of the last marginal."""
+        (start,), (val,) = self._terms[0]._runs(X)
+        starts = [start + np.int32(i) for i in range(val.shape[1])]
+        vals = [val[:, i : i + 1] for i in range(val.shape[1])]
+        for k, term in enumerate(self._terms[1:], start=1):
+            last = k == len(self._terms) - 1
+            (start,), (val,) = term._runs(X)
+            width = np.int32(term._raw_width())
+            # every non-last marginal contributes single columns, the last one runs
+            pieces = [(start, val)] if last else [
+                (start + np.int32(j), val[:, j : j + 1]) for j in range(val.shape[1])
+            ]
+            starts, vals = (
+                [s0 * width + s1 for s0 in starts for s1, _ in pieces],
+                [v0 * v1 for v0 in vals for _, v1 in pieces],
+            )
+        if self.by is not None:
+            by = dense_col(X[:, self.by])[:, np.newaxis]
+            vals = [v * by for v in vals]
+        return starts, vals
+
     def _raw_coef_size(self):
         """The raw kron coefficient count (before the tensor's own
         sum-to-zero reduction)."""
@@ -2577,6 +2685,10 @@ class TiTerm(TensorTerm):
             K = sp.sparse.kron(K, Q, format="csc")
         return K
 
+    def _run_transform(self):
+        F = _kron_all([_marginal_fold(t) for t in self._terms])
+        return sp.sparse.csc_array(F @ self._kron_range_Q())
+
     def build_columns(self, X, verbose=False):
         splines = super().build_columns(X, verbose=verbose)
         return sp.sparse.csc_array(
```

### Annexe P-008 — PIRLS sur `Design`

Branche `perf/pirls-design`, retour à [l'ADR-008](#adr-008--pirls-sur-design).

**Tests, à appliquer en premier**

Patch de `origam/tests/test_design.py` :

```diff
diff --git a/origam/tests/test_design.py b/origam/tests/test_design.py
--- a/origam/tests/test_design.py
+++ b/origam/tests/test_design.py
@@ -35,18 +35,26 @@ def data(n=900):
 
 
 @models
-def test_design_matches_the_model_matrix(terms):
+@pytest.mark.parametrize("store", [True, False])
+def test_design_matches_the_model_matrix(terms, store):
     rng, X, y = data()
     gam = LinearGAM(terms).fit(X, y)
     X[:, :3] = rng.uniform(-0.2, 1.3, (len(X), 3))  # extrapolation included
     mm = gam._modelmat(X).toarray()
-    design = Design(gam.terms, X, rows=200)
-    m = mm.shape[1]
-    beta, cov = rng.normal(size=m), np.eye(m) + 0.1
+    design = Design(gam.terms, X, store=store, rows=200)
+    n, m = mm.shape
+    w, z, beta = rng.uniform(0, 2, n), rng.normal(size=n), rng.normal(size=m)
     assert design.shape == mm.shape
     np.testing.assert_allclose(design.dot(beta), mm @ beta, atol=1e-10)
+    np.testing.assert_allclose(design.rmatvec(z), mm.T @ z, atol=1e-10)
+    N, r = design.gram(w, w * z)
+    np.testing.assert_allclose(N, mm.T @ (w[:, None] * mm), atol=1e-9)
+    np.testing.assert_allclose(r, mm.T @ (w * z), atol=1e-9)
+    cov = np.eye(m) + 0.1
     expected = np.sum(mm @ cov * mm, axis=1)
     np.testing.assert_allclose(design.quadform(cov), expected, rtol=1e-10)
+    blocks = np.concatenate(list(design.dense_blocks(w)))
+    np.testing.assert_allclose(blocks, w[:, None] * mm, atol=1e-12)
 
 
 @models
@@ -129,3 +137,19 @@ def test_sum_to_zero_pivot_ignores_rounding():
     assert np.array_equal(
         sum_to_zero(c).toarray() != 0, sum_to_zero(noisy).toarray() != 0
     )
+
+
+def test_null_columns_are_exactly_null():
+    """With few distinct x, some basis functions see no data and others see
+    the same single value as the pivot: the constraint cancels them, up to
+    2e-14 on the diagonal, which would be scaled up to a real column."""
+    for seed in range(10):
+        rng = np.random.default_rng(seed)
+        X = rng.integers(0, 8, (500, 1)) / 7
+        gam = LinearGAM(s(0, n_splines=25))
+        gam._validate_data_dep_params(X)
+        N, _ = gam._design(X).gram(rng.uniform(0.1, 1, len(X)))
+        null = np.abs(gam.terms.build_columns(X).toarray()).max(axis=0) < 1e-12
+        assert null.any()
+        assert not N[null].any(), f"seed {seed}"
+        assert not N[:, null].any(), f"seed {seed}"
```

Patch de `origam/tests/test_gridsearch_reuse.py` :

```diff
diff --git a/origam/tests/test_gridsearch_reuse.py b/origam/tests/test_gridsearch_reuse.py
--- a/origam/tests/test_gridsearch_reuse.py
+++ b/origam/tests/test_gridsearch_reuse.py
@@ -22,13 +22,13 @@ def test_gridsearch_reuses_model_matrix(monkeypatch):
     be built once, not once per candidate (#90, #107)."""
     X, y = _data()
     calls = []
-    original = GAM._modelmat
+    original = GAM._design
 
     def spy(self, X, *args, **kwargs):
         calls.append(1)
         return original(self, X, *args, **kwargs)
 
-    monkeypatch.setattr(GAM, "_modelmat", spy)
+    monkeypatch.setattr(GAM, "_design", spy)
 
     LinearGAM(s(0) + s(1)).gridsearch(X, y, lam=[0.1, 1.0, 10.0], progress=False)
     assert len(calls) == 1, f"model matrix built {len(calls)} times"
@@ -38,13 +38,13 @@ def test_gridsearch_rebuilds_model_matrix_when_basis_changes(monkeypatch):
     """A grid over n_splines must NOT reuse the model matrix."""
     X, y = _data()
     calls = []
-    original = GAM._modelmat
+    original = GAM._design
 
     def spy(self, X, *args, **kwargs):
         calls.append(1)
         return original(self, X, *args, **kwargs)
 
-    monkeypatch.setattr(GAM, "_modelmat", spy)
+    monkeypatch.setattr(GAM, "_design", spy)
 
     LinearGAM(s(0) + s(1)).gridsearch(
         X, y, n_splines=[5, 10, 20], progress=False
@@ -92,13 +92,13 @@ def test_logistic_gridsearch_reuses_model_matrix(monkeypatch):
     """The model-matrix pass-through must thread through subclass fits."""
     X, y = _data(classification=True)
     calls = []
-    original = GAM._modelmat
+    original = GAM._design
 
     def spy(self, X, *args, **kwargs):
         calls.append(1)
         return original(self, X, *args, **kwargs)
 
-    monkeypatch.setattr(GAM, "_modelmat", spy)
+    monkeypatch.setattr(GAM, "_design", spy)
 
     LogisticGAM(s(0) + s(1)).gridsearch(X, y, lam=[0.1, 1.0, 10.0], progress=False)
     assert len(calls) == 1, f"model matrix built {len(calls)} times"
```

Nouveau fichier `origam/tests/test_pirls_design.py` :

```python file=origam/tests/test_pirls_design.py
"""PIRLS on the structured design: products, masked rows, chunks, REML."""

import numpy as np
import pytest

from origam import GAM, ExpectileGAM, LinearGAM, PoissonGAM, s
from origam._design import Design


def data(n=400):
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (n, 2))
    return rng, X, np.sin(6 * X[:, 0]) + X[:, 1]


def test_constant_weights_need_one_product(monkeypatch):
    """Gaussian PIRLS: X'WX is the same at every iteration, and it is also
    the information matrix of the REML statistic."""
    rng, X, y = data()
    calls = []
    original = Design.gram
    monkeypatch.setattr(
        Design, "gram", lambda self, *args: calls.append(1) or original(self, *args)
    )
    gam = LinearGAM(s(0) + s(1)).fit(X, y + rng.normal(0, 0.1, len(y)))
    assert len(gam.logs_["diffs"]) > 1
    assert len(calls) == 1


@pytest.mark.parametrize("chunk_size", [1, 37, 10_000])
def test_a_chunked_fit_is_the_same_fit(chunk_size):
    rng, X, eta = data()
    y = rng.poisson(np.exp(eta))
    whole = PoissonGAM(s(0) + s(1)).fit(X, y)
    chunked = PoissonGAM(s(0) + s(1)).fit(X, y, chunk_size=chunk_size)
    np.testing.assert_allclose(chunked.coef_, whole.coef_, rtol=1e-8)
    for key in ("edof", "AIC", "UBRE"):
        assert chunked.statistics_[key] == pytest.approx(whole.statistics_[key])
    assert len(chunked.logs_["deviance"]) == len(whole.logs_["deviance"])


def test_an_unsolvable_chunked_fit_raises(monkeypatch):
    """The dense fallback would allocate the n x m array chunks avoid."""
    monkeypatch.setattr("origam.origam.solve_normal_equations", lambda A, b: None)
    _, X, y = data()
    with pytest.raises(ValueError, match="chunk"):
        LinearGAM(s(0)).fit(X, y, chunk_size=100)


def test_masked_rows_contribute_exact_zeros(monkeypatch):
    """Where the mean saturates the weight and the working response are nan.
    A stored design would survive 0 * nan through the dense fallback,
    silently and slowly; a chunked one has no fallback."""
    rng, X, _ = data()
    x, coin = X[:, 0], rng.uniform(size=len(X)) < 0.5
    y = np.where(x < 0.35, 0, np.where(x > 0.65, 1, coin)).astype(int)
    masked = []
    original = GAM._mask

    def spy(self, weights):
        mask = original(self, weights)
        masked.append((~mask).sum())
        return mask

    monkeypatch.setattr(GAM, "_mask", spy)
    gam = GAM(s(0, lam=1e-3), distribution="binomial", link="logit", tol=1e-8)
    with np.errstate(all="ignore"):
        gam.fit(X, y, chunk_size=64)
    assert masked[-1] > 0, "precondition: some means must saturate"
    assert np.isfinite(gam.coef_).all()
    assert np.isfinite(gam.statistics_["cov"]).all()


def test_reml_uses_the_sample_weights_not_the_working_weights():
    """ExpectileGAM has asymmetric working weights: its REML must not reuse
    the information matrix of the last PIRLS step."""
    rng, X, y = data()
    weights = rng.uniform(0.5, 2, len(y)).astype("f")
    y = y + rng.normal(0, 0.1, len(y))
    gam = ExpectileGAM(s(0) + s(1), expectile=0.8).fit(X, y, weights=weights)
    mm, P = gam._modelmat(X).toarray(), gam.terms.build_penalties().toarray()
    spectrum = np.linalg.eigvalsh(P)
    scale, coef = gam.statistics_["scale"], gam.coef_
    expected = (
        gam.statistics_["deviance"] * scale**2
        + coef @ P @ coef
        + np.linalg.slogdet(mm.T @ (weights[:, None] * mm) + P)[1]
        - np.log(spectrum[spectrum > 1e-10 * spectrum.max()]).sum()
    )
    assert gam.statistics_["REML"] == pytest.approx(expected, rel=1e-8)
```

Patch de `origam/tests/test_review_fixes_m3.py` :

```diff
diff --git a/origam/tests/test_review_fixes_m3.py b/origam/tests/test_review_fixes_m3.py
--- a/origam/tests/test_review_fixes_m3.py
+++ b/origam/tests/test_review_fixes_m3.py
@@ -49,13 +49,13 @@ def test_gridsearch_over_edge_knots_rebuilds_model_matrix(monkeypatch):
 
     X, y = _data()
     calls = []
-    original = GAM._modelmat
+    original = GAM._design
 
     def spy(self, X, *args, **kwargs):
         calls.append(1)
         return original(self, X, *args, **kwargs)
 
-    monkeypatch.setattr(GAM, "_modelmat", spy)
+    monkeypatch.setattr(GAM, "_design", spy)
 
     gam = LinearGAM(s(0))
     gam.fit(X, y)  # compile once so edge_knots_ exists
```

**Code**

Patch de `origam/_design.py` :

```diff
diff --git a/origam/_design.py b/origam/_design.py
--- a/origam/_design.py
+++ b/origam/_design.py
@@ -27,6 +27,7 @@ except ImportError:
 
 KERNELS = _kernels if _kernels is not None else _kernels_py
 
+EPS = np.finfo(np.float64).eps
 ROWS = 16_384  # rows evaluated at once
 
 
@@ -102,16 +103,18 @@ def sum_to_zero(c):
 
 
 class Design:
-    """X = B T with B evaluated as runs, ``rows`` rows at a time.
+    """X = B T with B stored (or re-evaluated on the fly) as runs.
 
     Parameters
     ----------
     terms : iterable of compiled terms
     X : validated input data, dense or scipy.sparse CSC
+    store : keep B in memory (True) or re-evaluate it at every pass (False,
+        the working set is then independent of n)
     rows : rows evaluated at once
     """
 
-    def __init__(self, terms, X, rows=ROWS):
+    def __init__(self, terms, X, store=True, rows=ROWS):
         self.groups = _group_factor_by(list(terms))
         # row slices of a CSC matrix cost O(nnz) each
         self.X = X.tocsr() if sp.sparse.issparse(X) else X
@@ -129,6 +132,12 @@ class Design:
         self.T = sp.sparse.block_diag(transforms, format="csc")
         self.m = self.T.shape[1]
         self.shape = (self.n, self.m)
+        self._start = self._val = None
+        if store:
+            start = np.empty((len(self.lens), self.n), dtype=np.int32)
+            val = np.empty(self.n * int(self.lens.sum()))
+            self._fill(start, val, 0, self.n)
+            self._start, self._val = start, val
 
     @property
     def kernels(self):
@@ -156,10 +165,24 @@ class Design:
             raise IndexError("a row refers to a column outside of the basis")
         return start, vals
 
-    def _pieces(self):
-        """Yield (kernel arguments, slice of the length-n vectors)."""
-        for lo in range(0, self.n, self.rows):
-            hi = min(lo + self.rows, self.n)
+    def _fill(self, start, val, a, b):
+        """Store the runs of the rows a..b, one block of values per run."""
+        for lo in range(a, b, self.rows):
+            hi = min(lo + self.rows, b)
+            start[:, lo:hi], vals = self._evaluate(lo, hi)
+            offset = 0
+            for v in vals:
+                length = v.shape[1]
+                val[offset + lo * length : offset + hi * length] = v.ravel()
+                offset += self.n * length
+
+    def _pieces(self, a, b):
+        """Yield (kernel arguments, slice of the length-n vectors) over a..b."""
+        if self._start is not None:
+            yield (self._start, self._val, self.lens, self.n, a, b), slice(None)
+            return
+        for lo in range(a, b, self.rows):
+            hi = min(lo + self.rows, b)
             start, vals = self._evaluate(lo, hi)
             val = np.concatenate([v.ravel() for v in vals])
             yield (start, val, self.lens, hi - lo, 0, hi - lo), slice(lo, hi)
@@ -170,18 +193,63 @@ class Design:
         """X @ coef."""
         beta = np.ascontiguousarray(self.T @ np.asarray(coef, dtype=float).ravel())
         out = np.empty(self.n)
-        for args, rows in self._pieces():
+        for args, rows in self._pieces(0, self.n):
             self.kernels.matvec(*args, beta, out[rows])
         return out
 
+    def rmatvec(self, x):
+        """X' @ x."""
+        x = np.ascontiguousarray(x, dtype=float)
+        r = np.zeros(self.M)
+        for args, rows in self._pieces(0, self.n):
+            self.kernels.rmatvec(*args, x[rows], r)
+        return self.T.T @ r
+
+    def gram(self, w2, wz=None):
+        """X' diag(w2) X and X' wz (None when wz is None)."""
+        w2 = np.ascontiguousarray(w2, dtype=float)
+        rhs = np.zeros(self.n) if wz is None else np.ascontiguousarray(wz, dtype=float)
+        N, r = np.zeros((self.M, self.M)), np.zeros(self.M)
+        for args, rows in self._pieces(0, self.n):
+            self.kernels.gram(*args, w2[rows], rhs[rows], N, r)
+        N = np.triu(N) + np.triu(N, 1).T
+        # magnitude of every column before T cancels part of it
+        size = (abs(self.T).T @ np.sqrt(np.diag(N))) ** 2
+        N = self.T.T @ (self.T.T @ N).T
+        N = (N + N.T) / 2.0
+        # a column without data, or cancelled by T, must be exactly null:
+        # rounding noise on the diagonal (of either sign) would be scaled up
+        # to a real column
+        empty = np.diag(N) <= self.m * EPS * size
+        N[empty] = 0.0
+        N[:, empty] = 0.0
+        return N, None if wz is None else self.T.T @ r
+
     def quadform(self, cov):
         """diag(X cov X')."""
         C = np.ascontiguousarray(self.T @ (self.T @ cov).T)
         out = np.empty(self.n)
-        for args, rows in self._pieces():
+        for args, rows in self._pieces(0, self.n):
             self.kernels.quadform(*args, C, self.M, out[rows])
         return out
 
+    def dense_blocks(self, sw, right=None, rows=4096):
+        """Yield dense row blocks of diag(sw) X (or of diag(sw) B right)."""
+        sw = np.ascontiguousarray(sw, dtype=float)
+        right = self.T if right is None else right
+        if self._start is None:  # re-evaluated: never more than self.rows at once
+            rows = min(rows, self.rows)
+        for lo in range(0, self.n, rows):
+            hi = min(lo + rows, self.n)
+            D = np.empty((hi - lo, self.M))
+            for args, part in self._pieces(lo, hi):
+                self.kernels.scatter(*args, sw[part], self.M, D[_shift(part, lo)])
+            yield D @ right
+
+
+def _shift(part, lo):
+    return part if part.start is None else slice(part.start - lo, part.stop - lo)
+
 
 def _group_factor_by(terms):
     """Expanded factor-by levels share one basis: one group per by-term."""
```

D'abord, supprimer `_pirls_chunked` et `_initial_estimate_chunked` (198 lignes) :

```bash apply
python - <<'PY'
import pathlib
path = pathlib.Path("origam/origam.py")
text = path.read_text(encoding="utf-8")
start = text.index("    def _pirls_chunked(")
stop = text.index("    def select_terms(")
path.write_text(text[:start] + text[stop:], encoding="utf-8")
PY
```

Patch de `origam/origam.py` :

```diff
diff --git a/origam/origam.py b/origam/origam.py
--- a/origam/origam.py
+++ b/origam/origam.py
@@ -91,7 +91,6 @@ from origam.utils import (
     flatten,
     isiterable,
     load_diagonal,
-    make_2d,
     sig_code,
     space_row,
 )
@@ -872,7 +871,17 @@ class GAM(Core, MetaTermMixin):
     def _term_design(self, X, term=-1):
         """The design of the model, or of one term, evaluated on the fly."""
         terms = self.terms if term == -1 else [self.terms[term]]
-        return Design(terms, X)
+        return Design(terms, X, store=False)
+
+    def _design(self, X, chunk_size=None):
+        """The structured model matrix of X (origam/_design.py).
+
+        With ``chunk_size`` the basis is re-evaluated chunk by chunk at every
+        pass instead of being stored.
+        """
+        if chunk_size is None:
+            return Design(self.terms, X)
+        return Design(self.terms, X, store=False, rows=chunk_size)
 
     def _cholesky(self, A, **kwargs):
         """
@@ -1236,8 +1245,8 @@ class GAM(Core, MetaTermMixin):
         ----------
         y : array-like of shape (n, )
             containing target data
-        modelmat : sparse matrix of shape (n, m)
-            containing model matrix of the spline basis
+        modelmat : Design of shape (n, m)
+            the structured model matrix
 
         Returns
         -------
@@ -1260,18 +1269,13 @@ class GAM(Core, MetaTermMixin):
         y[y == 1] -= 0.01  # edge case for logit link
 
         y_ = self.link.link(y, self.distribution)
-        y_ = make_2d(y_, verbose=False)
         assert np.isfinite(y_).all(), (
             "transformed response values should be well-behaved."
         )
 
         # solve the linear problem
-        return np.linalg.solve(
-            load_diagonal(modelmat.T.dot(modelmat).toarray()), modelmat.T.dot(y_)
-        )
-
-        # not sure if this is faster...
-        # return np.linalg.pinv(modelmat.T.dot(modelmat)).dot(modelmat.T.dot(y_))
+        N, rhs = modelmat.gram(np.ones(len(y)), y_)
+        return np.linalg.solve(load_diagonal(N), rhs)
 
     def _legacy_coef(self, E, W, mm, z, mask, m, n):
         """Legacy dense QR+SVD coefficient draw - the fallback rung's
@@ -1337,8 +1341,8 @@ class GAM(Core, MetaTermMixin):
         # test_gridsearch_memory: blocked 3/3 crash, one-shot 0/4). The
         # n×m dense transient is the documented F1 memory trade-off
         # (docs/benchmarks-baseline.md) - stability over the chunked-QR
-        # memory win. The bam path (_pirls_chunked) still streams blocks
-        # by necessity and keeps the accumulation.
+        # memory win. A fit with chunk_size still streams blocks by
+        # necessity and keeps the accumulation.
         return self._stats_from_blocks([WB.toarray()], m, E)
 
     def _stats_from_blocks(self, blocks, m, E):
@@ -1378,6 +1382,10 @@ class GAM(Core, MetaTermMixin):
             # still land here if every row is masked at the final
             # coefficients (fail-closed either way)
             raise ValueError("design matrix has no rows after masking")
+        return self._stats_from_R(R, n_rows, m, E)
+
+    def _stats_from_R(self, R, n_rows, m, E):
+        """SVD tail of `_stats_from_blocks`: R'R is the weighted Gram matrix."""
         if not np.isfinite(R).all():
             raise ValueError(
                 "QR decomposition produced NaN or Inf. Check X data."
@@ -1463,13 +1471,12 @@ class GAM(Core, MetaTermMixin):
             containing target data
         weights : array-like of shape (n, )
             containing sample weights
-        modelmat : sparse matrix of shape (n, m), optional
+        modelmat : Design of shape (n, m), optional
             pre-built model matrix; built from ``X`` when omitted
-            (gridsearch reuses one matrix across candidates, #90, #107)
+            (gridsearch reuses one design across candidates, #90, #107)
         chunk_size : int, optional
-            when set, run the bam-style accumulated PIRLS (see
-            `_pirls_chunked`) instead of materializing the full model
-            matrix
+            when set, re-evaluate the basis ``chunk_size`` rows at a time
+            at every pass instead of storing it
         offset : array-like of shape (n, )
             the fitted offset, added to the linear predictor (zeros
             when absent)
@@ -1478,11 +1485,10 @@ class GAM(Core, MetaTermMixin):
         -------
         None
         """
-        if chunk_size is not None:
-            return self._pirls_chunked(X, Y, weights, chunk_size, offset=offset)
-        if modelmat is None:
-            modelmat = self._modelmat(X)  # build a basis matrix for the GLM
-        n, m = modelmat.shape
+        design = modelmat
+        if design is None:
+            design = modelmat = self._design(X, chunk_size)
+        n, m = design.shape
 
         # initialize GLM coefficients if model is not yet fitted
         if (
@@ -1491,7 +1497,7 @@ class GAM(Core, MetaTermMixin):
             or not np.isfinite(self.coef_).all()
         ):
             # initialize the model
-            self.coef_ = self._initial_estimate(Y, modelmat)
+            self.coef_ = self._initial_estimate(Y, design)
 
         assert np.isfinite(self.coef_).all(), (
             f"coefficients should be well-behaved, but found: {self.coef_}"
@@ -1506,58 +1512,70 @@ class GAM(Core, MetaTermMixin):
         # fallback SVD below; the constrained case recomputes it per
         # iteration because _cholesky escalates self._constraint_l2,
         # which _C() reads on the next iteration (legacy ordering)
-        if not self.terms.hasconstraint:
+        constrained = self.terms.hasconstraint
+        if not constrained:
             E = self._cholesky(S + P, sparse=False, verbose=self.verbose)
+            penalty = (S + P).toarray()
 
         diff = np.inf
+        N = w2 = None
 
         for _ in range(self.max_iter):
             # recompute penalties/constraints when constraints are present
-            if self.terms.hasconstraint:
+            if constrained:
                 P = self._P()
                 C = self._C()
                 E = self._cholesky(S + P + C, sparse=False, verbose=self.verbose)
+                penalty = (S + P + C).toarray()
 
             # forward pass
-            y = deepcopy(Y)  # for simplicity
+            y = Y.copy()  # callbacks may keep or change it
             # lp0 is the offset-free linear predictor: the pseudo-data
             # regression target for beta must not contain the offset
             # (the offset enters only through mu, hence the weights and
             # the residual term - the standard GLM offset IRLS)
-            lp0 = self._linear_predictor(modelmat=modelmat)
+            lp0 = design.dot(self.coef_)
             lp = lp0 + offset
             mu = self.link.mu(lp, self.distribution)
             W = self._W(mu, weights, y)  # create pirls weight matrix
+            w = np.asarray(W.diagonal()).ravel()
 
             # check for weights == 0, nan, and update
-            mask = self._mask(W.diagonal())
-            y = y[mask]  # update
-            lp0 = lp0[mask]  # update
-            lp = lp[mask]  # update
-            mu = mu[mask]  # update
-            W = sp.sparse.diags(W.diagonal()[mask])  # update
+            mask = self._mask(w)
+            if not mask.all():
+                y, lp0, lp, mu = y[mask], lp0[mask], lp[mask], mu[mask]
+                W = sp.sparse.diags(w[mask])
 
             # log on-loop-start stats
             self._on_loop_start(vars())
 
-            # M5 sparse core: normal equations with the #25 mask (see
-            # origam.sparse_core); the legacy dense QR+SVD below is the
-            # fallback rung
-            mm = modelmat[mask, :]
-            w2 = np.asarray(W.diagonal()).ravel() ** 2
+            # M5 normal equations with the #25 mask (see origam.sparse_core);
+            # the legacy dense QR+SVD below is the fallback rung
             z = self._pseudo_data(y, lp0, mu)
-            N_sparse = (mm.T @ sp.sparse.diags(w2) @ mm).tocsc()
-            A = N_sparse + S + P
-            if self.terms.hasconstraint:
-                A = A + C
-            A = A.tocsc()
-            rhs = mm.T @ (w2 * z)
-
-            solved = solve_normal_equations(A, rhs)
+            # masked rows carry exact zeros: w and z may be nan or inf there
+            w2_old, w2 = w2, np.zeros(n)
+            w2[mask] = w[mask] ** 2
+            wz = np.zeros(n)
+            wz[mask] = w2[mask] * z
+            if N is None or not np.array_equal(w2, w2_old):
+                N, rhs = design.gram(w2, wz)
+            else:  # constant working weights (Gaussian, identity link)
+                rhs = design.rmatvec(wz)
+
+            solved = solve_normal_equations(N + penalty, rhs)
+            if solved is None and chunk_size is not None:
+                raise ValueError(
+                    "the chunked fit failed to solve the penalized normal "
+                    "equations; try the direct path (chunk_size=None)"
+                )
             if solved is None:
                 # fallback: the legacy dense path; E was computed above
                 # with the legacy escalation ordering
-                coef_new = self._legacy_coef(E, W, mm, z, mask, m, n)
+                mm = np.concatenate(list(design.dense_blocks(np.ones(n))))
+                coef_new = self._legacy_coef(
+                    E, sp.sparse.diags(w[mask]), sp.sparse.csr_array(mm[mask]),
+                    z, mask, m, n,
+                )
             else:
                 coef_new = solved
 
@@ -1571,23 +1589,32 @@ class GAM(Core, MetaTermMixin):
             if diff < self.tol:
                 break
 
-        # statistics: always through the legacy QR square-root route,
-        # computed once from the last iteration's state (F1 - see
-        # sparse_core module notes for why the covariance does not come
-        # from the explicit normal matrix)
-        edof_per_coef, cov_base, confound_bases = self._legacy_stats(
-            E, W, mm, mask, m, n
+        # statistics: through a QR of the weighted design, once, from the last
+        # iteration's state (F1 - see sparse_core module notes for why the
+        # covariance does not come from the explicit normal matrix). A single
+        # block when the basis is stored: repeated block QRs crash inside
+        # macOS Accelerate (see _legacy_stats)
+        R = np.empty((0, m))
+        for block in design.dense_blocks(np.sqrt(w2), rows=n):
+            R = np.linalg.qr(np.vstack([R, block]), mode="r")
+        edof_per_coef, cov_base, confound_bases = self._stats_from_R(
+            R, int(mask.sum()), m, E
         )
 
+        # ExpectileGAM also passes the REML gate, but its working weights are
+        # asymmetric: only the sample-weight product may be reused
+        same = np.allclose(w2, weights, rtol=1e-12, atol=0.0)
+
         # estimate statistics even if not converged
         self._estimate_model_statistics(
             Y,
-            modelmat,
+            design,
             cov_base=cov_base,
             weights=weights,
             edof_per_coef=edof_per_coef,
             confound_bases=confound_bases,
             offset=offset,
+            gram=N if same else None,
         )
         if diff < self.tol:
             return
@@ -1804,17 +1831,13 @@ class GAM(Core, MetaTermMixin):
             Sample weights.
             if None, defaults to array of ones
         chunk_size : int or None, optional (default=None)
-            when set, fit with the bam-style chunk-accumulated PIRLS
-            (Wood, Goude & Shaw 2015): the basis is evaluated per
-            chunk and the m x m cross-products accumulated, so each
-            iteration's working set is O(m^2 + chunk_size*m) instead
-            of O(n*m) (the post-fit statistics pass builds the model
-            matrix once transiently, and the m^2 floor makes the
-            chunked path counterproductive for m ~> n). On this path
-            the PIRLS callback logs are not populated, a pre-built
-            ``_modelmat`` is ignored, and an unsolvable penalized
-            system raises instead of falling back to the legacy QR
-            rung. None (default) keeps the direct path.
+            when set, the basis is re-evaluated ``chunk_size`` rows at a
+            time at every pass over the data instead of being stored (the
+            bam idea, Wood, Goude & Shaw 2015): the working set is
+            O(m^2 + chunk_size * m) on top of a few vectors of length n.
+            An unsolvable penalized system raises instead of falling back
+            to the dense QR. None (default) stores the basis, which is
+            faster when it fits in memory.
         offset : array-like shape (n_samples, ) or None, optional
             an offset added to the linear predictor during fitting
             (the standard GLM offset: g(mu) = f(X) + offset). At
@@ -1962,7 +1985,7 @@ class GAM(Core, MetaTermMixin):
 
     def _estimate_model_statistics(
         self, y, modelmat, cov_base=None, weights=None, edof_per_coef=None,
-        confound_bases=None, offset=None
+        confound_bases=None, offset=None, gram=None
     ):
         """
         Method to compute all of the model statistics.
@@ -2002,6 +2025,8 @@ class GAM(Core, MetaTermMixin):
             per-term identifiability confound bases from _legacy_stats;
             None entries (or an omitted kwarg) leave the term's Wald on
             the legacy path
+        gram : array of shape (m, m) or None, default None
+            X' diag(weights) X when the caller already has it (REML)
 
         Returns
         -------
@@ -2046,6 +2071,7 @@ class GAM(Core, MetaTermMixin):
             weights=weights,
             deviance=self.statistics_["deviance"],
             scale=self.statistics_["scale"],
+            gram=gram,
         )
         self.statistics_["p_values"] = self._estimate_p_values()
 
@@ -2200,7 +2226,7 @@ class GAM(Core, MetaTermMixin):
             best_a = float(res.x)
         return self.link.mu(best_a + offset, self.distribution)
 
-    def _estimate_REML(self, modelmat, weights, deviance, scale):
+    def _estimate_REML(self, modelmat, weights, deviance, scale, gram=None):
         """Wood (2011) REML criterion for the penalized likelihood.
 
         The penalty eigendecomposition splits the coefficients into the
@@ -2256,15 +2282,14 @@ class GAM(Core, MetaTermMixin):
         weights = np.asarray(weights, dtype=float).ravel()
         if np.any(weights < 0):
             raise ValueError("weights must be non-negative for the REML statistic")
-        W = sp.sparse.diags(weights)
-        N = sp.sparse.csc_array(modelmat.T @ (W @ modelmat))
+        N = modelmat.gram(weights)[0] if gram is None else gram
 
         P = sp.sparse.csc_array(self._P())
         Pd = np.asarray(P.todense())
         coef = np.asarray(self.coef_).ravel()
         beta_P_beta = float(coef @ (Pd @ coef))
 
-        A = np.asarray((N + P).todense())
+        A = N + Pd
         p_vals = np.linalg.eigvalsh(Pd)
         p_max = p_vals.max()
         if p_max > 0:
@@ -3358,10 +3383,7 @@ class GAM(Core, MetaTermMixin):
         if not _grid_touches_model_matrix(param_grids):
             probe = deepcopy(self)
             probe._validate_data_dep_params(X)
-            # _modelmat reads the fitted-context feature count, which
-            # fit() sets from X just before optimizing
-            probe.statistics_ = {"m_features": X.shape[1]}
-            shared_modelmat = probe._modelmat(X)
+            shared_modelmat = probe._design(X)
 
         # candidate fitting: sequential (streaming, memory flat in grid
         # size) or dispatched to joblib workers (#406, #124)
```

### Annexe P-009 — Facteur R sans QR

Branche `perf/r-factor`, retour à [l'ADR-009](#adr-009--les-statistiques-sans-qr-de-la-matrice-complète).

**Tests, à appliquer en premier**

Patch de `origam/tests/test_design.py` :

```diff
diff --git a/origam/tests/test_design.py b/origam/tests/test_design.py
--- a/origam/tests/test_design.py
+++ b/origam/tests/test_design.py
@@ -4,6 +4,7 @@ import tracemalloc
 
 import numpy as np
 import pytest
+import scipy as sp
 
 from origam import LinearGAM, f, l, s, te, ti
 from origam._design import Design, sum_to_zero
@@ -153,3 +154,23 @@ def test_null_columns_are_exactly_null():
         assert null.any()
         assert not N[null].any(), f"seed {seed}"
         assert not N[:, null].any(), f"seed {seed}"
+
+
+@pytest.mark.parametrize("gap", [1.0, 1e-3, 1e-5, 1e-7, 0.0])
+def test_r_factor_is_as_accurate_as_a_qr(gap):
+    """From independent to exactly confounded terms, without the fallback."""
+    rng = np.random.default_rng(1)
+    n = 3000
+    x = rng.uniform(0, 1, n)
+    X = np.c_[x, x + gap * rng.uniform(0, 1, n)]
+    X[:, 1] = (X[:, 1] - X[:, 1].min()) / np.ptp(X[:, 1])
+    gam = LinearGAM(s(0, n_splines=8) + s(1, n_splines=8))
+    gam._validate_data_dep_params(X)
+    design = gam._design(X)
+    w2 = rng.uniform(0.01, 1, n)
+    R = design.r_factor(w2, design.gram(w2)[0])
+    Q = np.sqrt(w2)[:, None] * gam.terms.build_columns(X).toarray()
+    expected = np.linalg.qr(Q, mode="r")
+    assert R is not None  # the caller would fall back to this very QR
+    got, want = (sp.linalg.svdvals(M) for M in (R, expected))
+    np.testing.assert_allclose(got, want, atol=1e-13 * want[0])
```

Patch de `origam/tests/test_pirls_design.py` :

```diff
diff --git a/origam/tests/test_pirls_design.py b/origam/tests/test_pirls_design.py
--- a/origam/tests/test_pirls_design.py
+++ b/origam/tests/test_pirls_design.py
@@ -3,7 +3,7 @@
 import numpy as np
 import pytest
 
-from origam import GAM, ExpectileGAM, LinearGAM, PoissonGAM, s
+from origam import GAM, ExpectileGAM, LinearGAM, LogisticGAM, PoissonGAM, s, te
 from origam._design import Design
 
 
@@ -88,3 +88,19 @@ def test_reml_uses_the_sample_weights_not_the_working_weights():
         - np.log(spectrum[spectrum > 1e-10 * spectrum.max()]).sum()
     )
     assert gam.statistics_["REML"] == pytest.approx(expected, rel=1e-8)
+
+
+def test_statistics_never_factor_the_n_rows(monkeypatch):
+    """A QR of the design costs n m^2 flops and the n x m array itself."""
+    rng, X, y = data(3000)
+    rows = []
+    original = np.linalg.qr
+    monkeypatch.setattr(
+        np.linalg,
+        "qr",
+        lambda a, *args, **kw: rows.append(len(a)) or original(a, *args, **kw),
+    )
+    LinearGAM(s(0) + s(1)).fit(X, y)
+    noisy = y + rng.normal(0, 1, len(y)) > 1
+    LogisticGAM(s(0) + te(0, 1, n_splines=6)).fit(X, noisy.astype(int))
+    assert max(rows, default=0) < len(X)
```

**Code**

Patch de `origam/_design.py` :

```diff
diff --git a/origam/_design.py b/origam/_design.py
--- a/origam/_design.py
+++ b/origam/_design.py
@@ -225,6 +225,59 @@ class Design:
         N[:, empty] = 0.0
         return N, None if wz is None else self.T.T @ r
 
+    def r_factor(self, w2, N):
+        """R with R'R = X' diag(w2) X, as accurate as a QR of the design.
+
+        N is that product. Its Cholesky factor carries a relative error of
+        eps * cond(N): enough while cond(N) < 1e6. Beyond, the coefficients
+        are split into well (V1) and poorly (V0) determined directions, and
+        the Gram matrix of X [V1 / sigma, V0] - condition number ~1 on its
+        first block - is formed in a second pass over the rows and factored
+        by blocks (CholeskyQR2 with a deflated block). V0 holds the exact
+        confounds, e.g. a constrained term against the intercept.
+
+        Returns None when a QR of the design is needed: more columns than
+        rows, or poorly determined directions that Cholesky cannot rank.
+        """
+        m = self.m
+        # unit columns: cond(N) must not depend on the features' units
+        d = np.sqrt(np.diag(N))
+        empty = d == 0
+        d[empty] = 1.0
+        N = N / d / d[:, None]
+        try:
+            R = sp.linalg.cholesky(N, check_finite=False)
+            rcond = sp.linalg.lapack.dpocon(R, np.abs(N).sum(axis=0).max())[0]
+        except sp.linalg.LinAlgError:
+            rcond = 0.0
+        if rcond > 1e-6:
+            return R * d
+
+        lam, V = np.linalg.eigh(N)
+        good = lam > 1e-10 * lam[-1]
+        V1, V0, sigma = V[:, good], V[:, ~good], np.sqrt(lam[good])
+        r = len(sigma)
+        right = self.T @ (np.hstack([V1 / sigma, V0]) / d[:, None])
+        G = np.zeros((m, m))
+        for Q in self.dense_blocks(np.sqrt(w2), right):
+            G += Q.T @ Q
+        if np.linalg.norm(G[:r, :r] - np.eye(r)) > 0.1:
+            return None
+        R11 = sp.linalg.cholesky(G[:r, :r], check_finite=False)
+        R10 = sp.linalg.solve_triangular(R11, G[:r, r:], trans="T", check_finite=False)
+        S = G[r:, r:] - R10.T @ R10  # what V0 adds to the span of X V1
+        R00 = np.zeros_like(S)
+        if np.trace(S) > (m * EPS) ** 2 * self.n:  # above the noise of the product
+            try:
+                R00 = sp.linalg.cholesky(S, check_finite=False)
+            except sp.linalg.LinAlgError:
+                return None
+            if sp.linalg.lapack.dtrcon(R00)[0] < 1e-5:
+                return None
+        R = np.vstack([R11 @ (sigma[:, None] * V1.T) + R10 @ V0.T, R00 @ V0.T])
+        R[:, empty] = 0.0  # exactly, see gram()
+        return R * d
+
     def quadform(self, cov):
         """diag(X cov X')."""
         C = np.ascontiguousarray(self.T @ (self.T @ cov).T)
```

Patch de `origam/origam.py` :

```diff
diff --git a/origam/origam.py b/origam/origam.py
--- a/origam/origam.py
+++ b/origam/origam.py
@@ -1589,14 +1589,16 @@ class GAM(Core, MetaTermMixin):
             if diff < self.tol:
                 break
 
-        # statistics: through a QR of the weighted design, once, from the last
-        # iteration's state (F1 - see sparse_core module notes for why the
-        # covariance does not come from the explicit normal matrix). A single
-        # block when the basis is stored: repeated block QRs crash inside
-        # macOS Accelerate (see _legacy_stats)
-        R = np.empty((0, m))
-        for block in design.dense_blocks(np.sqrt(w2), rows=n):
-            R = np.linalg.qr(np.vstack([R, block]), mode="r")
+        # statistics: through a triangular factor of the weighted design, once,
+        # from the last iteration's state (F1 - see sparse_core module notes
+        # for why the covariance does not come from the explicit normal matrix)
+        R = design.r_factor(w2, N)
+        if R is None:
+            # a single block when the basis is stored: repeated block QRs
+            # crash inside macOS Accelerate (see _legacy_stats)
+            R = np.empty((0, m))
+            for block in design.dense_blocks(np.sqrt(w2), rows=n):
+                R = np.linalg.qr(np.vstack([R, block]), mode="r")
         edof_per_coef, cov_base, confound_bases = self._stats_from_R(
             R, int(mask.sum()), m, E
         )
```

Patch de `origam/sparse_core.py` :

```diff
diff --git a/origam/sparse_core.py b/origam/sparse_core.py
--- a/origam/sparse_core.py
+++ b/origam/sparse_core.py
@@ -21,10 +21,13 @@ equations), and no post-hoc filtering of ``N`` recovers it: the
 covariance amplifies the surviving mid-band corruption (measured 236%
 intercept-se drift on ``normal_log_link`` at cond(A) ~ 5.5e10; three
 filtering designs were tried and measured before this conclusion).
-The statistics therefore always route through the legacy QR
-square-root route (``GAM._legacy_stats``), computed once per
-fit after the PIRLS loop; the QR path factorizes the design at
-sqrt(cond) and retains the covariance the normal equations lose.
+The statistics therefore never read their spectrum off ``N``: they use
+a triangular factor R of the weighted design, computed once per fit
+after the PIRLS loop (``Design.r_factor``). ``N`` only serves as a
+preconditioner; a second pass over the rows re-forms the Gram matrix
+of the preconditioned design, whose condition number is ~1 (CholeskyQR2),
+and retains the covariance the normal equations lose. A QR of the
+design remains the fallback.
 
 The legacy dense QR+SVD path remains as the ladder's fallback rung
 for non-finite inputs, a non-finite spectrum, a non-positive spectrum,
```

### Annexe P-010 — Gridsearch partagé

Branche `perf/gridsearch-share`, retour à [l'ADR-010](#adr-010--un-gridsearch-qui-ne-refait-rien).

**Tests, à appliquer en premier**

Nouveau fichier `origam/tests/test_shared_design.py` :

```python file=origam/tests/test_shared_design.py
"""Several fits on one X share the design, its products and the statistics."""

import pickle

import numpy as np
import pytest

from origam import LinearGAM, LogisticGAM, PoissonGAM, s
from origam._design import Design
from origam.origam import GAM, _fit_gridsearch_candidate

LAM = [0.1, 1.0, 10.0, 100.0]


def data(n=500):
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (n, 2))
    return rng, X, np.sin(6 * X[:, 0]) + X[:, 1]


@pytest.fixture
def count(monkeypatch):
    """Number of calls of the expensive steps."""
    calls = {}

    def spy(owner, name):
        original = getattr(owner, name)
        calls[name] = 0

        def wrapper(*args, **kwargs):
            calls[name] += 1
            return original(*args, **kwargs)

        monkeypatch.setattr(owner, name, wrapper)

    spy(GAM, "_design")
    spy(GAM, "_estimate_p_values")
    spy(Design, "gram")
    spy(Design, "r_factor")
    return calls


def same_model(one, other):
    assert set(one.statistics_) == set(other.statistics_)
    np.testing.assert_allclose(one.coef_, other.coef_, rtol=1e-7)
    for key in ("edof", "GCV", "UBRE", "AIC", "AICc", "loglikelihood", "scale"):
        if one.statistics_[key] is not None:
            assert one.statistics_[key] == pytest.approx(other.statistics_[key]), key
    for key in ("cov", "se", "edof_per_coef"):
        np.testing.assert_allclose(
            one.statistics_[key], other.statistics_[key], rtol=1e-6, atol=1e-12
        )


def test_gaussian_gridsearch_needs_one_product(count):
    """Constant working weights: X'WX and its factor do not depend on lam."""
    rng, X, y = data()
    best = LinearGAM(s(0) + s(1)).gridsearch(
        X, y + rng.normal(0, 0.1, len(y)), lam=LAM, progress=False
    )
    assert count["_design"] == 1
    assert count["gram"] == 1
    assert count["r_factor"] == 1
    assert count["_estimate_p_values"] == 1  # the winner only
    assert "p_values" in best.statistics_


@pytest.mark.parametrize("objective", ["auto", "AIC"])
@pytest.mark.parametrize("model", [LinearGAM, PoissonGAM, LogisticGAM])
def test_gridsearch_winner_is_a_complete_model(model, objective):
    rng, X, eta = data()
    y = {
        LinearGAM: eta + rng.normal(0, 0.1, len(eta)),
        PoissonGAM: rng.poisson(np.exp(eta)),
        LogisticGAM: (eta + rng.normal(0, 1, len(eta)) > 0.5).astype(int),
    }[model]
    settings = {"tol": 1e-10, "max_iter": 200}
    best = model(s(0) + s(1), **settings).gridsearch(
        X, y, lam=LAM, objective=objective, progress=False
    )
    lam = float(np.ravel(best.lam)[0])
    same_model(best, model(s(0) + s(1), lam=lam, **settings).fit(X, y))
    assert best._score_only is None
    assert not hasattr(best, "_final_state")


def test_gridsearch_scores_are_complete_models():
    """return_scores=True hands every candidate to the caller."""
    rng, X, eta = data()
    scores = LinearGAM(s(0)).gridsearch(
        X, eta, lam=LAM, progress=False, return_scores=True
    )
    assert all("p_values" in gam.statistics_ for gam in scores)


def test_workers_do_not_send_the_design_back():
    rng, X, y = data(20_000)
    probe = LinearGAM(s(0) + s(1))
    probe._validate_data_dep_params(X)
    design = probe._design(X)
    probe._score_only = "GCV"
    result = _fit_gridsearch_candidate(
        probe, X, y, None, {"lam": 1.0}, design, None, "GCV"
    )
    assert len(pickle.dumps(result)) < 0.5 * len(pickle.dumps(design))
```

**Code**

Patch de `origam/_design.py` :

```diff
diff --git a/origam/_design.py b/origam/_design.py
--- a/origam/_design.py
+++ b/origam/_design.py
@@ -132,6 +132,8 @@ class Design:
         self.T = sp.sparse.block_diag(transforms, format="csc")
         self.m = self.T.shape[1]
         self.shape = (self.n, self.m)
+        # last product of gram_cached: (w2, N, R or None)
+        self._last = (None, None, None)
         self._start = self._val = None
         if store:
             start = np.empty((len(self.lens), self.n), dtype=np.int32)
@@ -225,6 +227,28 @@ class Design:
         N[:, empty] = 0.0
         return N, None if wz is None else self.T.T @ r
 
+    def gram_cached(self, w2, wz):
+        """gram(), remembering the last product.
+
+        With constant working weights the candidates of a gridsearch share
+        N and R.
+        """
+        last = self._last  # one read: other threads may replace it
+        if last[0] is not None and np.array_equal(w2, last[0]):
+            return last[1], self.rmatvec(wz)
+        N, rhs = self.gram(w2, wz)
+        self._last = (w2, N, None)
+        return N, rhs
+
+    def r_factor_cached(self, w2, N):
+        """r_factor(), shared like gram_cached()."""
+        last = self._last
+        if last[1] is not N:
+            return self.r_factor(w2, N)
+        if last[2] is None:
+            last = self._last = (last[0], N, self.r_factor(w2, N))
+        return last[2]
+
     def r_factor(self, w2, N):
         """R with R'R = X' diag(w2) X, as accurate as a QR of the design.
 
```

Patch de `origam/origam.py` :

```diff
diff --git a/origam/origam.py b/origam/origam.py
--- a/origam/origam.py
+++ b/origam/origam.py
@@ -325,6 +325,8 @@ def _fit_gridsearch_candidate(
         if base.verbose:
             warnings.warn(msg)
         return None
+    if gam._score_only:  # 40 MB per candidate: the parent has its own
+        del gam._final_state["design"]
     return gam, gam.statistics_[objective]
 
 
@@ -620,13 +622,15 @@ class GAM(Core, MetaTermMixin):
                 callbacks[i] = CALLBACKS[c]()
         self.callbacks = [validate_callback(c) for c in callbacks]
 
-    def _validate_data_dep_params(self, X):
+    def _validate_data_dep_params(self, X, compile=True):
         """Method to validate and prepare data-dependent parameters.
 
         Parameters
         ----------
         X : array-like
             containing the input dataset
+        compile : bool
+            False when the terms were already compiled on this X
 
         Returns
         -------
@@ -665,7 +669,8 @@ class GAM(Core, MetaTermMixin):
         for k in remove:
             delattr(self, k)
 
-        self.terms.compile(X)
+        if compile:
+            self.terms.compile(X)
 
     def loglikelihood(self, X, y, weights=None):
         """
@@ -1558,7 +1563,7 @@ class GAM(Core, MetaTermMixin):
             wz = np.zeros(n)
             wz[mask] = w2[mask] * z
             if N is None or not np.array_equal(w2, w2_old):
-                N, rhs = design.gram(w2, wz)
+                N, rhs = design.gram_cached(w2, wz)
             else:  # constant working weights (Gaussian, identity link)
                 rhs = design.rmatvec(wz)
 
@@ -1589,40 +1594,90 @@ class GAM(Core, MetaTermMixin):
             if diff < self.tol:
                 break
 
-        # statistics: through a triangular factor of the weighted design, once,
-        # from the last iteration's state (F1 - see sparse_core module notes
-        # for why the covariance does not come from the explicit normal matrix)
-        R = design.r_factor(w2, N)
+        self._final_state = {
+            "design": design, "y": Y, "weights": weights, "offset": offset,
+            "w2": w2, "gram": N, "E": E, "mask": mask,
+        }
+        if self._score_only:
+            self._estimate_score()
+        else:
+            self._estimate_statistics()
+        if diff < self.tol:
+            return
+
+        warnings.warn("did not converge")
+        return
+
+    # set by gridsearch on its candidates: compute only what ranks them.
+    # Models that post-process the statistics after fit() opt out
+    _score_only = None
+    _score_only_supported = True
+
+    def _final_r(self):
+        """R with R'R = X'W^2X at the last iteration, as accurate as a QR.
+
+        The covariance does not come from the explicit normal matrix (F1 -
+        see sparse_core module notes and Design.r_factor).
+        """
+        st = self._final_state
+        design, w2 = st["design"], st["w2"]
+        R = design.r_factor_cached(w2, st["gram"])
         if R is None:
             # a single block when the basis is stored: repeated block QRs
             # crash inside macOS Accelerate (see _legacy_stats)
-            R = np.empty((0, m))
-            for block in design.dense_blocks(np.sqrt(w2), rows=n):
+            R = np.empty((0, design.m))
+            for block in design.dense_blocks(np.sqrt(w2), rows=design.n):
                 R = np.linalg.qr(np.vstack([R, block]), mode="r")
+        return R
+
+    def _estimate_score(self):
+        """What a gridsearch objective needs: edof, scale, GCV/UBRE, AIC/AICc."""
+        st = self._final_state
+        R = self._final_r()
+        m = R.shape[1]
+        U = np.linalg.svd(np.vstack([R, st["E"]]), full_matrices=False)[0]
+        n_effective = min(m, int(st["mask"].sum()))
+        self.statistics_["edof"] = float((U[:n_effective] ** 2).sum())
+        y, weights = st["y"], st["weights"]
+        mu = self.link.mu(
+            st["design"].dot(self.coef_) + st["offset"], self.distribution
+        )
+        if not self.distribution._known_scale:
+            self.distribution.scale = (
+                self.distribution.phi(
+                    y=y, mu=mu, edof=self.statistics_["edof"], weights=weights
+                )
+                ** 0.5
+            )
+        self.statistics_["scale"] = self.distribution.scale
+        self.statistics_["GCV"], self.statistics_["UBRE"] = self._estimate_GCV_UBRE(
+            y=y, weights=weights, gamma=self.gamma, mu=mu
+        )
+        if self._score_only in ("AIC", "AICc"):
+            self.statistics_["AIC"] = self._estimate_AIC(y=y, mu=mu, weights=weights)
+            self.statistics_["AICc"] = self._estimate_AICc(y=y, mu=mu, weights=weights)
+
+    def _estimate_statistics(self):
+        """Full statistics from the state left by the last PIRLS iteration."""
+        st = self._final_state
+        R = self._final_r()
         edof_per_coef, cov_base, confound_bases = self._stats_from_R(
-            R, int(mask.sum()), m, E
+            R, int(st["mask"].sum()), R.shape[1], st["E"]
         )
-
         # ExpectileGAM also passes the REML gate, but its working weights are
         # asymmetric: only the sample-weight product may be reused
-        same = np.allclose(w2, weights, rtol=1e-12, atol=0.0)
-
-        # estimate statistics even if not converged
+        same = np.allclose(st["w2"], st["weights"], rtol=1e-12, atol=0.0)
         self._estimate_model_statistics(
-            Y,
-            design,
+            st["y"],
+            st["design"],
             cov_base=cov_base,
-            weights=weights,
+            weights=st["weights"],
             edof_per_coef=edof_per_coef,
             confound_bases=confound_bases,
-            offset=offset,
-            gram=N if same else None,
+            offset=st["offset"],
+            gram=st["gram"] if same else None,
         )
-        if diff < self.tol:
-            return
-
-        warnings.warn("did not converge")
-        return
+        del self._final_state
 
     def select_terms(self, X, y, n_budgets=20):
         """Term selection via the non-negative garrote (Marra & Wood
@@ -1878,8 +1933,9 @@ class GAM(Core, MetaTermMixin):
         else:
             weights = np.ones_like(y).astype("float64")
 
-        # validate data-dependent parameters
-        self._validate_data_dep_params(X)
+        # validate data-dependent parameters; a shared design comes with the
+        # compiled terms it was built from
+        self._validate_data_dep_params(X, compile=_modelmat is None)
 
         # set up logging
         if not hasattr(self, "logs_"):
@@ -3381,11 +3437,14 @@ class GAM(Core, MetaTermMixin):
         # every candidate (#90, #107). A throwaway probe is compiled on
         # THIS X so the shared matrix matches per-candidate compilation
         # without mutating self's own compiled state
-        shared_modelmat = None
+        shared_modelmat, base = None, self
         if not _grid_touches_model_matrix(param_grids):
             probe = deepcopy(self)
             probe._validate_data_dep_params(X)
-            shared_modelmat = probe._design(X)
+            shared_modelmat, base = probe._design(X), probe
+            # return_scores=True hands every fitted model to the caller
+            if self._score_only_supported and not return_scores:
+                probe._score_only = objective
 
         # candidate fitting: sequential (streaming, memory flat in grid
         # size) or dispatched to joblib workers (#406, #124)
@@ -3397,23 +3456,25 @@ class GAM(Core, MetaTermMixin):
                     "gridsearch(n_jobs != 1) requires joblib; "
                     "install it with: pip install origam[perf]"
                 ) from error
-            # parallel candidates cannot chain warm starts (no execution
-            # order): they seed from self's coefficients when available
+            # no execution order, so no chain of warm starts: every candidate
+            # starts from the same coefficients, those of the first one
             warm_coef = self.coef_ if warm_start and self._is_fitted else None
 
             def fitted():
-                return Parallel(n_jobs=n_jobs, return_as="generator")(
+                shared = (base, X, y, weights)
+                todo, coef = param_grid_list, warm_coef
+                if warm_start and coef is None:
+                    first = _fit_gridsearch_candidate(
+                        *shared, todo[0], shared_modelmat, None, objective
+                    )
+                    yield first
+                    todo = todo[1:]
+                    coef = first[0].coef_ if first is not None else None
+                yield from Parallel(n_jobs=n_jobs, return_as="generator")(
                     delayed(_fit_gridsearch_candidate)(
-                        self,
-                        X,
-                        y,
-                        weights,
-                        param_grid,
-                        shared_modelmat,
-                        warm_coef,
-                        objective,
+                        *shared, param_grid, shared_modelmat, coef, objective
                     )
-                    for param_grid in param_grid_list
+                    for param_grid in todo
                 )
 
         else:
@@ -3422,7 +3483,7 @@ class GAM(Core, MetaTermMixin):
                 for param_grid in param_grid_list:
                     try:
                         # define new model
-                        gam = deepcopy(self)
+                        gam = deepcopy(base)
                         gam.set_params(**param_grid)
 
                         # warm start with parameters from the best build
@@ -3470,6 +3531,11 @@ class GAM(Core, MetaTermMixin):
                 warnings.warn(msg)
             return self
 
+        if best_model is not self and best_model._score_only:
+            del best_model._score_only
+            best_model._final_state["design"] = shared_modelmat
+            best_model._estimate_statistics()
+
         # copy over the best
         # skipping when self is already the best is behavior-neutral (the
         # update installs a value-identical deepcopy) and keeps object
@@ -4403,6 +4469,7 @@ class TGAM(DistributionParamMixin, GAM):
     """
 
     _dist_param = "df"
+    _score_only_supported = False
 
     def __init__(
         self,
@@ -5210,6 +5277,8 @@ class ZeroInflatedPoissonGAM(PoissonGAM):
         By default a univariate spline term will be allocated for each feature.
     """
 
+    _score_only_supported = False
+
     def __init__(
         self,
         terms=None,
```

### Annexe P-011 — Boucles externes

Branche `perf/shared-refits`, retour à [l'ADR-011](#adr-011--les-boucles-externes-partagent-leur-matrice).

**Tests, à appliquer en premier**

Patch de `origam/tests/test_shared_design.py` :

```diff
diff --git a/origam/tests/test_shared_design.py b/origam/tests/test_shared_design.py
--- a/origam/tests/test_shared_design.py
+++ b/origam/tests/test_shared_design.py
@@ -5,7 +5,15 @@ import pickle
 import numpy as np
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
 
@@ -103,3 +111,50 @@ def test_workers_do_not_send_the_design_back():
         probe, X, y, None, {"lam": 1.0}, design, None, "GCV"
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

**Code**

Patch de `origam/origam.py` :

```diff
diff --git a/origam/origam.py b/origam/origam.py
--- a/origam/origam.py
+++ b/origam/origam.py
@@ -6,6 +6,7 @@ import numbers
 import warnings
 import zipfile
 from collections import OrderedDict, defaultdict
+from contextlib import contextmanager
 from copy import deepcopy
 
 import numpy as np
@@ -1044,20 +1045,27 @@ class GAM(Core, MetaTermMixin):
                     "fit_fs does not support terms with lam_bounds"
                 )
 
-        self.fit(X, y, weights=weights)
+        with self._refits(X) as design:
+            self._fellner_schall(
+                X, y, weights, design, max_iter, rtol, max_lam, min_lam
+            )
+        return self
+
+    def _fellner_schall(
+        self, X, y, weights, design, max_iter, rtol, max_lam, min_lam
+    ):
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
                 warnings.warn("fit_fs: degenerate scale estimate; stopping")
@@ -1115,16 +1123,15 @@ class GAM(Core, MetaTermMixin):
             for j, new in updates:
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
         """
@@ -1613,6 +1620,25 @@ class GAM(Core, MetaTermMixin):
     _score_only = None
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
 
@@ -1676,6 +1702,7 @@ class GAM(Core, MetaTermMixin):
             confound_bases=confound_bases,
             offset=st["offset"],
             gram=st["gram"] if same else None,
+            estimate_scale="scale" not in self.statistics_,
         )
         del self._final_state
 
@@ -2043,7 +2070,7 @@ class GAM(Core, MetaTermMixin):
 
     def _estimate_model_statistics(
         self, y, modelmat, cov_base=None, weights=None, edof_per_coef=None,
-        confound_bases=None, offset=None, gram=None
+        confound_bases=None, offset=None, gram=None, estimate_scale=True
     ):
         """
         Method to compute all of the model statistics.
@@ -2085,6 +2112,9 @@ class GAM(Core, MetaTermMixin):
             the legacy path
         gram : array of shape (m, m) or None, default None
             X' diag(weights) X when the caller already has it (REML)
+        estimate_scale : bool, default True
+            False when _estimate_score() already did: the robust scale of
+            TGAM is one step of an iteration, a second call would move it
 
         Returns
         -------
@@ -2094,7 +2124,7 @@ class GAM(Core, MetaTermMixin):
         mu = self.link.mu(lp, self.distribution)
         self.statistics_["edof_per_coef"] = edof_per_coef
         self.statistics_["edof"] = self.statistics_["edof_per_coef"].sum()
-        if not self.distribution._known_scale:
+        if estimate_scale and not self.distribution._known_scale:
             self.distribution.scale = (
                 self.distribution.phi(
                     y=y, mu=mu, edof=self.statistics_["edof"], weights=weights
@@ -4524,16 +4554,15 @@ class TGAM(DistributionParamMixin, GAM):
         self : the fitted GAM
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
 
 
@@ -5371,36 +5400,35 @@ class ZeroInflatedPoissonGAM(PoissonGAM):
         fixed = self.pi is not None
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
         # statistics with unit weights from the final state; pi counts
@@ -6118,23 +6146,20 @@ class ExpectileGAM(GAM):
         # do binary search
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
         if not _within_tol(ratio, quantile, tol) and self.verbose:
```

### Annexe P-012 — Threads

Branche `perf/threads`, retour à [l'ADR-012](#adr-012--le-parallélisme-à-lexécution).

**Tests, à appliquer en premier**

Patch de `origam/tests/test_design.py` :

```diff
diff --git a/origam/tests/test_design.py b/origam/tests/test_design.py
--- a/origam/tests/test_design.py
+++ b/origam/tests/test_design.py
@@ -8,3 +8,3 @@ import scipy as sp
 
-from origam import LinearGAM, f, l, s, te, ti
+from origam import LinearGAM, _design, f, l, s, te, ti
 from origam._design import Design, sum_to_zero
@@ -142,2 +142,48 @@ def test_sum_to_zero_pivot_ignores_rounding():
 
+def test_results_do_not_depend_on_the_number_of_threads(monkeypatch):
+    rng = np.random.default_rng(0)
+    n = 45_000  # 4 groups of rows
+    X = rng.uniform(0, 1, (n, 2))
+    gam = LinearGAM(s(0) + te(0, 1, n_splines=5))
+    gam._validate_data_dep_params(X)
+    w = rng.uniform(0, 2, n)
+    found = []
+    for threads in ("1", "2", "4"):
+        monkeypatch.setenv("ORIGAM_NUM_THREADS", threads)
+        design = gam._design(X)
+        N, r = design.gram(w, w)
+        found.append((N, r, design.rmatvec(w), design.dot(r), design.quadform(N)))
+    for other in found[1:]:
+        for one, many in zip(found[0], other):
+            assert np.array_equal(one, many)
+
+
+def test_thread_count_comes_from_the_environment(monkeypatch):
+    monkeypatch.delenv("ORIGAM_NUM_THREADS", raising=False)
+    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
+    assert _design.n_threads() == 1
+    monkeypatch.setenv("OMP_NUM_THREADS", "3")  # joblib workers set this one
+    assert _design.n_threads() == 3
+    monkeypatch.setenv("ORIGAM_NUM_THREADS", "2")
+    assert _design.n_threads() == 2
+
+
+def test_accumulators_stay_small_on_wide_designs(monkeypatch):
+    """One M x M accumulator per group: 8 of them would need 8 x 200 MB for
+    a tensor with M = 5000."""
+    monkeypatch.setattr(_design, "GROUP_ROWS", 10)
+    monkeypatch.setattr(_design, "ACCUMULATORS", 8 * 40**2 * 2)
+    _, X, _ = data()
+    gam = LinearGAM(s(0) + s(1))  # M = 41: at most one accumulator
+    gam._validate_data_dep_params(X)
+    design, groups = gam._design(X), []
+    original = design._map
+    monkeypatch.setattr(
+        design, "_map", lambda fn, n=8: groups.append(len(r := original(fn, n))) or r
+    )
+    design.gram(np.ones(len(X)))
+    design.rmatvec(np.ones(len(X)))
+    assert groups == [1, 8]
+
+
 def test_null_columns_are_exactly_null():
```

**Code**

Patch de `origam/_design.py` :

```diff
diff --git a/origam/_design.py b/origam/_design.py
--- a/origam/_design.py
+++ b/origam/_design.py
@@ -11,6 +11,7 @@ drop-in NumPy version.
 """
 
 import os
+from concurrent.futures import ThreadPoolExecutor
 
 import numpy as np
 import scipy as sp
@@ -29,6 +30,20 @@ KERNELS = _kernels if _kernels is not None else _kernels_py
 
 EPS = np.finfo(np.float64).eps
 ROWS = 16_384  # rows evaluated at once
+# a pass over the rows is split into at most GROUPS groups of at least
+# GROUP_ROWS rows, whose M x M accumulators hold in ACCUMULATORS bytes
+GROUPS = 8
+GROUP_ROWS = 10_000
+ACCUMULATORS = 1 << 26
+
+
+def n_threads():
+    """ORIGAM_NUM_THREADS, else OMP_NUM_THREADS (set by joblib workers), else 1."""
+    for name in ("ORIGAM_NUM_THREADS", "OMP_NUM_THREADS"):
+        value = os.environ.get(name, "")
+        if value.isdigit() and int(value) > 0:
+            return int(value)
+    return 1
 
 
 def spline_runs(x, edge_knots, n_splines, order, periodic):
@@ -138,7 +153,7 @@ class Design:
         if store:
             start = np.empty((len(self.lens), self.n), dtype=np.int32)
             val = np.empty(self.n * int(self.lens.sum()))
-            self._fill(start, val, 0, self.n)
+            self._map(lambda a, b: self._fill(start, val, a, b))
             self._start, self._val = start, val
 
     @property
@@ -189,31 +204,61 @@ class Design:
             val = np.concatenate([v.ravel() for v in vals])
             yield (start, val, self.lens, hi - lo, 0, hi - lo), slice(lo, hi)
 
+    def _map(self, fn, groups=GROUPS):
+        """[fn(a, b)] over fixed groups of rows.
+
+        The groups depend on the data only, never on the number of threads:
+        a sum over them is bit-identical with 1 or 8 threads.
+        """
+        groups = max(1, min(groups, self.n // GROUP_ROWS))
+        edges = np.linspace(0, self.n, groups + 1).astype(int).tolist()
+        workers = min(n_threads(), groups)
+        if workers < 2:
+            return [fn(a, b) for a, b in zip(edges[:-1], edges[1:])]
+        with ThreadPoolExecutor(workers) as pool:
+            return list(pool.map(fn, edges[:-1], edges[1:]))
+
     # -- products -----------------------------------------------------------
 
     def dot(self, coef):
         """X @ coef."""
         beta = np.ascontiguousarray(self.T @ np.asarray(coef, dtype=float).ravel())
         out = np.empty(self.n)
-        for args, rows in self._pieces(0, self.n):
-            self.kernels.matvec(*args, beta, out[rows])
+
+        def job(a, b):
+            for args, rows in self._pieces(a, b):
+                self.kernels.matvec(*args, beta, out[rows])
+
+        self._map(job)
         return out
 
     def rmatvec(self, x):
         """X' @ x."""
         x = np.ascontiguousarray(x, dtype=float)
-        r = np.zeros(self.M)
-        for args, rows in self._pieces(0, self.n):
-            self.kernels.rmatvec(*args, x[rows], r)
-        return self.T.T @ r
+
+        def job(a, b):
+            r = np.zeros(self.M)
+            for args, rows in self._pieces(a, b):
+                self.kernels.rmatvec(*args, x[rows], r)
+            return r
+
+        return self.T.T @ np.sum(self._map(job), axis=0)
 
     def gram(self, w2, wz=None):
         """X' diag(w2) X and X' wz (None when wz is None)."""
         w2 = np.ascontiguousarray(w2, dtype=float)
         rhs = np.zeros(self.n) if wz is None else np.ascontiguousarray(wz, dtype=float)
-        N, r = np.zeros((self.M, self.M)), np.zeros(self.M)
-        for args, rows in self._pieces(0, self.n):
-            self.kernels.gram(*args, w2[rows], rhs[rows], N, r)
+
+        def job(a, b):
+            N, r = np.zeros((self.M, self.M)), np.zeros(self.M)
+            for args, rows in self._pieces(a, b):
+                self.kernels.gram(*args, w2[rows], rhs[rows], N, r)
+            return N, r
+
+        (N, r), *others = self._map(job, ACCUMULATORS // (8 * self.M**2))
+        for N_group, r_group in others:
+            N += N_group
+            r += r_group
         N = np.triu(N) + np.triu(N, 1).T
         # magnitude of every column before T cancels part of it
         size = (abs(self.T).T @ np.sqrt(np.diag(N))) ** 2
@@ -306,8 +351,12 @@ class Design:
         """diag(X cov X')."""
         C = np.ascontiguousarray(self.T @ (self.T @ cov).T)
         out = np.empty(self.n)
-        for args, rows in self._pieces(0, self.n):
-            self.kernels.quadform(*args, C, self.M, out[rows])
+
+        def job(a, b):
+            for args, rows in self._pieces(a, b):
+                self.kernels.quadform(*args, C, self.M, out[rows])
+
+        self._map(job)
         return out
 
     def dense_blocks(self, sw, right=None, rows=4096):
```

### Annexe P-013 — Wheels et CI

Branche `ci/wheels`, retour à [l'ADR-013](#adr-013--construire-tester-et-publier-les-wheels).

**Code**

Patch de `.github/workflows/ci.yml` :

```diff
diff --git a/.github/workflows/ci.yml b/.github/workflows/ci.yml
--- a/.github/workflows/ci.yml
+++ b/.github/workflows/ci.yml
@@ -127,3 +127,50 @@ jobs:
     - name: Test with pytest
       run: |
         pytest --cov=origam
+      env:
+        ORIGAM_REQUIRE_NATIVE: "1"  # a failed build of the kernels is an error
+
+  numpy-fallback:
+    name: without a compiler
+    runs-on: ubuntu-latest
+    steps:
+    - uses: actions/checkout@v6
+    - uses: astral-sh/setup-uv@v7
+    - uses: actions/setup-python@v6
+      with:
+        python-version: "3.13"
+    - name: Install with a compiler that does not exist
+      run: uv pip install --system -e ".[dev]"
+      env:
+        CC: /nonexistent
+    - run: python -c "from origam import _design as d; assert d._kernels is None"
+    - run: pytest origam/tests -q --ignore=origam/tests/test_benchmarks.py
+
+  sanitizers:
+    name: kernels under ASan and UBSan
+    runs-on: ubuntu-latest
+    steps:
+    - uses: actions/checkout@v6
+    - uses: astral-sh/setup-uv@v7
+    - uses: actions/setup-python@v6
+      with:
+        python-version: "3.13"
+    - run: uv pip install --system -e ".[dev]"
+    - name: Rebuild the kernels with the sanitizers
+      run: |
+        gcc -std=c11 -O1 -g -fPIC -shared -Wall -Wextra -Werror \
+          -fsanitize=address,undefined -fno-sanitize-recover=undefined \
+          -DPy_LIMITED_API=0x030B0000 \
+          -I"$(python -c 'import sysconfig; print(sysconfig.get_path("include"))')" \
+          origam/_kernels.c -o origam/_kernels.abi3.so
+    # -s: when a sanitizer aborts, pytest's capture would swallow its report
+    - name: Test
+      run: |
+        LD_PRELOAD="$(gcc -print-file-name=libasan.so) $(gcc -print-file-name=libubsan.so)" \
+          python -m pytest -q -s origam/tests/test_kernels.py \
+          origam/tests/test_design.py origam/tests/test_pirls_design.py \
+          origam/tests/test_golden_outputs.py
+      env:
+        ASAN_OPTIONS: detect_leaks=0:halt_on_error=1
+        ORIGAM_REQUIRE_NATIVE: "1"
+        ORIGAM_NUM_THREADS: "2"
```

Patch de `.github/workflows/pypi.yml` :

```diff
diff --git a/.github/workflows/pypi.yml b/.github/workflows/pypi.yml
--- a/.github/workflows/pypi.yml
+++ b/.github/workflows/pypi.yml
@@ -1,103 +1,94 @@
-# This workflow will upload a Python Package using Twine when a release is created
-# For more information see: https://docs.github.com/en/actions/automating-builds-and-tests/building-and-testing-python#publishing-to-package-registries
-
-# This workflow uses actions that are not certified by GitHub.
-# They are provided by a third-party and are governed by
-# separate terms of service, privacy policy, and support
-# documentation.
+# Builds the release files and uploads them to PyPI when a release is created:
+#   - one stable-ABI wheel per platform (Python >= 3.11), one free-threaded wheel
+#   - one pure-Python wheel for every other platform (NumPy kernels)
+#   - the source distribution
 
 name: Publish to PyPI
 
 on:
   release:
     types: [published]
+  workflow_dispatch:  # a dry run: everything except the upload
 
 permissions:
   contents: read
 
 jobs:
-  build_wheels:
-    name: Build wheels
-    runs-on: ubuntu-latest
-
+  binary_wheels:
+    name: Wheels on ${{ matrix.os }}
+    runs-on: ${{ matrix.os }}
+    strategy:
+      fail-fast: false
+      matrix:
+        os: [ubuntu-latest, ubuntu-24.04-arm, macos-latest, macos-15-intel, windows-latest]
     steps:
-      - uses: actions/checkout@v4
-
-      - uses: actions/setup-python@v5
+      - uses: actions/checkout@v6
+      # configuration in pyproject.toml, [tool.cibuildwheel]; the tests of the
+      # kernels run on the installed wheel
+      - uses: pypa/cibuildwheel@v4.4.0
+      - uses: actions/upload-artifact@v4
         with:
-          python-version: '3.11'
+          name: wheels-${{ matrix.os }}
+          path: wheelhouse/*.whl
 
-      - name: Build wheel
-        run: |
-          python -m pip install build
-          python -m build --wheel --sdist --outdir wheelhouse
-
-      - name: Store wheels
-        uses: actions/upload-artifact@v4
+  portable:
+    name: Pure wheel and source distribution
+    runs-on: ubuntu-latest
+    steps:
+      - uses: actions/checkout@v6
+      - uses: astral-sh/setup-uv@v7
+      - run: uv build --sdist --out-dir wheelhouse
+      - run: uv build --wheel --out-dir wheelhouse
+        env:
+          ORIGAM_PURE_PYTHON: "1"
+      - uses: actions/upload-artifact@v4
         with:
-          name: wheels
-          path: wheelhouse/*
+          name: wheels-portable
+          path: |
+            wheelhouse/*.whl
+            wheelhouse/*.tar.gz
 
   test_wheels:
-    needs: build_wheels
-    name: Test wheels on ${{ matrix.os }} with ${{ matrix.python-version }}
+    needs: [binary_wheels, portable]
+    name: Install on ${{ matrix.os }} with ${{ matrix.python-version }}
     runs-on: ${{ matrix.os }}
     strategy:
       fail-fast: false  # to not fail all combinations if just one fail
       matrix:
         os: [windows-latest, ubuntu-latest, macos-latest]
         python-version: ["3.11", "3.12", "3.13", "3.14", "3.15"]
-
+    # no checkout here: `python -m pytest` would import ./origam, without its
+    # compiled kernels, and the wheel would not be tested at all
     steps:
-      - uses: actions/checkout@v6
-
-      - name: Install uv
-        uses: astral-sh/setup-uv@v7
-        with:
-          enable-cache: true
-
+      - uses: astral-sh/setup-uv@v7
       - uses: actions/setup-python@v6
         with:
           python-version: ${{ matrix.python-version }}
-
       - uses: actions/download-artifact@v7
         with:
-          name: wheels
+          pattern: wheels-*
+          merge-multiple: true
           path: wheelhouse
-
-      - name: Display downloaded artifacts
-        run: ls -l wheelhouse
-
-      # Set wheel filename differently for Unix vs Windows
-      - name: Get wheel filename (Unix)
-        if: runner.os != 'Windows'
-        run: echo "WHEELNAME=$(ls ./wheelhouse/origam-*none-any.whl)" >> $GITHUB_ENV
-
-      - name: Get wheel filename (Windows)
-        if: runner.os == 'Windows'
-        run: echo "WHEELNAME=$(ls ./wheelhouse/origam-*none-any.whl)" >> $env:GITHUB_ENV
-      - name: Install wheel and extras
-        run: uv pip install "${{ env.WHEELNAME }}[dev]"
-        env:
-          UV_SYSTEM_PYTHON: 1
-
-      - name: Run tests  # explicit commands as windows does not support make
-        run: python -m pytest
+      - name: The binary wheel wins over the pure one
+        run: |
+          uv pip install --system --only-binary origam --find-links wheelhouse "origam[dev]"
+          python -c "from origam import _design as d; assert d._kernels is not None"
+      - name: Test the installed package
+        run: python -m pytest -q --pyargs origam.tests.test_kernels origam.tests.test_design origam.tests.test_GAMs
 
   deploy:
-    name: Upload wheels to PyPI
+    name: Upload to PyPI
+    if: github.event_name == 'release'
     runs-on: ubuntu-latest
     needs: test_wheels
-
     permissions:
       id-token: write
-
     steps:
-      - uses: actions/download-artifact@v4
+      - uses: actions/download-artifact@v7
         with:
-          name: wheels
+          pattern: wheels-*
+          merge-multiple: true
           path: wheelhouse
-
       - name: Publish package to PyPI
         uses: pypa/gh-action-pypi-publish@release/v1
         with:
```

Patch de `pyproject.toml` :

```diff
diff --git a/pyproject.toml b/pyproject.toml
--- a/pyproject.toml
+++ b/pyproject.toml
@@ -71,6 +71,19 @@ origam = [
   "**/*.txt",
 ]
 
+[tool.cibuildwheel]
+# one stable-ABI wheel per platform serves every Python >= 3.11, plus one for
+# the free-threaded build, which has no stable ABI
+build = ["cp311-*", "cp314t-*"]
+skip = ["*-win32", "*_i686"]
+test-requires = ["pytest", "pandas"]  # pandas: conftest.py loads the datasets
+# from the installed wheel, not from the checkout; a build that failed quietly
+# (optional=True) must not be released
+test-command = """\
+python -c "from origam import _design as d; assert d._kernels is not None" && \
+python -m pytest -q --pyargs origam.tests.test_kernels origam.tests.test_design\
+"""
+
 [tool.black]
 line-length = 88
 skip-string-normalization = true
```

Patch de `setup.py` :

```diff
diff --git a/setup.py b/setup.py
--- a/setup.py
+++ b/setup.py
@@ -1,5 +1,6 @@
 """Build the optional C kernels; every other setting lives in pyproject.toml."""
 
+import os
 import sys
 import sysconfig
 
@@ -8,6 +9,9 @@ from setuptools import Extension, setup
 # The free-threaded builds have no stable ABI: they get a version-specific wheel.
 FREE_THREADED = bool(sysconfig.get_config_var("Py_GIL_DISABLED"))
 MSVC = sys.platform == "win32"
+# the release also ships one wheel without the kernels, for the platforms that
+# have no binary wheel (see .github/workflows/pypi.yml)
+PURE = os.environ.get("ORIGAM_PURE_PYTHON") == "1"
 
 kernels = Extension(
     "origam._kernels",
@@ -20,7 +24,9 @@ kernels = Extension(
     optional=True,
 )
 
+ABI3 = {"bdist_wheel": {"py_limited_api": "cp311"}}
+
 setup(
-    ext_modules=[kernels],
-    options=({} if FREE_THREADED else {"bdist_wheel": {"py_limited_api": "cp311"}}),
+    ext_modules=[] if PURE else [kernels],
+    options={} if PURE or FREE_THREADED else ABI3,
 )
```

### Annexe P-014 — Départ GLM

Branche `perf/glm-start`, retour à [l'ADR-014](#adr-014--démarrer-pirls-depuis-les-données-à-arbitrer).

**Tests, à appliquer en premier**

Nouveau fichier `origam/tests/test_glm_start.py` :

```python file=origam/tests/test_glm_start.py
"""PIRLS starts from the data: fewer iterations, same fixed point."""

import numpy as np
import pytest

from origam import LogisticGAM, PoissonGAM, s
from origam.distributions import DISTRIBUTIONS, BinomialDist
from origam.links import LINKS


def data(n=2000):
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (n, 4))
    return rng, X, np.sin(2 * np.pi * X).sum(axis=1)


@pytest.mark.parametrize(
    "name", ["poisson", "negative_binomial", "tweedie", "binomial"]
)
def test_the_start_is_inside_of_the_domain(name):
    link = LINKS["logit" if name == "binomial" else "log"]()
    dist = DISTRIBUTIONS[name]()
    mu = dist.start(np.array([0.0, 1.0]))
    assert np.isfinite(link.link(mu, dist)).all()
    if name == "binomial":
        counts = BinomialDist(levels=10)
        edge = counts.start(np.array([0.0, 10.0]))
        assert np.isfinite(link.link(edge, counts)).all()


def test_poisson_converges_in_fewer_iterations():
    """7 iterations from the least-squares fit of log(y), zeros at 0.01."""
    rng, X, eta = data()
    gam = PoissonGAM(s(0) + s(1) + s(2) + s(3)).fit(X, rng.poisson(np.exp(eta / 2)))
    assert len(gam.logs_["diffs"]) <= 6


@pytest.mark.parametrize("model", [PoissonGAM, LogisticGAM])
def test_the_fixed_point_does_not_depend_on_the_start(model):
    rng, X, eta = data()
    if model is PoissonGAM:
        y = rng.poisson(np.exp(eta / 2))
    else:
        y = (rng.uniform(size=len(eta)) < 1 / (1 + np.exp(-eta))).astype(int)
    settings = {"tol": 1e-11, "max_iter": 200}
    cold = model(s(0) + s(1), **settings).fit(X, y)
    warm = model(s(0) + s(1), **settings).fit(X, y[::-1])  # unrelated coefficients
    warm.fit(X, y)
    np.testing.assert_allclose(warm.predict_mu(X), cold.predict_mu(X), rtol=1e-9)
    assert warm.statistics_["edof"] == pytest.approx(cold.statistics_["edof"], rel=1e-9)
```

**Code**

Patch de `origam/distributions.py` :

```diff
diff --git a/origam/distributions.py b/origam/distributions.py
--- a/origam/distributions.py
+++ b/origam/distributions.py
@@ -99,6 +99,15 @@ class Distribution(Core):
         else:
             return np.sum(weights * self.V(mu) ** -1 * (y - mu) ** 2) / (len(mu) - edof)
 
+    def start(self, y):
+        """Mean of the first PIRLS step.
+
+        The data themselves, moved off the edges of the domain where the link
+        is infinite.
+        """
+        y = y.astype("float64")
+        return np.where(y == 0, 0.01, np.where(y == 1, 0.99, y))
+
     def irls_weights(self, y, mu, weights=None):
         """Optional residual-aware PIRLS weights for non-exponential
         families (#137).
@@ -285,6 +294,10 @@ class BinomialDist(Distribution):
         p = mu / self.levels
         return sp.stats.binom.logpmf(y, n, p)
 
+    def start(self, y):
+        """(y + 1/2) / (levels + 1): never on an edge of [0, levels]."""
+        return self.levels * (y + 0.5) / (self.levels + 1.0)
+
     @divide_weights
     def V(self, mu):
         """
@@ -393,6 +406,10 @@ class PoissonDist(Distribution):
         mu = mu * weights
         return sp.stats.poisson.logpmf(y, mu=mu)
 
+    def start(self, y):
+        """y + 0.1: strictly positive for the log link."""
+        return y + 0.1
+
     @divide_weights
     def V(self, mu):
         """
@@ -512,6 +529,10 @@ class NegativeBinomialDist(Distribution):
             y, n=self.alpha, p=1.0 / (1.0 + mu / self.alpha)
         )
 
+    def start(self, y):
+        """y, with the exact zeros moved to 0.1 for the log link."""
+        return np.where(y == 0, 0.1, y)
+
     @divide_weights
     def V(self, mu):
         """
@@ -1085,6 +1106,10 @@ class TweedieDist(Distribution):
             out[pos] = logsumexp(log_t, axis=1)
         return out
 
+    def start(self, y):
+        """y, with the exact zeros moved to 0.1 for the log link."""
+        return np.where(y == 0, 0.1, y)
+
     @divide_weights
     def V(self, mu):
         """
```

Patch de `origam/origam.py` :

```diff
diff --git a/origam/origam.py b/origam/origam.py
--- a/origam/origam.py
+++ b/origam/origam.py
@@ -1244,50 +1244,23 @@ class GAM(Core, MetaTermMixin):
             )
         return mask
 
-    def _initial_estimate(self, y, modelmat):
-        """
-        Makes an initial estimate for the model coefficients.
-
-        For a LinearGAM we simply initialize to small coefficients.
-
-        For other GAMs we transform the problem to the linear space
-        and solve an unpenalized version.
+    def _initial_estimate(self, y, design):
+        """Where PIRLS starts: ``(coef, mu)``.
 
-        Parameters
-        ----------
-        y : array-like of shape (n, )
-            containing target data
-        modelmat : Design of shape (n, m)
-            the structured model matrix
-
-        Returns
-        -------
-        coef : array of shape (m, ) containing the initial estimate for the model
-            coefficients
-
-        Notes
-        -----
-            This method implements the suggestions in
-            Wood, section 2.2.2 Geometry and IRLS convergence, pg 80
+        A LinearGAM starts from small coefficients and ``mu`` is None. The
+        other GAMs start from the data (McCullagh & Nelder 1989, section
+        2.5): the first PIRLS step is taken at ``mu`` and does not read
+        ``coef``. It is weighted and penalized like any other step, unlike
+        a least-squares fit of the transformed response.
         """
-        # do a simple initialization for LinearGAMs
+        m = design.shape[1]
         if isinstance(self, LinearGAM):
-            n, m = modelmat.shape
-            return np.ones(m) * np.sqrt(EPS)
-
-        # transform the problem to the linear scale
-        y = deepcopy(y).astype("float64")
-        y[y == 0] += 0.01  # edge case for log link, inverse link, and logit link
-        y[y == 1] -= 0.01  # edge case for logit link
-
-        y_ = self.link.link(y, self.distribution)
-        assert np.isfinite(y_).all(), (
+            return np.ones(m) * np.sqrt(EPS), None
+        mu = self.distribution.start(y)
+        assert np.isfinite(self.link.link(mu, self.distribution)).all(), (
             "transformed response values should be well-behaved."
         )
-
-        # solve the linear problem
-        N, rhs = modelmat.gram(np.ones(len(y)), y_)
-        return np.linalg.solve(load_diagonal(N), rhs)
+        return np.zeros(m), mu
 
     def _legacy_coef(self, E, W, mm, z, mask, m, n):
         """Legacy dense QR+SVD coefficient draw - the fallback rung's
@@ -1503,13 +1476,14 @@ class GAM(Core, MetaTermMixin):
         n, m = design.shape
 
         # initialize GLM coefficients if model is not yet fitted
+        start = None
         if (
             not self._is_fitted
             or len(self.coef_) != self.terms.n_coefs
             or not np.isfinite(self.coef_).all()
         ):
             # initialize the model
-            self.coef_ = self._initial_estimate(Y, design)
+            self.coef_, start = self._initial_estimate(Y, design)
 
         assert np.isfinite(self.coef_).all(), (
             f"coefficients should be well-behaved, but found: {self.coef_}"
@@ -1546,9 +1520,14 @@ class GAM(Core, MetaTermMixin):
             # regression target for beta must not contain the offset
             # (the offset enters only through mu, hence the weights and
             # the residual term - the standard GLM offset IRLS)
-            lp0 = design.dot(self.coef_)
-            lp = lp0 + offset
-            mu = self.link.mu(lp, self.distribution)
+            if start is None:
+                lp0 = design.dot(self.coef_)
+                lp = lp0 + offset
+                mu = self.link.mu(lp, self.distribution)
+            else:  # first step of a new GLM
+                mu, start = start, None
+                lp = self.link.link(mu, self.distribution)
+                lp0 = lp - offset
             W = self._W(mu, weights, y)  # create pirls weight matrix
             w = np.asarray(W.diagonal()).ravel()
 
```

**Références**, dans un commit séparé :

```bash apply
python -m origam.tests.golden_harness record
```

