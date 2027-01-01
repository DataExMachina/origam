# API reference

- [Models](models.md): `GAM`, and one class per family such as `LinearGAM`.
- [Terms](terms.md): `s()`, `f()`, `l()`, `te()`, `ti()`.
- [Distributions and links](families.md): to build another family.
- [Callbacks and checks](utilities.md): to follow the solver, to check inputs.

## Find a method

Every model shares the methods of [`GAM`][origam.origam.GAM].

| To… | Call |
|---|---|
| fit a model | [`fit`][origam.origam.GAM.fit] |
| choose the smoothing | [`fit_fs`][origam.origam.GAM.fit_fs] or [`gridsearch`][origam.origam.GAM.gridsearch] |
| predict | [`predict`][origam.origam.GAM.predict], and [`predict_proba`][origam.origam.LogisticGAM.predict_proba] for `LogisticGAM` |
| bound the average response | [`confidence_intervals`][origam.origam.GAM.confidence_intervals] |
| bound a new observation | [`prediction_intervals`][origam.origam.GAM.prediction_intervals] |
| draw the effect of a term | [`generate_X_grid`][origam.origam.GAM.generate_X_grid], then [`partial_dependence`][origam.origam.GAM.partial_dependence] |
| print the statistics | [`summary`][origam.origam.GAM.summary] |
| measure the fit | [`score`][origam.origam.GAM.score] and [`deviance_residuals`][origam.origam.GAM.deviance_residuals] |
| keep only the useful terms | [`select_terms`][origam.origam.GAM.select_terms] |
| simulate the uncertainty | [`sample`][origam.origam.GAM.sample] |
| save and load a model | [`save`][origam.origam.GAM.save] and [`load`][origam.origam.GAM.load] |
