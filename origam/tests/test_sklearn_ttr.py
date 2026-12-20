"""sklearn TransformedTargetRegressor compatibility tests (#479, #333)."""

import numpy as np
from sklearn.compose import TransformedTargetRegressor

from origam import LinearGAM, s


def test_ttr_fit_predict():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, 80)[:, None]
    y = np.exp(0.5 + np.sin(2 * np.pi * X[:, 0])) + rng.normal(0, 0.1, 80)

    ttr = TransformedTargetRegressor(
        regressor=LinearGAM(s(0)), func=np.log, inverse_func=np.exp
    )
    ttr.fit(X, y)
    preds = ttr.predict(X)
    assert preds.shape == (len(X),)
    assert np.isfinite(preds).all()


def test_ttr_get_params_contains_regressor():
    ttr = TransformedTargetRegressor(regressor=LinearGAM(s(0)))
    params = ttr.get_params()
    assert isinstance(params["regressor"], LinearGAM)
