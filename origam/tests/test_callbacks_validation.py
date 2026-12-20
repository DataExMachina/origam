"""Regression tests for callback validation (issues #596, #573)."""

import numpy as np

from origam.callbacks import Accuracy, CallBack, validate_callback


def test_callback_local_variables_are_not_treated_as_arguments():
    class CallbackWithLocals(CallBack):
        def on_loop_start(self, gam, y, mu):
            unused_local = 42  # noqa: F841
            return np.mean(y == (mu > 0.5))

    cb = validate_callback(CallbackWithLocals())
    out = cb.on_loop_start(gam=None, y=np.array([1.0, 0.0]), mu=np.array([0.9, 0.1]))
    assert out == 1.0


def test_subclass_override_is_validated_like_the_pirls_loop_calls_it():
    class MyAccuracy(Accuracy):
        def on_loop_start(self, y, mu):
            return np.mean(y == (mu > 0.5))

    cb = validate_callback(MyAccuracy())
    # _pirls calls callbacks with its whole local namespace (see _on_loop_start)
    variables = dict(
        gam=None,
        y=np.array([1.0, 0.0]),
        mu=np.array([0.9, 0.1]),
        lp=np.zeros(2),
        modelmat=None,
        W=None,
        mask=None,
        pseudo_data=None,
        WB=None,
    )
    assert cb.on_loop_start(**variables) == 1.0
