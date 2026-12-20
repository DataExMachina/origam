"""Review round-1 regression test: callback wrappers must survive deepcopy."""

from copy import deepcopy

import numpy as np

from origam import LinearGAM, s
from origam.callbacks import Deviance


class CountingDeviance(Deviance):
    """Stateful callback: state must belong to the instance it is attached to."""

    def __init__(self):
        super().__init__()
        self.count = 0

    def on_loop_start(self, gam, y, mu):
        self.count += 1
        return super().on_loop_start(gam=gam, y=y, mu=mu)


def test_deepcopy_keeps_callback_state_local():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, 50)[:, None]
    y = np.sin(2 * np.pi * X[:, 0]) + rng.normal(0, 0.1, 50)

    original = LinearGAM(s(0), callbacks=[CountingDeviance()])
    original.fit(X, y)
    assert original.callbacks[0].count > 0

    copy = deepcopy(original)
    copy.fit(X, y)
    # the copy's callback must count its own iterations, not the original's
    assert copy.callbacks[0].count > 0
    original_count = original.callbacks[0].count
    copy.fit(X, y)
    assert original.callbacks[0].count == original_count
