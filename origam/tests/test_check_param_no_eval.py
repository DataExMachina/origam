"""Security regression test: check_param must never eval() user-derived strings.

CWE-95 (eval injection): the previous implementation composed
``eval("np." + repr(param_dt) + constraint)``, so an object whose ``__repr__``
returns code (and whose ``__float__`` passes the dtype check) gained code
execution inside pyGAM.
"""

import pytest

from origam.utils import check_param


def test_check_param_never_evaluates_repr(tmp_path):
    canary = tmp_path / "canary"

    class Evil:
        def __float__(self):
            return 1.0

        def __eq__(self, other):
            # cooperative lie: passes pyGAM's dtype check so the repr reaches eval()
            return True

        def __hash__(self):
            return 1

        def __repr__(self):
            # if this string is ever eval'd, the canary file is created
            return (
                f"1 if False else "
                f"__import__('pathlib').Path('{canary}').write_text('p')"
            )

    with pytest.raises((TypeError, ValueError)):
        check_param([Evil()], param_name="lam", dtype="float", constraint="> 0")

    assert not canary.exists(), "check_param executed user-derived code via eval()"


def test_check_param_still_validates_numeric_constraints():
    assert check_param(5, param_name="max_iter", dtype="int", constraint=">=1") == 5
    with pytest.raises(ValueError):
        check_param(0, param_name="max_iter", dtype="int", constraint=">=1")
