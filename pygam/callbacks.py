"""CallBacks"""

from functools import wraps

import numpy as np

from pygam.core import Core


def validate_callback_data(method):
    """
    Wraps a callback's method to pull the desired arguments from the vars dict
    also checks to ensure the method's arguments are in the vars dict.

    Parameters
    ----------
    method : callable

    Returns
    -------
    validated callable
    """

    @wraps(method)
    def method_wrapper(*args, **kwargs):
        """
        Pulls the desired arguments from the vars dict and validates that
        the method's parameters are present.

        Returns
        -------
        method's output
        """
        # parameters only: co_varnames also contains locals assigned in the body (#596)
        n_args = method.__code__.co_argcount + method.__code__.co_kwonlyargcount
        expected = method.__code__.co_varnames[:n_args]

        # rename current gam object
        if "self" in kwargs:
            gam = kwargs["self"]
            del kwargs["self"]
            kwargs["gam"] = gam

        # loop once to check any missing
        missing = []
        for e in expected:
            if e == "self":
                continue
            if e not in kwargs:
                missing.append(e)
        assert len(missing) == 0, "CallBack cannot reference: {}".format(
            ", ".join(missing)
        )

        # loop again to extract desired
        kwargs_subset = {}
        for e in expected:
            if e == "self":
                continue
            kwargs_subset[e] = kwargs[e]

        return method(*args, **kwargs_subset)

    return method_wrapper


def validate_callback(callback):
    """
    Validates a callback's on_loop_start and on_loop_end methods.

    Idempotent: methods are wrapped exactly once (marked on the underlying
    function), so subclass overrides are validated when they are seen, even
    though the base class was already validated (#573).

    Parameters
    ----------
    callback : Callback object

    Returns
    -------
    validated callback
    """
    assert hasattr(callback, "on_loop_start") or hasattr(callback, "on_loop_end"), (
        "callback must have `on_loop_start` or `on_loop_end` method"
    )
    # class decoration (isinstance(callback, type)) installs on the class
    # itself; instance validation installs on the instance's class so
    # binding happens at call time and deepcopy'd copies stay self-contained
    target = callback if isinstance(callback, type) else type(callback)
    for name in ("on_loop_start", "on_loop_end"):
        method = getattr(callback, name, None)
        if method is None:
            continue
        func = getattr(method, "__func__", method)
        if getattr(func, "_is_validated", False):
            continue
        # wrap the plain function, never the bound method: a bound-method
        # wrapper would pin its closure to this instance (#573)
        wrapped = validate_callback_data(func)
        wrapped._is_validated = True
        setattr(target, name, wrapped)
    return callback


class CallBack(Core):
    """
    Base CallBack

    Parameters
    ----------
    """

    def __init__(self, name=None):
        super(CallBack, self).__init__(name=name)


@validate_callback
class Deviance(CallBack):
    """
    Deviance CallBack class

    Useful for capturing the Deviance of a model on training data
    at each iteration

    Parameters
    ----------
    """

    def __init__(self):
        super(Deviance, self).__init__(name="deviance")

    def on_loop_start(self, gam, y, mu):
        """
        Runs the method at loop start.

        Parameters
        ----------
        gam : GAM instance
        y : array-like of length n
            target data
        mu : array-like of length n
            expected value data

        Returns
        -------
        deviance : np.array of length n
        """
        return gam.distribution.deviance(y=y, mu=mu, scaled=False).sum()


@validate_callback
class Accuracy(CallBack):
    """
    Accuracy CallBack

    Useful for capturing the accuracy of a model on training data
    at each iteration

    Parameters
    ----------
    """

    def __init__(self):
        super(Accuracy, self).__init__(name="accuracy")

    def on_loop_start(self, y, mu):
        """
        Runs the method at start of each optimization loop.

        Parameters
        ----------
        y : array-like of length n
            target data
        mu : array-like of length n
            expected value data

        Returns
        -------
        accuracy : np.array of length n
        """
        return np.mean(y == (mu > 0.5))


@validate_callback
class Diffs(CallBack):
    """
    Differences Callback

    Useful for capturing the differences in model coefficient norms between
    iterations

    Parameters
    ----------
    """

    def __init__(self):
        super(Diffs, self).__init__(name="diffs")

    def on_loop_end(self, diff):
        """
        Runs the method at end of each optimization loop.

        Parameters
        ----------
        diff : float

        Returns
        -------
        diff : float
        """
        return diff


@validate_callback
class Coef(CallBack):
    """
    Coefficients CallBack

    Useful for capturing the models coefficients at each iteration

    Parameters
    ----------
    """

    def __init__(self):
        super(Coef, self).__init__(name="coef")

    def on_loop_start(self, gam):
        """
        Runs the method at start of each optimization loop.

        Parameters
        ----------
        gam : float

        Returns
        -------
        coef_ : list of floats
        """
        return gam.coef_


CALLBACKS = {"deviance": Deviance, "diffs": Diffs, "accuracy": Accuracy, "coef": Coef}
