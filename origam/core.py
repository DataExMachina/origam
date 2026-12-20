"""Core Classes"""

import numpy as np

from origam.utils import flatten, round_to_n_decimal_places


def nice_repr(
    name,
    param_kvs,
    line_width=30,
    line_offset=5,
    decimals=3,
    args=None,
    flatten_attrs=True,
):
    """
    Tool to do a nice repr of a class.

    Parameters
    ----------
    name : str
        class name
    param_kvs : dict
        dict containing class parameters names as keys,
        and the corresponding values as values
    line_width : int
        desired maximum line width.
        default: 30
    line_offset : int
        desired offset for new lines
        default: 5
    decimals : int
        number of decimal places to keep for float values
        default: 3

    Returns
    -------
    out : str
        nicely formatted repr of class instance
    """
    if not param_kvs and not args:
        # if the object has no params it's easy
        return f"{name}()"

    # sort keys and values
    ks = list(param_kvs.keys())
    vs = list(param_kvs.values())
    idxs = np.argsort(ks)
    param_kvs = [(ks[i], vs[i]) for i in idxs]

    if args is not None:
        param_kvs = [(None, arg) for arg in args] + param_kvs

    param_kvs = param_kvs[::-1]
    out = ""
    current_line = name + "("
    while len(param_kvs) > 0:
        # flatten sub-term properties, but not `terms`
        k, v = param_kvs.pop()
        if flatten_attrs and k != "terms":
            v = flatten(v)

        # round the floats first
        if issubclass(v.__class__, (float, np.ndarray)):
            v = round_to_n_decimal_places(v, n=decimals)
            v = str(v)
        else:
            v = repr(v)

        # handle args
        if k is None:
            param = f"{v},"
        else:
            param = f"{k}={v},"

        # print
        if len(current_line + param) <= line_width:
            current_line += param
        else:
            out += current_line + "\n"
            current_line = " " * line_offset + param

        if len(current_line) < line_width and len(param_kvs) > 0:
            current_line += " "

    out += current_line[:-1]  # remove trailing comma
    out += ")"
    return out


class Core:
    """
    Creates an instance of the Core class.

    comes loaded with useful methods

    Parameters
    ----------
    name : str, default: None
    line_width : int, default: 70
        number of characters to print on a line
    line_offset : int, default: 3
        number of characters to indent after the first line

    Returns
    -------
    self
    """

    def __init__(self, name=None, line_width=70, line_offset=3):
        self._name = name
        self._line_width = line_width
        self._line_offset = line_offset

        if not hasattr(self, "_exclude"):
            self._exclude = []

        if not hasattr(self, "_include"):
            self._include = []

    def __str__(self):
        """__str__ method."""
        if self._name is None:
            return self.__repr__()
        return self._name

    def __repr__(self):
        """__repr__ method."""
        name = self.__class__.__name__
        return nice_repr(
            name,
            self.get_params(),
            line_width=self._line_width,
            line_offset=self._line_offset,
            decimals=4,
            args=None,
        )

    def get_params(self, deep=False):
        """
        Returns a dict of all of the object's user-facing parameters.

        Parameters
        ----------
        deep : boolean, default: False
            when True, also gets non-user-facing parameters

        Returns
        -------
        dict
        """
        # never hand out the live __dict__: callers must be able to mutate
        # the returned mapping without mutating the estimator (#496, #522)
        attrs = dict(self.__dict__)
        for attr in self._include:
            attrs[attr] = getattr(self, attr)

        if deep is True:
            # fitted state (trailing underscore) is an outcome, not a parameter (#521)
            return dict(
                [(k, v) for k, v in attrs.items() if k[-1] != "_"]
            )
        return dict(
            [
                (k, v)
                for k, v in list(attrs.items())
                if (k[0] != "_") and (k[-1] != "_") and (k not in self._exclude)
            ]
        )

    def set_params(self, deep=False, force=False, **parameters):
        """
        Sets an object's parameters.

        Parameters
        ----------
        deep : boolean, default: False
            when True, also sets non-user-facing parameters
        force : boolean, default: False
            when True, also sets parameters that the object does not already
            have
        **parameters : parameters to set

        Returns
        -------
        self
        """
        param_names = list(self.get_params(deep=deep).keys()) + list(
            getattr(self, "_plural", [])
        )
        for parameter, value in parameters.items():
            if "__" in parameter:
                # nested routing, e.g. terms__n_splines=25 (#580)
                parent_name, sub_name = parameter.split("__", 1)
                if not hasattr(self, parent_name):
                    raise ValueError(
                        f"unknown parameter: {parameter} "
                        f"(no attribute {parent_name})"
                    )
                parent = getattr(self, parent_name)
                try:
                    sub_params = vars(parent)
                except TypeError:
                    sub_params = {}
                parent_plural = list(getattr(parent, "_plural", []))
                admissible_sub = parent_plural + [
                    k
                    for k in sub_params
                    if not k.startswith("_") and k[-1] != "_"
                ]
                # stricter than the top level: no private or fitted
                # attributes, no method names; force does not bypass this.
                # documented _plural names keep their trailing underscores
                if sub_name not in admissible_sub or (
                    sub_name != sub_name.strip("_")
                    and sub_name not in parent_plural
                ):
                    raise ValueError(f"unknown parameter: {parameter}")
                setattr(parent, sub_name, value)
            elif (
                parameter in param_names
                or force
                or (hasattr(self, parameter) and parameter == parameter.strip("_"))
            ):
                if hasattr(self, parameter) and callable(getattr(self, parameter)):
                    raise ValueError(
                        f"cannot set parameter {parameter!r}: "
                        "it would shadow a method"
                    )
                setattr(self, parameter, value)
            else:
                raise ValueError(
                    f"unknown parameter: {parameter}. "
                    f"Valid parameters: {sorted(set(param_names))}"
                )
        return self
