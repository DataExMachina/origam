from pygam.core import Core, nice_repr


def test_Core_class():
    """
    test attributes of core class
    """
    c = Core()
    assert c._name is None

    c = Core(name="cat", line_width=70, line_offset=3)
    assert c._name == "cat"
    assert c._line_width == 70
    assert c._line_offset == 3


def test_nice_repr():
    """
    test a simple repr for a fake object
    """
    param_kvs = {}
    out = nice_repr("hi", param_kvs, line_width=30, line_offset=5, decimals=3)
    assert out == "hi()"


def test_nice_repr_more_attrs():
    """
    test a simple repr for a fake object with more attrs
    """
    param_kvs = {"color": "blue", "n_ears": 3, "height": 1.3336}
    out = nice_repr("hi", param_kvs, line_width=60, line_offset=5, decimals=3)
    assert out == "hi(color='blue', height=1.334, n_ears=3)"


class TestCoreParams:
    """
    unit tests for Core.get_params / set_params (#566)
    """

    def test_get_params_roundtrip_set_params(self):
        c = Core(name="cat")
        c.some_param = 5
        params = c.get_params()
        assert params["some_param"] == 5

        c2 = Core(name="dog")
        c2.set_params(some_param=5, force=True)
        assert c2.some_param == 5

    def test_set_params_force_sets_unknown(self):
        c = Core(name="cat")
        c.set_params(brand_new=1, force=True)
        assert c.brand_new == 1

    def test_get_params_deep_returns_dict_copy(self):
        c = Core(name="cat")
        c._private_thing = {"a": 1}
        params = c.get_params(deep=True)
        params["injected"] = 1
        del params["_private_thing"]
        # the mapping is a copy: structural changes do not reach the object
        assert "_private_thing" in c.__dict__
        assert "injected" not in c.__dict__

    def test_get_params_excludes_private_and_fitted(self):
        c = Core(name="cat")
        c.public_param = 1
        c._private_param = 2
        c.fitted_ = 3
        assert c.get_params() == {"public_param": 1}
        deep = c.get_params(deep=True)
        assert "fitted_" not in deep
        assert deep["_private_param"] == 2

    def test_exclude_list_hides_params(self):
        c = Core(name="cat")
        c._exclude = ["hidden"]
        c.hidden = 1
        c.shown = 2
        assert "hidden" not in c.get_params()
        assert "shown" in c.get_params()
