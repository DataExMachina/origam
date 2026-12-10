"""sklearn >= 1.6 estimator tags protocol tests (#481, #422)."""

import numpy as np
from sklearn.utils import Tags

from pygam import LinearGAM, LogisticGAM, PoissonGAM, s


def test_gam_implements_sklearn_tags():
    for gam in [LinearGAM(s(0)), PoissonGAM(s(0))]:
        tags = gam.__sklearn_tags__()
        assert isinstance(tags, Tags)
        assert tags.estimator_type == "regressor"
        assert tags.target_tags.required


def test_logistic_gam_classifier_tags():
    tags = LogisticGAM(s(0)).__sklearn_tags__()
    assert tags.estimator_type == "classifier"
    assert tags.classifier_tags is not None


def test_tags_work_without_fitting():
    tags = LinearGAM(s(0)).__sklearn_tags__()
    assert tags.requires_fit
