"""GAM toolkit"""

from importlib.metadata import PackageNotFoundError, version

from origam.origam import (
    GAM,
    ExpectileGAM,
    GammaGAM,
    InvGaussGAM,
    LinearGAM,
    TDist,
    TweedieDist,
    AsymmetricLaplaceDist,
    LogisticGAM,
    PoissonGAM,
    NegativeBinomialGAM,
    TGAM,
    TweedieGAM,
    ZeroInflatedPoissonGAM,
    QuantileGAM,
)
from origam.terms import f, intercept, l, s, ti, te

__all__ = [
    "GAM",
    "LinearGAM",
    "LogisticGAM",
    "GammaGAM",
    "PoissonGAM",
    "NegativeBinomialGAM",
    "TGAM",
    "TDist",
    "TweedieDist",
    "TweedieGAM",
    "ZeroInflatedPoissonGAM",
    "QuantileGAM",
    "AsymmetricLaplaceDist",
    "InvGaussGAM",
    "ExpectileGAM",
    "l",
    "s",
    "f",
    "te",
    "ti",
    "intercept",
]


__version__ = "0.0.0"  # placeholder for dynamic versioning
try:
    __version__ = version("origam")
except PackageNotFoundError:
    # package is not installed
    pass
