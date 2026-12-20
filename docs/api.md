# API reference

The docstrings are rendered from the source (numpydoc format).

## Models

::: pygam.pygam.GAM
    options:
      members: false

::: pygam.pygam.LinearGAM
::: pygam.pygam.LogisticGAM
::: pygam.pygam.PoissonGAM
::: pygam.pygam.GammaGAM
::: pygam.pygam.InvGaussGAM
::: pygam.pygam.TGAM
::: pygam.pygam.TweedieGAM
::: pygam.pygam.QuantileGAM
::: pygam.pygam.NegativeBinomialGAM
::: pygam.pygam.ExpectileGAM
::: pygam.pygam.ZeroInflatedPoissonGAM

## Terms

::: pygam.terms.Term
::: pygam.terms.SplineTerm
::: pygam.terms.LinearTerm
::: pygam.terms.FactorTerm
::: pygam.terms.TensorTerm
::: pygam.terms.Intercept
::: pygam.terms.TermList

The term-construction functions:

::: pygam.terms.s
::: pygam.terms.f
::: pygam.terms.l
::: pygam.terms.te
::: pygam.terms.ti
::: pygam.terms.intercept

## Distributions

::: pygam.distributions.Distribution
    options:
      members: false

::: pygam.distributions.NormalDist
::: pygam.distributions.BinomialDist
::: pygam.distributions.PoissonDist
::: pygam.distributions.GammaDist
::: pygam.distributions.InvGaussDist
::: pygam.distributions.TDist
::: pygam.distributions.TweedieDist
::: pygam.distributions.AsymmetricLaplaceDist
::: pygam.distributions.NegativeBinomialDist

## Links

::: pygam.links.Link
    options:
      members: false

::: pygam.links.IdentityLink
::: pygam.links.LogitLink
::: pygam.links.LogLink
::: pygam.links.InverseLink
::: pygam.links.InvSquaredLink

## Callbacks

::: pygam.callbacks.CallBack
    options:
      members: false

::: pygam.callbacks.Deviance
::: pygam.callbacks.Diffs
::: pygam.callbacks.Accuracy
::: pygam.callbacks.Coef

## Utilities

::: pygam.utils.check_X
::: pygam.utils.check_y
::: pygam.utils.check_array
