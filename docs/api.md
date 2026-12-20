# API reference

The docstrings are rendered from the source (numpydoc format).

## Models

::: origam.origam.GAM
    options:
      members: false

::: origam.origam.LinearGAM
::: origam.origam.LogisticGAM
::: origam.origam.PoissonGAM
::: origam.origam.GammaGAM
::: origam.origam.InvGaussGAM
::: origam.origam.TGAM
::: origam.origam.TweedieGAM
::: origam.origam.QuantileGAM
::: origam.origam.NegativeBinomialGAM
::: origam.origam.ExpectileGAM
::: origam.origam.ZeroInflatedPoissonGAM

## Terms

::: origam.terms.Term
::: origam.terms.SplineTerm
::: origam.terms.LinearTerm
::: origam.terms.FactorTerm
::: origam.terms.TensorTerm
::: origam.terms.Intercept
::: origam.terms.TermList

The term-construction functions:

::: origam.terms.s
::: origam.terms.f
::: origam.terms.l
::: origam.terms.te
::: origam.terms.ti
::: origam.terms.intercept

## Distributions

::: origam.distributions.Distribution
    options:
      members: false

::: origam.distributions.NormalDist
::: origam.distributions.BinomialDist
::: origam.distributions.PoissonDist
::: origam.distributions.GammaDist
::: origam.distributions.InvGaussDist
::: origam.distributions.TDist
::: origam.distributions.TweedieDist
::: origam.distributions.AsymmetricLaplaceDist
::: origam.distributions.NegativeBinomialDist

## Links

::: origam.links.Link
    options:
      members: false

::: origam.links.IdentityLink
::: origam.links.LogitLink
::: origam.links.LogLink
::: origam.links.InverseLink
::: origam.links.InvSquaredLink

## Callbacks

::: origam.callbacks.CallBack
    options:
      members: false

::: origam.callbacks.Deviance
::: origam.callbacks.Diffs
::: origam.callbacks.Accuracy
::: origam.callbacks.Coef

## Utilities

::: origam.utils.check_X
::: origam.utils.check_y
::: origam.utils.check_array
