# Models

## The base class

Every model is a `GAM`, and shares its methods.

::: origam.origam.GAM

## One class per family

Each sets a distribution and a link, and adds what its family needs.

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
