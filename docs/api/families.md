# Distributions and links

A family is a distribution of the response and a link function: the classes
of [Models](models.md) pair them for you. Use these with the base
[`GAM`][origam.origam.GAM] to build another pair, such as
`GAM(distribution="gamma", link="log")`.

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
