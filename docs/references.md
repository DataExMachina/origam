# References

The full list of scientific references behind origam's implementation.
The essentials are also cited on the [Home](index.md) page; the pyGAM
citation lives in the README's acknowledgments.

1. Simon N. Wood (2006). *Generalized Additive Models: An Introduction
   with R* — the foundational GAM text.
2. Hastie, Tibshirani & Friedman. *The Elements of Statistical
   Learning* — the statistical framing.
3. James, Witten, Hastie, Tibshirani & Taylor. *An Introduction to
   Statistical Learning with Applications in Python*.
4. Eilers & Marx (1996). *Flexible Smoothing with B-splines and
   Penalties* — P-splines, the basis origam's smooths build on.
5. Larsen (2015). *GAM: The Predictive Modeling Silver Bullet*.
6. Eilers, Marx & Durbán (2015). *Twenty Years of P-splines*.
7. Wood & Fasiolo (2017). *A Generalized Fellner-Schall Method for
   Smoothing Parameter Optimization* — the smoothing-parameter update
   `GAM.fit_fs` implements.
8. Marra & Wood (2011). *Practical Variable Selection for Generalized
   Additive Models* — the variable-selection method
   `GAM.select_terms` implements.
9. Wood (2011). *Fast Stable Restricted Maximum Likelihood and
   Marginal Likelihood Estimation of Semiparametric Generalized Linear
   Models* — the REML criterion behind origam's statistics (available
   for Gaussian models with the identity link).
