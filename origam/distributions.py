"""Distributions"""

import warnings
from abc import ABCMeta, abstractmethod
from functools import wraps

import numpy as np
import scipy as sp
from scipy.special import gammaln, logsumexp

from origam.core import Core
from origam.utils import ylogydu


def multiply_weights(deviance):
    @wraps(deviance)
    def multiplied(self, y, mu, weights=None, **kwargs):
        if weights is None:
            weights = np.ones_like(mu)
        return deviance(self, y, mu, **kwargs) * weights

    return multiplied


def divide_weights(V):
    @wraps(V)
    def divided(self, mu, weights=None, **kwargs):
        if weights is None:
            weights = np.ones_like(mu)
        return V(self, mu, **kwargs) / weights

    return divided


class Distribution(Core):
    """
    Base Distribution class.

    Parameters
    ----------
    name : str, default: None
    scale : float or None, default: None
        scale/standard deviation of the distribution
    """

    __metaclass__ = ABCMeta

    # support of the response values; private so it never enters get_params.
    # _domain_open flags whether the lower/upper bound is exclusive.
    _domain = (-np.inf, np.inf)
    _domain_open = (False, False)
    _domain_str = "(-inf, inf)"

    def __init__(self, name=None, scale=None):
        self.scale = scale
        self._known_scale = self.scale is not None
        super(Distribution, self).__init__(name=name)
        if not self._known_scale:
            self._exclude += ["scale"]

    def _in_domain(self, y):
        """Boolean mask of the response values inside the distribution support."""
        low, high = self._domain
        low_open, high_open = self._domain_open
        if low_open:
            inside = y > low
        else:
            inside = y >= low
        if high_open:
            inside = inside & (y < high)
        else:
            inside = inside & (y <= high)
        return inside

    def phi(self, y, mu, edof, weights):
        """
        Related to GLM scale parameter.
        for Binomial and Poisson families this is unity
        for Normal family this is variance.

        Parameters
        ----------
        y : array-like of length n
            target values
        mu : array-like of length n
            expected values
        edof : float
            estimated degrees of freedom
        weights : array-like shape (n,) or None, default: None
            sample weights
            if None, defaults to array of ones

        Returns
        -------
        scale : estimated model scale
        """
        if self._known_scale:
            return self.scale**2
        else:
            return np.sum(weights * self.V(mu) ** -1 * (y - mu) ** 2) / (len(mu) - edof)

    def irls_weights(self, y, mu, weights=None):
        """Optional residual-aware PIRLS weights for non-exponential
        families (#137).

        Returns the complete PIRLS weight vector (the diagonal of the
        weight matrix `_W` builds) or ``None`` for the default
        exponential-family form ``w / (g'^2 * V(mu))``. The base
        implementation returns ``None``: only families whose working
        weights depend on the residuals (e.g. the t distribution's
        robust downweighting) override this.
        """
        return None

    @abstractmethod
    def sample(self, mu):
        """
        Return random samples from this distribution.

        Parameters
        ----------
        mu : array-like of shape n_samples or shape (n_simulations, n_samples)
            expected values

        Returns
        -------
        random_samples : np.array of same shape as mu
        """
        pass


class NormalDist(Distribution):
    """
    Normal Distribution

    Parameters
    ----------
    scale : float or None, default: None
        scale/standard deviation of the distribution
    """

    def __init__(self, scale=None):
        super(NormalDist, self).__init__(name="normal", scale=scale)

    def log_pdf(self, y, mu, weights=None):
        """
        Computes the log of the pdf or pmf of the values under the current distribution.

        Parameters
        ----------
        y : array-like of length n
            target values
        mu : array-like of length n
            expected values
        weights : array-like shape (n,) or None, default: None
            sample weights
            if None, defaults to array of ones

        Returns
        -------
        pdf/pmf : np.array of length n
        """
        if weights is None:
            weights = np.ones_like(mu)
        # sample weights enter the variance (precision), not the std
        scale = self.scale / weights**0.5
        return sp.stats.norm.logpdf(y, loc=mu, scale=scale)

    @divide_weights
    def V(self, mu):
        """
        Glm Variance function.

        if
            Y ~ ExpFam(theta, scale=phi)
        such that
            E[Y] = mu = b'(theta)
        and
            Var[Y] = b''(theta) * phi / w

        then we seek V(mu) such that we can represent Var[y] as a fn of mu:
            Var[Y] = V(mu) * phi

        ie
            V(mu) = b''(theta) / w

        Parameters
        ----------
        mu : array-like of length n
            expected values

        Returns
        -------
        V(mu) : np.array of length n
        """
        return np.ones_like(mu)

    @multiply_weights
    def deviance(self, y, mu, scaled=True):
        """
        Model deviance.

        for a gaussian linear model, this is equal to the SSE

        Parameters
        ----------
        y : array-like of length n
            target values
        mu : array-like of length n
            expected values
        scaled : boolean, default: True
            whether to divide the deviance by the distribution scale

        Returns
        -------
        deviances : np.array of length n
        """
        dev = (y - mu) ** 2
        if scaled:
            dev /= self.scale**2
        return dev

    def sample(self, mu):
        """
        Return random samples from this Normal distribution.

        Samples are drawn independently from univariate normal distributions
        with means given by the values in `mu` and with standard deviations
        equal to the `scale` attribute if it exists otherwise 1.0.

        Parameters
        ----------
        mu : array-like of shape n_samples or shape (n_simulations, n_samples)
            expected values

        Returns
        -------
        random_samples : np.array of same shape as mu
        """
        standard_deviation = self.scale if self.scale else 1.0
        return np.random.normal(loc=mu, scale=standard_deviation, size=None)


class BinomialDist(Distribution):
    """
    Binomial Distribution

    Parameters
    ----------
    levels : int of None, default: 1
        number of trials in the binomial distribution
    """

    def __init__(self, levels=1):
        if levels is None:
            levels = 1
        self.levels = levels
        super(BinomialDist, self).__init__(name="binomial", scale=1.0)
        self._exclude.append("scale")
        self._domain = (0.0, self.levels)
        self._domain_open = (False, False)
        self._domain_str = "[0, {}]".format(self.levels)

    def log_pdf(self, y, mu, weights=None):
        """
        Computes the log of the pdf or pmf of the values under the current distribution.

        Parameters
        ----------
        y : array-like of length n
            target values
        mu : array-like of length n
            expected values
        weights : array-like shape (n,) or None, default: None
            sample weights
            if None, defaults to array of ones

        Returns
        -------
        pdf/pmf : np.array of length n
        """
        if weights is None:
            weights = np.ones_like(mu)
        n = self.levels
        p = mu / self.levels
        return sp.stats.binom.logpmf(y, n, p)

    @divide_weights
    def V(self, mu):
        """
        Glm Variance function.

        computes the variance of the distribution

        Parameters
        ----------
        mu : array-like of length n
            expected values

        Returns
        -------
        variance : np.array of length n
        """
        return mu * (1 - mu / self.levels)

    @multiply_weights
    def deviance(self, y, mu, scaled=True):
        """
        Model deviance.

        for a bernoulli logistic model, this is equal to the twice the
        negative loglikelihod.

        Parameters
        ----------
        y : array-like of length n
            target values
        mu : array-like of length n
            expected values
        scaled : boolean, default: True
            whether to divide the deviance by the distribution scaled

        Returns
        -------
        deviances : np.array of length n
        """
        dev = 2 * (ylogydu(y, mu) + ylogydu(self.levels - y, self.levels - mu))
        if scaled:
            dev /= self.scale
        return dev

    def sample(self, mu):
        """
        Return random samples from this Normal distribution.

        Parameters
        ----------
        mu : array-like of shape n_samples or shape (n_simulations, n_samples)
            expected values

        Returns
        -------
        random_samples : np.array of same shape as mu
        """
        number_of_trials = self.levels
        success_probability = mu / number_of_trials
        return np.random.binomial(n=number_of_trials, p=success_probability, size=None)


class PoissonDist(Distribution):
    """
    Poisson Distribution

    Parameters
    ----------
    """

    def __init__(self):
        super(PoissonDist, self).__init__(name="poisson", scale=1.0)
        self._exclude.append("scale")
        self._domain = (0.0, np.inf)
        self._domain_open = (False, True)
        self._domain_str = "[0, inf)"

    def log_pdf(self, y, mu, weights=None):
        """
        Computes the log of the pdf or pmf of the values under the current distribution.

        Parameters
        ----------
        y : array-like of length n
            target values
        mu : array-like of length n
            expected values
        weights : array-like shape (n,) or None, default: None
            containing sample weights
            if None, defaults to array of ones

        Returns
        -------
        pdf/pmf : np.array of length n
        """
        if weights is None:
            weights = np.ones_like(mu)
        # in Poisson regression weights are proportional to the exposure
        # so we want to pump up all our predictions
        # NOTE: we assume the targets are counts, not rate.
        # ie if observations were scaled to account for exposure, they have
        # been rescaled before calling this function.
        # since some samples have higher exposure,
        # they also need to have higher variance,
        # we do this by multiplying mu by the weight=exposure
        mu = mu * weights
        return sp.stats.poisson.logpmf(y, mu=mu)

    @divide_weights
    def V(self, mu):
        """
        Glm Variance function.

        computes the variance of the distribution

        Parameters
        ----------
        mu : array-like of length n
            expected values

        Returns
        -------
        variance : np.array of length n
        """
        return mu

    @multiply_weights
    def deviance(self, y, mu, scaled=True):
        """
        Model deviance.

        for a bernoulli logistic model, this is equal to the twice the
        negative loglikelihod.

        Parameters
        ----------
        y : array-like of length n
            target values
        mu : array-like of length n
            expected values
        scaled : boolean, default: True
            whether to divide the deviance by the distribution scaled

        Returns
        -------
        deviances : np.array of length n
        """
        dev = 2 * (ylogydu(y, mu) - (y - mu))

        if scaled:
            dev /= self.scale
        return dev

    def sample(self, mu):
        """
        Return random samples from this Poisson distribution.

        Parameters
        ----------
        mu : array-like of shape n_samples or shape (n_simulations, n_samples)
            expected values

        Returns
        -------
        random_samples : np.array of same shape as mu
        """
        return np.random.poisson(lam=mu, size=None)


class NegativeBinomialDist(Distribution):
    """
    Negative Binomial Distribution (NB2 parameterization, #110).

    The dispersion parameter ``alpha`` is user-specified and not
    estimated by fitting. Larger ``alpha`` approaches the Poisson
    distribution: the variance is ``mu + mu**2 / alpha``.

    Parameters
    ----------
    alpha : float, optional (default=1.0)
        dispersion parameter; must be > 0
    """

    def __init__(self, alpha=1.0):
        if alpha is None or not alpha > 0:
            raise ValueError(
                f"alpha must be > 0 for the negative binomial distribution; "
                f"found: {alpha}"
            )
        super(NegativeBinomialDist, self).__init__(
            name="negative_binomial", scale=1.0
        )
        self.alpha = alpha
        self._exclude.append("scale")
        self._domain = (0.0, np.inf)
        self._domain_open = (False, True)
        self._domain_str = "[0, inf)"

    def log_pdf(self, y, mu, weights=None):
        """
        Computes the log of the pdf or pmf of the values under the current distribution.

        Parameters
        ----------
        y : array-like of length n
            target values
        mu : array-like of length n
            expected values
        weights : array-like shape (n,) or None, default: None
            containing sample weights.
            in NB regression weights are proportional to the exposure,
            and pump up the predictions like in Poisson regression.

        Returns
        -------
        pdf/pmf : np.array of length n
        """
        if weights is None:
            weights = np.ones_like(mu)
        mu = mu * weights
        # scipy's nbinom(n, p) matches NB2 with n = alpha and
        # p = 1 / (1 + mu / alpha): mean n(1-p)/p = mu, variance
        # n(1-p)/p^2 = mu + mu^2 / alpha
        return sp.stats.nbinom.logpmf(
            y, n=self.alpha, p=1.0 / (1.0 + mu / self.alpha)
        )

    @divide_weights
    def V(self, mu):
        """
        GLM variance function: mu + mu^2 / alpha.

        Parameters
        ----------
        mu : array-like of length n
            expected values

        Returns
        -------
        variance : np.array of length n
        """
        return mu + mu**2 / self.alpha

    @multiply_weights
    def deviance(self, y, mu, scaled=True):
        """
        NB2 model deviance: twice the negative log-likelihood up to
        constants.

        Parameters
        ----------
        y : array-like of length n
            target values
        mu : array-like of length n
            expected values
        scaled : boolean, default: True
            whether to divide the deviance by the distribution scale

        Returns
        -------
        deviances : np.array of length n
        """
        size = self.alpha
        dev = 2 * (
            ylogydu(y, mu)
            - (y + size) * np.log((y + size) / (mu + size))
        )

        if scaled:
            dev /= self.scale
        return dev

    def sample(self, mu):
        """
        Return random samples from this negative binomial distribution.

        Parameters
        ----------
        mu : array-like of shape n_samples or shape (n_simulations, n_samples)
            expected values

        Returns
        -------
        random_samples : np.array of same shape as mu
        """
        return np.random.negative_binomial(
            n=self.alpha, p=1.0 / (1.0 + mu / self.alpha), size=np.shape(mu)
        )


class GammaDist(Distribution):
    """
    Gamma Distribution

    Parameters
    ----------
    scale : float or None, default: None
        scale/standard deviation of the distribution
    """

    def __init__(self, scale=None):
        super(GammaDist, self).__init__(name="gamma", scale=scale)
        self._domain = (0.0, np.inf)
        self._domain_open = (True, True)
        self._domain_str = "(0, inf)"

    def log_pdf(self, y, mu, weights=None):
        """
        Computes the log of the pdf or pmf of the values under the current distribution.

        Parameters
        ----------
        y : array-like of length n
            target values
        mu : array-like of length n
            expected values
        weights : array-like shape (n,) or None, default: None
            containing sample weights
            if None, defaults to array of ones

        Returns
        -------
        pdf/pmf : np.array of length n
        """
        if weights is None:
            weights = np.ones_like(mu)
        nu = weights / self.scale
        return sp.stats.gamma.logpdf(x=y, a=nu, scale=mu / nu)

    @divide_weights
    def V(self, mu):
        """
        Glm Variance function.

        computes the variance of the distribution

        Parameters
        ----------
        mu : array-like of length n
            expected values

        Returns
        -------
        variance : np.array of length n
        """
        return mu**2

    @multiply_weights
    def deviance(self, y, mu, scaled=True):
        """
        Model deviance.

        for a bernoulli logistic model, this is equal to the twice the
        negative loglikelihod.

        Parameters
        ----------
        y : array-like of length n
            target values
        mu : array-like of length n
            expected values
        scaled : boolean, default: True
            whether to divide the deviance by the distribution scaled

        Returns
        -------
        deviances : np.array of length n
        """
        dev = 2 * ((y - mu) / mu - np.log(y / mu))

        if scaled:
            dev /= self.scale
        return dev

    def sample(self, mu):
        """
        Return random samples from this Gamma distribution.

        Parameters
        ----------
        mu : array-like of shape n_samples or shape (n_simulations, n_samples)
            expected values

        Returns
        -------
        random_samples : np.array of same shape as mu
        """
        # in numpy.random.gamma, `shape` is the parameter sometimes denoted by
        # `k` that corresponds to `nu` in S. Wood (2006) Table 2.1
        shape = 1.0 / self.scale
        # in numpy.random.gamma, `scale` is the parameter sometimes denoted by
        # `theta` that corresponds to mu / nu in S. Wood (2006) Table 2.1
        scale = mu / shape
        return np.random.gamma(shape=shape, scale=scale, size=None)


class InvGaussDist(Distribution):
    """
    Inverse Gaussian (Wald) Distribution

    Parameters
    ----------
    scale : float or None, default: None
        scale/standard deviation of the distribution
    """

    def __init__(self, scale=None):
        super(InvGaussDist, self).__init__(name="inv_gauss", scale=scale)
        self._domain = (0.0, np.inf)
        self._domain_open = (True, True)
        self._domain_str = "(0, inf)"

    def log_pdf(self, y, mu, weights=None):
        """
        Computes the log of the pdf or pmf of the values under the current distribution.

        Parameters
        ----------
        y : array-like of length n
            target values
        mu : array-like of length n
            expected values
        weights : array-like shape (n,) or None, default: None
            containing sample weights
            if None, defaults to array of ones

        Returns
        -------
        pdf/pmf : np.array of length n
        """
        if weights is None:
            weights = np.ones_like(mu)
        gamma = weights / self.scale
        # scipy's invgauss(mu_s, scale=s) is a Wald distribution with mean
        # s * mu_s and Wald shape lambda = s; the GLM Wald density with mean
        # mu and dispersion phi / w has lambda = 1 / (phi / w) = gamma, hence
        # scale=gamma and mu_s=mu/gamma
        return sp.stats.invgauss.logpdf(y, mu / gamma, scale=gamma)

    @divide_weights
    def V(self, mu):
        """
        Glm Variance function.

        computes the variance of the distribution

        Parameters
        ----------
        mu : array-like of length n
            expected values

        Returns
        -------
        variance : np.array of length n
        """
        return mu**3

    @multiply_weights
    def deviance(self, y, mu, scaled=True):
        """
        Model deviance.

        for a bernoulli logistic model, this is equal to the twice the
        negative loglikelihod.

        Parameters
        ----------
        y : array-like of length n
            target values
        mu : array-like of length n
            expected values
        scaled : boolean, default: True
            whether to divide the deviance by the distribution scaled

        Returns
        -------
        deviances : np.array of length n
        """
        dev = ((y - mu) ** 2) / (mu**2 * y)

        if scaled:
            dev /= self.scale
        return dev

    def sample(self, mu):
        """
        Return random samples from this Inverse Gaussian (Wald) distribution.

        Parameters
        ----------
        mu : array-like of shape n_samples or shape (n_simulations, n_samples)
            expected values

        Returns
        -------
        random_samples : np.array of same shape as mu
        """
        if self.scale is None:
            raise ValueError(
                "InvGaussDist.scale must be set (e.g. by fitting a model) "
                "before sampling; got None"
            )
        return np.random.wald(mean=mu, scale=self.scale, size=None)


class TDist(Distribution):
    """
    Student-t Distribution (#137): robust regression via heavy tails.

    The location-scale t with user-specified ``df`` (not estimated by
    fitting; for df estimation for non-exponential families see Wood,
    Pya and Safken 2016, JASA). The t is not an exponential family:
    the PIRLS working weights are the residual-dependent robust
    weights of Lange, Little and Taylor (1989),
    ``w_i = (df + 1) / (df + d_i^2)`` with ``d_i = (y_i - mu_i) / sigma``,
    delivered through ``irls_weights``; the scale is re-estimated
    robustly (``phi``) and alternates with the mean fit.

    Parameters
    ----------
    df : float, optional (default=4.0)
        degrees of freedom; must be > 0. Smaller df downweights
        outliers more aggressively; large df approaches the normal
        distribution.
    """

    def __init__(self, df=4.0):
        if df is None or not df > 0:
            raise ValueError(f"df must be > 0 for the t distribution; found: {df}")
        super(TDist, self).__init__(name="t", scale=None)
        self.df = df
        self._domain = (-np.inf, np.inf)
        self._domain_open = (True, True)
        self._domain_str = "(-inf, inf)"

    def log_pdf(self, y, mu, weights=None):
        """
        Computes the log of the pdf of the values under the current
        distribution.

        Parameters
        ----------
        y : array-like of length n
            target values
        mu : array-like of length n
            expected values
        weights : array-like shape (n,) or None, default: None
            sample weights; enter the variance (precision), not the std

        Returns
        -------
        pdf : np.array of length n
        """
        if weights is None:
            weights = np.ones_like(mu)
        scale = (self.scale if self.scale else 1.0) / weights**0.5
        return sp.stats.t.logpdf(y, df=self.df, loc=mu, scale=scale)

    @divide_weights
    def V(self, mu):
        """
        GLM variance function: unity (the scale carries sigma).

        Parameters
        ----------
        mu : array-like of length n
            expected values

        Returns
        -------
        variance : np.array of length n
        """
        return np.ones_like(mu)

    def phi(self, y, mu, edof, weights):
        """
        The robust scale update (Lange, Little and Taylor 1989): the
        EM/MLE estimate ``sigma^2 = sum w_i (y_i - mu_i)^2 / n`` with
        the robust weights at the current scale.

        Parameters
        ----------
        y : array-like of length n
            target values
        mu : array-like of length n
            expected values
        edof : float
            estimated degrees of freedom (unused: the t MLE divides by
            n)
        weights : array-like shape (n,) or None, default: None
            sample weights

        Returns
        -------
        scale : estimated model scale (variance)
        """
        if weights is None:
            weights = np.ones_like(mu)
        sigma = self._sigma_hat(y, mu)
        w = (self.df + 1.0) / (self.df + ((y - mu) / sigma) ** 2)
        # the precision-weighted EM update: the sample weights are
        # precisions, so the weighted mean of the squared residuals
        return float(
            np.sum(weights * w * (y - mu) ** 2) / np.sum(weights)
        )

    def _sigma_hat(self, y, mu):
        """The current sigma estimate: the fitted scale, falling back
        to the unweighted residual RMS before the first estimate
        exists, floored at 1.0 when the residuals are exactly zero
        (constant targets) so the robust weights stay finite."""
        if self.scale:
            return self.scale
        sigma = np.sqrt(np.mean((y - mu) ** 2))
        if not np.isfinite(sigma) or sigma <= 0:
            return 1.0
        return sigma

    def irls_weights(self, y, mu, weights=None):
        """The robust PIRLS weights (Lange, Little and Taylor 1989):
        ``sqrt(w_sample * (df + 1) / (df + d_i^2))`` with
        ``d_i = (y_i - mu_i) / sigma`` - outliers are downweighted. The
        scale is the current estimate (see `_sigma_hat`)."""
        if weights is None:
            weights = np.ones_like(mu)
        sigma = self._sigma_hat(y, mu)
        w = (self.df + 1.0) / (self.df + ((y - mu) / sigma) ** 2)
        return np.sqrt(weights * w)

    def sample(self, mu):
        """
        Return random samples from this t distribution.

        Parameters
        ----------
        mu : array-like of shape n_samples or shape (n_simulations, n_samples)
            expected values

        Returns
        -------
        random_samples : np.array of same shape as mu
        """
        standard_deviation = self.scale if self.scale else 1.0
        return np.random.standard_t(
            df=self.df, size=np.shape(mu)
        ) * standard_deviation + mu

    @multiply_weights
    def deviance(self, y, mu, scaled=True):
        """
        Model deviance: twice the log-likelihood ratio against the
        location-saturated fit (each observation its own mean). The t
        has no GLM closed-form deviance; this is the analogous quantity
        - twice the negative log-likelihood ratio up to constants.

        Parameters
        ----------
        y : array-like of length n
            target values
        mu : array-like of length n
            expected values
        scaled : boolean, default: True
            whether to divide the deviance by the distribution scale

        Returns
        -------
        deviances : np.array of length n
        """
        # the scale may be unestimated mid-PIRLS (the Deviance callback
        # runs inside the loop); the final statistics deviance is
        # computed once the scale exists
        sigma = self.scale if self.scale else 1.0
        sat = sp.stats.t.logpdf(y, df=self.df, loc=y, scale=sigma)
        fit = sp.stats.t.logpdf(y, df=self.df, loc=mu, scale=sigma)
        dev = 2 * (sat - fit)
        if scaled:
            dev /= sigma**2
        return dev


class TweedieDist(Distribution):
    """
    Tweedie Distribution (#314): the compound Poisson-Gamma family.

    The exponential dispersion family with ``var[Y] = phi * mu**power``
    for 1 < power < 2: a Poisson number of gamma jumps, so the response
    is continuous and positive with a point mass at zero (the standard
    model for zero-inflated continuous responses such as insurance
    claims). The density is evaluated by the series of Dunn and Smyth
    (2005, Statistics and Computing 15:267-280): with
    ``lambda = mu**(2-power) / (phi * (2-power))`` and gamma jumps of
    shape ``alpha = (2-power) / (power-1)`` and scale
    ``tau = phi * (power-1) * mu**(power-1)``,

        f(y) = sum_{N >= 1} Pois(N; lambda) * Gamma(y; N*alpha, scale=tau)

    for y > 0, and ``f(0) = exp(-lambda)`` (the point mass). The terms
    are all positive for 1 < power < 2 and are summed in log space over
    a doubling window, dropping terms more than 39 nats below the
    window maximum (log-concavity makes this the same term span the
    paper's "from the middle" summation covers); a hard cap of 8192
    terms warns if significant terms remain there (reachable for large
    mu when power is near 1).

    Parameters
    ----------
    power : float, optional (default=1.5)
        variance power p; must satisfy 1 < p < 2. p = 1 is
        Poisson-like and p = 2 is gamma: use `PoissonDist` /
        `GammaDist` there.
    """

    def __init__(self, power=1.5):
        if power is None or not 1 < power < 2:
            raise ValueError(
                f"power must be in (1, 2) for the Tweedie distribution; "
                f"found: {power}"
            )
        super(TweedieDist, self).__init__(name="tweedie", scale=None)
        self.power = power
        self._domain = (0.0, np.inf)
        self._domain_open = (False, True)
        self._domain_str = "[0, inf)"

    def log_pdf(self, y, mu, weights=None):
        """
        Computes the log of the pdf of the values under the current
        distribution, via the compound-Poisson series of Dunn and Smyth
        (2005).

        Parameters
        ----------
        y : array-like of length n
            target values
        mu : array-like of length n
            expected values
        weights : array-like shape (n,) or None, default: None
            sample weights; as in Poisson regression, weights are
            proportional to the exposure and scale the Poisson jump
            count (lambda -> lambda * weights), so the weighted
            density's mean is w * mu

        Returns
        -------
        pdf : np.array of length n
        """
        y = np.atleast_1d(np.asarray(y, dtype=float))
        mu = np.atleast_1d(np.asarray(mu, dtype=float))
        if weights is None:
            weights = np.ones_like(y)
        p = self.power
        # the fit machinery stores the standard-deviation-style scale:
        # scale**2 is the dispersion phi (the house convention)
        phi = (self.scale if self.scale else 1.0) ** 2
        lam = weights * mu ** (2.0 - p) / (phi * (2.0 - p))
        alpha = (2.0 - p) / (p - 1.0)
        tau = phi * (p - 1.0) * mu ** (p - 1.0)

        out = np.full(y.shape, -np.inf)
        at_zero = y == 0.0
        out[at_zero] = -lam[at_zero]
        pos = y > 0
        if np.any(pos):
            if np.any(~(mu[pos] > 0)):
                # also rejects NaN (NaN > 0 is False)
                raise ValueError("mu must be > 0 for the Tweedie distribution")
            yy = y[pos]
            log_lam = np.log(lam[pos])
            log_tau = np.log(tau[pos])
            log_y = np.log(yy)
            n_terms = 64
            while True:
                N = np.arange(1, n_terms + 1, dtype=float)
                # the N-th compound term in log space:
                # log Pois(N; lam) + log Gamma(y; N*alpha, scale=tau)
                log_t = (
                    -lam[pos][:, None]
                    + N[None, :] * log_lam[:, None]
                    - gammaln(N + 1.0)[None, :]
                    + (alpha * N[None, :] - 1.0) * log_y[:, None]
                    - yy[:, None] / tau[pos][:, None]
                    - gammaln(alpha * N)[None, :]
                    - alpha * N[None, :] * log_tau[:, None]
                )
                row_max = log_t.max(axis=1)
                # the terms are log-concave in N: once the last terms
                # of the window are negligible, the sum is complete
                if np.all(log_t[:, -1] <= row_max - 39.0) or n_terms >= 8192:
                    break
                n_terms *= 2
            if n_terms >= 8192 and np.any(log_t[:, -1] > row_max - 39.0):
                warnings.warn(
                    "Tweedie series truncated at 8192 terms; the density "
                    "may be inaccurate for these parameter values",
                    RuntimeWarning,
                )
            log_t = np.where(log_t >= row_max[:, None] - 39.0, log_t, -np.inf)
            out[pos] = logsumexp(log_t, axis=1)
        return out

    @divide_weights
    def V(self, mu):
        """
        GLM variance function: mu ** power.

        Parameters
        ----------
        mu : array-like of length n
            expected values

        Returns
        -------
        variance : np.array of length n
        """
        return mu ** self.power

    @multiply_weights
    def deviance(self, y, mu, scaled=True):
        """
        Model deviance: the closed-form Tweedie unit deviance::

            2 * [ y**(2-p) / ((1-p)(2-p))
                  - y * mu**(1-p) / (1-p)
                  + mu**(2-p) / (2-p) ]

        (the y = 0 limit keeps the mu term: a zero observation is a
        genuine deviation from mu > 0).

        Parameters
        ----------
        y : array-like of length n
            target values
        mu : array-like of length n
            expected values
        scaled : boolean, default: True
            whether to divide the deviance by the dispersion (the
            scale squared, the house convention)

        Returns
        -------
        deviances : np.array of length n
        """
        p = self.power
        mu = np.asarray(mu, dtype=float)
        dev = 2.0 * (
            y ** (2.0 - p) / ((1.0 - p) * (2.0 - p))
            - y * mu ** (1.0 - p) / (1.0 - p)
            + mu ** (2.0 - p) / (2.0 - p)
        )
        if scaled:
            dev /= (self.scale if self.scale else 1.0) ** 2
        return dev

    def sample(self, mu):
        """
        Return random samples from this Tweedie distribution: a
        Poisson(lam) number of gamma jumps (exact: the sum of N iid
        Gamma(alpha, scale=tau) variables is Gamma(N*alpha, scale=tau)).

        Parameters
        ----------
        mu : array-like of shape n_samples or shape (n_simulations, n_samples)
            expected values

        Returns
        -------
        random_samples : np.array of same shape as mu
        """
        mu = np.atleast_1d(np.asarray(mu, dtype=float))
        # the fit machinery stores the standard-deviation-style scale:
        # scale**2 is the dispersion phi (the house convention)
        phi = (self.scale if self.scale else 1.0) ** 2
        p = self.power
        lam = mu ** (2.0 - p) / (phi * (2.0 - p))
        alpha = (2.0 - p) / (p - 1.0)
        tau = phi * (p - 1.0) * mu ** (p - 1.0)
        n = np.random.poisson(lam)
        draws = np.zeros_like(mu)
        active = n > 0
        if np.any(active):
            draws[active] = np.random.gamma(
                shape=n[active] * alpha, scale=tau[active]
            )
        return draws


class AsymmetricLaplaceDist(Distribution):
    """
    Asymmetric Laplace Distribution (#154): quantile regression.

    The asymmetric Laplace distribution ALD(tau) with unit scale. Its
    likelihood maximization in mu is exactly the tau-th quantile
    regression estimator (Yu & Moyeed 2001; Koenker & Machado 1999):
    the negative log-likelihood is the check loss
    ``rho_tau(u) = u * (tau - 1{u < 0})`` up to constants. The fit is
    IRLS on the check loss via the residual-dependent working weights
    ``w_i = tau / |r_i|`` for positive residuals and
    ``(1 - tau) / |r_i|`` for negative ones (with a small floor on
    |r| keeping the weights finite at near-zero residuals), delivered
    through the `irls_weights` hook; the converged curve estimates
    the tau-th conditional quantile.

    Parameters
    ----------
    quantile : float, optional (default=0.9)
        the quantile tau to regress; must be in (0, 1).
    """

    def __init__(self, quantile=0.9):
        if quantile is None or not 0 < quantile < 1:
            raise ValueError(
                f"quantile must be in (0, 1) for the asymmetric laplace "
                f"distribution; found: {quantile}"
            )
        super(AsymmetricLaplaceDist, self).__init__(
            name="asymmetric_laplace", scale=1.0
        )
        self._exclude.append("scale")
        self.quantile = quantile
        self._domain = (-np.inf, np.inf)
        self._domain_open = (True, True)
        self._domain_str = "(-inf, inf)"

    def log_pdf(self, y, mu, weights=None):
        """
        Computes the log of the pdf of the values under the current
        distribution: ``log(tau (1 - tau)) - rho_tau(y - mu)`` with
        the check loss.

        Parameters
        ----------
        y : array-like of length n
            target values
        mu : array-like of length n
            expected values
        weights : array-like shape (n,) or None, default: None
            sample weights; multiply the log-density (the weighted
            check-loss likelihood)

        Returns
        -------
        pdf : np.array of length n
        """
        if weights is None:
            weights = np.ones_like(np.asarray(mu, dtype=float))
        tau = self.quantile
        r = np.asarray(y, dtype=float) - mu
        rho = np.where(r > 0, r * tau, r * (tau - 1.0))
        return weights * (np.log(tau * (1.0 - tau)) - rho)

    @divide_weights
    def V(self, mu):
        """
        GLM variance function: unity (the check loss carries the
        shape).

        Parameters
        ----------
        mu : array-like of length n
            expected values

        Returns
        -------
        variance : np.array of length n
        """
        return np.ones_like(mu)

    @multiply_weights
    def deviance(self, y, mu, scaled=True):
        """
        Model deviance: twice the check loss - the ALD likelihood
        ratio against the location-saturated fit is exactly
        ``2 rho_tau(y - mu)``.

        Parameters
        ----------
        y : array-like of length n
            target values
        mu : array-like of length n
            expected values
        scaled : boolean, default: True
            whether to divide the deviance by the distribution scale

        Returns
        -------
        deviances : np.array of length n
        """
        tau = self.quantile
        r = np.asarray(y, dtype=float) - mu
        dev = 2.0 * np.where(r > 0, r * tau, r * (tau - 1.0))
        if scaled:
            dev /= self.scale if self.scale else 1.0
        return dev

    def irls_weights(self, y, mu, weights=None):
        """The check-loss IRLS working weights (the sqrt-weight hook
        contract): ``sqrt(w_sample * tau / |r_i|)`` for positive
        residuals and ``sqrt(w_sample * (1 - tau) / |r_i|)`` for
        negative ones, with |r| floored at 1e-3 so the weights stay
        finite at near-zero residuals."""
        if weights is None:
            weights = np.ones_like(np.asarray(mu, dtype=float))
        tau = self.quantile
        r = np.asarray(y, dtype=float) - mu
        r_safe = np.maximum(np.abs(r), 1e-3)
        w = np.where(r > 0, tau / r_safe, (1.0 - tau) / r_safe)
        return np.sqrt(weights * w)

    def sample(self, mu):
        """
        Return random samples from this asymmetric Laplace
        distribution (the inverse CDF; the tau-quantile of the draws
        is mu).

        Parameters
        ----------
        mu : array-like of shape n_samples or shape (n_simulations, n_samples)
            expected values

        Returns
        -------
        random_samples : np.array of same shape as mu
        """
        mu = np.atleast_1d(np.asarray(mu, dtype=float))
        u = np.random.random(np.shape(mu))
        # np.random.random can return exactly 0.0; the inverse CDF's
        # lower branch would log it to -inf
        u = np.maximum(u, np.finfo(float).tiny)
        tau = self.quantile
        return np.where(
            u < tau,
            mu + np.log(u / tau) / (1.0 - tau),
            mu - np.log((1.0 - u) / (1.0 - tau)) / tau,
        )


DISTRIBUTIONS = {
    "normal": NormalDist,
    "t": TDist,
    "tweedie": TweedieDist,
    "asymmetric_laplace": AsymmetricLaplaceDist,
    "poisson": PoissonDist,
    "negative_binomial": NegativeBinomialDist,
    "binomial": BinomialDist,
    "gamma": GammaDist,
    "inv_gauss": InvGaussDist,
}
