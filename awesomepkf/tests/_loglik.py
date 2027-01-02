"""Log-likelihood of a filter history: reference for the fast one of the learning module."""

from scipy.stats import multivariate_normal as mvn


def gaussian_loglik(history) -> float:
    """``Σ_n log N(i_n; 0, S_n)`` for ``n = 1..N``: step 0 holds the prior, not a prediction."""
    return sum(mvn.logpdf(rec["ikp1"].ravel(), cov=rec["Skp1"]) for rec in list(history)[1:])
