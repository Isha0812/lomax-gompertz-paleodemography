"""
Lomax-Gompertz Compound Distribution
=====================================

Implements the survival, hazard, PDF, and CDF functions for:
  - Lomax distribution (monotone DEcreasing hazard; heavy-tailed)
  - Gompertz distribution (monotone INcreasing hazard; classic aging/senescence model)
  - Lomax-Gompertz compound (can produce a non-monotone, bathtub-shaped hazard
    by combining early-life Lomax-type decreasing risk with late-life Gompertz-type
    increasing risk)

Parameterisation
-----------------
Lomax(x; a, b):     survival  S_L(x) = (1 + x/b)^(-a)
                     a > 0 shape, b > 0 scale

Gompertz(x; c, d):  survival  S_G(x) = exp( -(d/c) * (exp(c*x) - 1) )
                     c > 0 shape (rate of increase), d > 0 scale

Compound construction (proportional-hazards-style mixture used in the
KSA 2024 paper "Lomax-Gompertz Distribution: A Compound Survival Model"):

    S(x) = S_L(x) * S_G(x)
    h(x) = h_L(x) + h_G(x)

This is the standard way to combine two hazard mechanisms that act on
the same individual independently (competing-risks-style additive hazards):
total instantaneous risk = risk from mechanism 1 + risk from mechanism 2.
Early in life the Lomax term dominates (high, fast-decaying hazard from
frailty/infection-type risk); late in life the Gompertz term dominates
(exponentially rising senescence-type risk) -- together producing the
bathtub shape seen in pre-industrial and archaeological mortality data.
"""

import numpy as np
from scipy.special import gamma
from scipy.optimize import minimize


# ---------------------------------------------------------------------------
# Lomax
# ---------------------------------------------------------------------------

def lomax_survival(x, a, b):
    x = np.asarray(x, dtype=float)
    return (1.0 + x / b) ** (-a)


def lomax_hazard(x, a, b):
    x = np.asarray(x, dtype=float)
    return a / (b * (1.0 + x / b))


def lomax_pdf(x, a, b):
    return lomax_hazard(x, a, b) * lomax_survival(x, a, b)


# ---------------------------------------------------------------------------
# Gompertz
# ---------------------------------------------------------------------------

def gompertz_survival(x, c, d):
    x = np.asarray(x, dtype=float)
    return np.exp(-(d / c) * (np.expm1(c * x)))


def gompertz_hazard(x, c, d):
    x = np.asarray(x, dtype=float)
    return d * np.exp(c * x)


def gompertz_pdf(x, c, d):
    return gompertz_hazard(x, c, d) * gompertz_survival(x, c, d)


# ---------------------------------------------------------------------------
# Compound Lomax-Gompertz
# ---------------------------------------------------------------------------

def lg_survival(x, a, b, c, d):
    return lomax_survival(x, a, b) * gompertz_survival(x, c, d)


def lg_hazard(x, a, b, c, d):
    return lomax_hazard(x, a, b) + gompertz_hazard(x, c, d)


def lg_pdf(x, a, b, c, d):
    return lg_hazard(x, a, b, c, d) * lg_survival(x, a, b, c, d)


def lg_cdf(x, a, b, c, d):
    return 1.0 - lg_survival(x, a, b, c, d)


# ---------------------------------------------------------------------------
# Negative log-likelihood functions for MLE with right-censoring
# ---------------------------------------------------------------------------
# data convention: arrays `t` (time/age) and `event` (1 = death observed,
# 0 = right-censored, i.e. still alive / left the risk set at age t)

def _safe_log(x, eps=1e-300):
    return np.log(np.clip(x, eps, None))


def nll_lomax(params, t, event):
    a, b = params
    if a <= 0 or b <= 0:
        return np.inf
    h = lomax_hazard(t, a, b)
    S = lomax_survival(t, a, b)
    ll = event * _safe_log(h) + _safe_log(S)
    return -np.sum(ll)


def nll_gompertz(params, t, event):
    c, d = params
    if c <= 0 or d <= 0:
        return np.inf
    h = gompertz_hazard(t, c, d)
    S = gompertz_survival(t, c, d)
    ll = event * _safe_log(h) + _safe_log(S)
    return -np.sum(ll)


def nll_lomax_gompertz(params, t, event):
    a, b, c, d = params
    if a <= 0 or b <= 0 or c <= 0 or d <= 0:
        return np.inf
    h = lg_hazard(t, a, b, c, d)
    S = lg_survival(t, a, b, c, d)
    ll = event * _safe_log(h) + _safe_log(S)
    return -np.sum(ll)


# ---------------------------------------------------------------------------
# Fitting helpers
# ---------------------------------------------------------------------------

def fit_lomax(t, event, x0=(1.0, 10.0)):
    # Lomax has a known flat-ridge problem (a,b -> infinity together while
    # a/b stays roughly constant) when the data has a rising late-life hazard
    # that a monotone-decreasing-hazard distribution cannot represent.
    # Bounded L-BFGS-B keeps the optimizer from running off to infinity and
    # gives an honest (if poor) best-effort fit -- which is itself the point:
    # Lomax alone cannot capture bathtub-shaped mortality.
    res = minimize(nll_lomax, x0=x0, args=(t, event), method="L-BFGS-B",
                    bounds=[(1e-4, 1e4), (1e-4, 1e4)],
                    options={"maxiter": 5000, "ftol": 1e-12})
    return res


def fit_gompertz(t, event, x0=(0.05, 0.001)):
    res = minimize(nll_gompertz, x0=x0, args=(t, event), method="L-BFGS-B",
                    bounds=[(1e-6, 5.0), (1e-8, 5.0)],
                    options={"maxiter": 5000, "ftol": 1e-12})
    return res


def fit_lomax_gompertz(t, event, x0=(1.0, 10.0, 0.05, 0.001)):
    res = minimize(nll_lomax_gompertz, x0=x0, args=(t, event), method="L-BFGS-B",
                    bounds=[(1e-4, 1e4), (1e-4, 1e4), (1e-6, 5.0), (1e-8, 5.0)],
                    options={"maxiter": 10000, "ftol": 1e-12})
    return res


def aic(nll, k):
    return 2 * k + 2 * nll


def bic(nll, k, n):
    return k * np.log(n) + 2 * nll
