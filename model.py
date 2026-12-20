"""
Equations of the Grenadier and Weiss (1997) model, in the normalised variable lambda = X / X_h
(Moreira, 2023). The new technology arrives when lambda first reaches 1.

Every function takes a Params object. The normal distribution of eps enters ONLY in the three
functions of the section "Distribution of eps" below: B1, B0 and the exceedance probabilities.
"""
from dataclasses import dataclass
import math

from scipy.optimize import brentq
from scipy.stats import norm

from params import Params


# ============================================================ timing (GBM)
def roots(p: Params) -> tuple[float, float]:
    """Roots of 0.5 sigma^2 b^2 + (alpha - 0.5 sigma^2) b - r = 0:beta_plus > 1 > 0 > beta_minus."""
    disc = math.sqrt(p.nu**2 + 2 * p.r * p.sigma**2)
    return ((-p.nu + disc) / p.sigma**2,(-p.nu - disc) / p.sigma**2)


def gamma(p: Params) -> float:
    """Exponent of the hitting probability H (correct sign; the paper prints the opposite)."""
    return 2 * p.nu / p.sigma**2


def expected_arrival(lam: float, p: Params) -> float:
    """E[T] = ln(1/lambda) / nu, the expected arrival time from state lambda."""
    return math.log(1 / lam) / p.nu


def lambda_from_expected_arrival(ET: float, p: Params) -> float:
    """Inverse of expected_arrival: the state at which the new technology is expected in ET years."""
    return math.exp(-p.nu * ET)


# ============================================================ distribution of eps
def _normal_call(k: float, p: Params) -> float:
    """E[max(eps - k, 0)] for eps ~ N(mu, v^2) (Bachelier formula)."""
    d = (p.mu - k) / p.v
    return (p.mu - k) * norm.cdf(d) + p.v * norm.pdf(d)


def B1(p: Params) -> float:
    """Expected value at T of the upgrade option of an early adopter: E[max(eps - Cu, 0)]."""
    return _normal_call(p.Cu, p)


def B0(p: Params) -> float:
    """Expected value at T for a firm that waited: P0 - Cd + E[max(eps - kL, 0)]."""
    return p.P0 - p.Cd + _normal_call(p.kL, p)


def prob_upgrade(p: Params) -> float:
    """P(eps > Cu): an early adopter upgrades."""
    return float(norm.sf((p.Cu - p.mu) / p.v))


def prob_leapfrog(p: Params) -> float:
    """P(eps > kL): a firm that waited leapfrogs."""
    return float(norm.sf((p.kL - p.mu) / p.v))


# ============================================================ adoption decision
def upgrade_option(lam: float, p: Params) -> float:
    """F(lambda) = B1 * lambda^beta_plus, value of the upgrade option before the arrival."""
    return B1(p) * lam ** roots(p)[0]


def trigger(p: Params) -> float:
    """Adoption threshold lambda*: solves Psi(y) = (beta+ - beta-)(B0 - B1)/(P0 - Ce),
    with Psi(y) = beta+ y^(-beta-) - beta- y^(-beta+)."""
    bp, bm = roots(p)
    b1, b0 = B1(p), B0(p)
    if not p.D + b1 < b0:
        raise ValueError("No adoption threshold in (0,1): requires P0 - Ce + B1 < B0.")
    rhs = (bp - bm) * (b0 - b1) / p.D

    def f(y):
        return bp * y ** (-bm) - bm * y ** (-bp) - rhs

    lo = 0.5
    while f(lo) < 0: # Psi decreases from +inf (y -> 0) to beta+ - beta- (y = 1)
        lo /= 2
    return brentq(f, lo, 1.0, xtol=1e-14)


def coefficients(p: Params) -> tuple[float, float]:
    """A_minus and A_plus of V(lambda) = A_minus lambda^beta_minus + A_plus lambda^beta_plus on the 
    waiting region, from value matching and smooth pasting at lambda*."""
    bp, bm = roots(p)
    y = trigger(p)
    A_minus = bp / (bp - bm) * p.D * y ** (-bm)
    A_plus = B1(p) - bm / (bp - bm) * p.D * y ** (-bp)
    return A_minus, A_plus


def value(lam: float, p: Params) -> float:
    """Firm value V(lambda) of a firm that has not yet adopted, acting optimally."""
    if lam >= 1:
        return B0(p)
    y = trigger(p)
    if lam <= y: # adopt now
        return p.D + upgrade_option(lam, p)
    bp, bm = roots(p)
    A_minus, A_plus = coefficients(p) # wait
    return A_minus * lam**bm + A_plus * lam**bp


def critical_horizon(p: Params) -> float:
    """E[T*] = ln(1/lambda*) / nu: adopt now iff the new technology is expected later than this."""
    return expected_arrival(trigger(p), p)


# ============================================================ strategy probabilities
def H(lam: float, p: Params) -> float:
    """Probability of adopting the current technology before the arrival, starting from lambda."""
    y = trigger(p)
    if lam <= y:
        return 1.0
    g = gamma(p)
    return (lam ** (-g) - 1) / (y ** (-g) - 1)


def strategy_probabilities(lam: float, p: Params) -> dict[str, float]:
    """Probabilities of the four strategies (paper, eq. A.6): timing factor x factor in eps."""
    h, su, sl = H(lam, p), prob_upgrade(p), prob_leapfrog(p)
    return {
        "compulsive": h * su,
        "buy_and_hold": h * (1 - su),
        "leapfrog": (1 - h) * sl,
        "laggard": (1 - h) * (1 - sl),
    }


# ============================================================ summary
@dataclass(frozen=True)
class Results:
    beta_plus: float
    beta_minus: float
    gamma: float
    B1: float
    B0: float
    trigger: float
    critical_horizon: float
    A_minus: float
    A_plus: float


def solve(p: Params) -> Results:
    """All the main quantities of the model for the parameters p."""
    p.validate()
    bp, bm = roots(p)
    A_minus, A_plus = coefficients(p)
    return Results(bp, bm, gamma(p), B1(p), B0(p), trigger(p), critical_horizon(p), A_minus, A_plus)    