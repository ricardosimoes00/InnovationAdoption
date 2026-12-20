"""
Tests: run with `python -m pytest`.

1. With the default (paper) parameters, the code reproduces the numbers of the base case.
2. The solution satisfies its own conditions (value matching, smooth pasting, terminal condition).
3. Invalid parameters are rejected.
"""
import math
import pytest
from params import Params, PAPER
import model

P = PAPER
LAM0 = model.lambda_from_expected_arrival(2.0, P)      # new technology expected in 2 years


# ----------------------------------------------------------------- 1. numbers of the paper's example
def test_roots_and_gamma():
    bp, bm = model.roots(P)
    assert bp == pytest.approx(1.3866, abs=1e-4)
    assert bm == pytest.approx(-40.3866, abs=1e-4)
    assert model.gamma(P) == pytest.approx(39.0, abs=1e-10)


def test_values_at_arrival():
    assert model.B1(P) == pytest.approx(0.4784, abs=1e-4)
    assert model.B0(P) == pytest.approx(0.6784, abs=1e-4)


def test_trigger_and_horizon():
    assert model.trigger(P) == pytest.approx(0.8865, abs=1e-4)
    assert model.critical_horizon(P) == pytest.approx(2.47, abs=5e-3)


def test_strategy_probabilities_two_years_ahead():
    assert LAM0 == pytest.approx(0.9071, abs=1e-4)
    assert model.H(LAM0, P) == pytest.approx(0.4026, abs=1e-4)
    probs = model.strategy_probabilities(LAM0, P)
    expected = {"compulsive": 0.2253, "buy_and_hold": 0.1773, "leapfrog": 0.3343, "laggard": 0.2631}
    for k, val in expected.items():
        assert probs[k] == pytest.approx(val, abs=1e-4)
    assert sum(probs.values()) == pytest.approx(1.0, abs=1e-12)


def test_firm_value_two_years_ahead():
    assert model.value(LAM0, P) == pytest.approx(0.5949, abs=1e-4)          # waits ...
    assert model.value(LAM0, P) > P.D + model.upgrade_option(LAM0, P)      # ... because waiting is worth more


def test_trigger_does_not_depend_on_mu_in_the_base_case():
    # In the paper's base case Cu = CL - Cd, so the trigger is the same for every mu (and v)
    t0 = model.trigger(P)
    for mu in (0.0, 0.5, 2.0):
        assert model.trigger(P.with_(mu=mu)) == pytest.approx(t0, abs=1e-12)


# ----------------------------------------------------------------- 2. the solution satisfies its conditions
@pytest.mark.parametrize("p", [P, P.with_(Cd=0.70), P.with_(Cu=0.95), P.with_(mu=0.5, v=0.7)])
def test_boundary_conditions(p):
    bp, bm = model.roots(p)
    y = model.trigger(p)
    A_minus, A_plus = model.coefficients(p)
    V = lambda lam: A_minus * lam**bm + A_plus * lam**bp
    payoff = lambda lam: p.D + model.B1(p) * lam**bp
    h = 1e-7
    assert V(y) == pytest.approx(payoff(y), abs=1e-10)                                   # value matching
    assert (V(y + h) - V(y - h)) / (2 * h) == pytest.approx(
        (payoff(y + h) - payoff(y - h)) / (2 * h), rel=1e-5)                              # smooth pasting
    assert A_minus + A_plus == pytest.approx(model.B0(p), abs=1e-10)                     # V(1) = B0


def test_expected_arrival_roundtrip():
    for ET in (0.5, 2.0, 10.0):
        assert model.expected_arrival(model.lambda_from_expected_arrival(ET, P), P) == pytest.approx(ET)


# ----------------------------------------------------------------- 3. invalid parameters
@pytest.mark.parametrize("change", [dict(Ce=1.0), dict(Cd=0.9), dict(Cu=1.7), dict(CL=2.0), dict(r=0.04)])
def test_invalid_parameters_are_rejected(change):
    with pytest.raises(ValueError):
        PAPER.with_(**change).validate()
