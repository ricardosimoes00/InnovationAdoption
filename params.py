"""
Parameters of the Grenadier and Weiss (1997) model.

The defaults are the base parameters of the paper (caption of their Figure 1),
so that running the code with no changes reproduces the paper's example. Any parameter can be changed, e.g.

    from params import Params
    p = Params(Cu=0.95, mu=0.5) # every other parameter keeps the paper's value
"""
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Params:
    # Technological progress: X follows a geometric Brownian motion
    alpha: float = 0.05      # drift
    sigma: float = 0.05      # volatility
    # Valuation
    r: float = 0.07          # risk-free rate
    # Values of the technologies: P_T = P0 + eps, eps ~ N(mu, v^2)
    P0: float = 1.0          # value of the current technology
    mu: float = 1.0          # mean of the improvement eps
    v: float = 1.0           # standard deviation of the improvement eps
    # Adoption costs
    Ce: float = 0.825        # early adoption of the current technology (before T)
    Cd: float = 0.80         # adoption of the current technology at T (laggard)
    CL: float = 1.65         # adoption of the new technology at T without earlier adoption (leapfrog)
    Cu: float = 0.85         # upgrade at T after earlier adoption (compulsive)

    # ===== derived quantities =====
    @property
    def nu(self) -> float:
        """ Drift of ln(lambda_t): nu = alpha - sigma^2/2. """
        return self.alpha - 0.5 * self.sigma**2

    @property
    def kL(self) -> float:
        """Leapfrog threshold: a firm that waited leapfrogs iff eps > kL = CL - Cd."""
        return self.CL - self.Cd

    @property
    def D(self) -> float:
        """Net value of adopting the current technology, D = P0 - Ce."""
        return self.P0 - self.Ce

    def with_(self, **changes) -> "Params":
        """Copy with some parameters changed, e.g. p.with_(mu=0.5)."""
        return replace(self, **changes)

    # ===== checks =====
    def validate(self) -> "Params":
        """Raise ValueError if the parameters violate the model's assumptions."""
        problems = []
        if self.sigma <= 0:
            problems.append("sigma > 0")
        if self.v <= 0:
            problems.append("v > 0")
        if self.nu <= 0:
            problems.append("nu = alpha - sigma^2/2 > 0 (otherwise the new technology may never arrive)")
        if self.r <= self.alpha:
            problems.append("r > alpha (otherwise values are infinite)")
        # Restrictions (R1)-(R4) of the paper. R1 is required strictly: with P0 = Ce the trigger
        # equation divides by zero and the firm never adopts early.
        if not self.P0 > self.Ce:
            problems.append("R1: P0 > Ce")
        if not self.Cd <= self.Ce:
            problems.append("R2: Cd <= Ce")
        if not self.Cu < self.CL:
            problems.append("R3: Cu < CL")
        if not self.CL < self.Ce + self.Cu:
            problems.append("R4: CL < Ce + Cu")
        if problems:
            raise ValueError("Invalid parameters; required: " + "; ".join(problems))
        return self


# The base case of the paper
PAPER = Params()