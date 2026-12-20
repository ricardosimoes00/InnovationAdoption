"""
Figures 1 and 2 of Grenadier and Weiss (1997), for any parameters.
figure1: probabilities of the four strategies against the expected arrival time E[T]
figure2: probabilities of the four strategies against the mean improvement mu, for a given E[T]
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")  # write files without needing a display
import matplotlib.pyplot as plt

from params import Params
import model

STRATEGIES = [
    ("compulsive", "Compulsive", "--"), ("buy_and_hold", "Buy-and-hold", "--"),
    ("leapfrog", "Leapfrog", "--"), ("laggard", "Laggard", "--")]

def _style(ax, xlabel):
    ax.set_xlabel(xlabel)
    ax.set_ylabel("probability")
    ax.set_ylim(0, 1)
    ax.spines["top","right"].set_visible(False)
    ax.legend(frameon=False, fontsize=8, ncol=2)


def figure1(p: Params, ET_max: float = 5.0, n: int = 400, path: str | None = None):
    """Probabilities of the strategies as functions of the expected arrival time E[T]."""
    ETs = np.linspace(1e-3, ET_max, n)
    probs = [model.strategy_probabilities(model.lambda_from_expected_arrival(t, p), p) for t in ETs]
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    for key, label, ls in STRATEGIES:
        ax.plot(ETs, [q[key] for q in probs], color="k", ls=ls, lw=1.5, label=label)
    horizon = model.critical_horizon(p)
    if horizon <= ET_max:
        ax.axvline(horizon, color="0.6", lw=0.8, ls=":")
        ax.annotate(f"E[T*] = {horizon:.2f}", xy=(horizon, 0.02), xytext=(horizon + 0.15, 0.9), fontsize=8)
    _style(ax, "expected arrival time E[T] (years)")
    if path:
        fig.savefig(path, bbox_inches="tight")
    return fig


def figure2(p: Params, ET: float = 2.0, mu_min: float = 0.0, mu_max: float = 2.0, n: int = 200, 
            path: str | None = None):
    """Probabilities of the strategies as functions of the mean improvement mu, with E[T] fixed."""
    mus = np.linspace(mu_min, mu_max, n)
    lamb = model.lambda_from_expected_arrival(ET, p)
    probs = [model.strategy_probabilities(lamb, p.with_(mu=mu)) for mu in mus]  # trigger recomputed for each mu
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    for key, label, ls in STRATEGIES:
        ax.plot(mus, [q[key] for q in probs], color="k",ls=ls, lw=1.5, label=label)
    _style(ax, "expected improvement $\\mu$")
    if path:
        fig.savefig(path, bbox_inches="tight")
    return fig