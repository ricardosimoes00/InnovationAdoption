# Grenadier & Weiss (1997): replication package

A small Python implementation of the technology-adoption model of

> Grenadier, S. R. and Weiss, A. M. (1997). Investment in technological innovations: An option
> pricing approach. *Journal of Financial Economics*, 44(3), 397–416.

written in the normalised notation of Moreira (2023), λ = X / X_h. With no changes it reproduces the
paper's example (base parameters, Figures 1 and 2); any parameter can be changed.

Code developed with AI assistance. Reviewed, tested and verified by the author.

## Install

```bash
pip install -r requirements.txt
```

## Run

```bash
python main.py                         # the paper's parameters
python main.py --Cu 0.95 --mu 0.5      # change any parameter; the others keep the paper's values
python main.py --ET 3 --outdir run2    # probabilities for E[T] = 3 years, outputs in run2/
python main.py --help                  # all options
```

Outputs, in `results/` by default:

| File | Content |
|---|---|
| `results.txt` | β±, γ, B₁, B₀, the trigger λ*, the critical horizon, A±, and the decision, firm value and strategy probabilities at the chosen E[T] |
| `figure1_strategies_vs_ET.pdf` | probabilities of the four strategies against the expected arrival time (paper, Fig. 1) |
| `figure2_strategies_vs_mu.pdf` | probabilities against the mean improvement μ, at the chosen E[T] (paper, Fig. 2) |

In Python:

```python
from params import Params
import model, figures

p = Params(Cu=0.95)                    # paper's parameters except Cu
print(model.solve(p))                  # beta±, gamma, B1, B0, trigger, critical horizon, A±
print(model.strategy_probabilities(model.lambda_from_expected_arrival(2.0, p), p))
figures.figure1(p, path="fig1.pdf")
```

## Files

| File | Role |
|---|---|
| `params.py` | the parameters (defaults = the paper's) and the checks of the restrictions R1–R4 |
| `model.py` | the paper's equations, one function per equation |
| `figures.py` | Figures 1 and 2 of the paper, for any parameters |
| `main.py` | command-line entry point: results and figures |
| `test_model.py` | tests (`python -m pytest`): the paper's numbers and the solution's own conditions |

## Parameters (defaults: the paper's base case)

| Parameter | Meaning | Default |
|---|---|---|
| `alpha`, `sigma` | drift and volatility of technological progress (GBM) | 0.05, 0.05 |
| `r` | risk-free rate | 0.07 |
| `P0` | value of the current technology | 1 |
| `mu`, `v` | mean and standard deviation of the improvement ε ~ N(μ, v²) | 1, 1 |
| `Ce` | early adoption of the current technology | 0.825 |
| `Cd` | adoption of the current technology after the arrival (laggard) | 0.80 |
| `CL` | adoption of the new technology without earlier adoption (leapfrog) | 1.65 |
| `Cu` | upgrade after earlier adoption (compulsive) | 0.85 |

Required: σ > 0, v > 0, α − σ²/2 > 0, r > α, and the restrictions R1 P₀ > C_e, R2 C_d ≤ C_e,
R3 C_u < C_L, R4 C_L < C_e + C_u. R1 is imposed strictly: with P₀ = C_e the firm never adopts early.

## Notes

- The normal distribution of ε enters only in `B1`, `B0`, `prob_upgrade` and `prob_leapfrog`
  (section "Distribution of eps" in `model.py`).
- γ is computed with the correct sign; the paper (p. 415) prints the opposite sign.

## License

To be decided.
