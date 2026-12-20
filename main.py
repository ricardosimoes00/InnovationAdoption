
"""
Reproduce the example of Grenadier and Weiss (1997), or run it with other parameters.

    python main.py                 # the paper's parameters
    python main.py --Cu 0.95 --mu 0.5  # change any parameter; the others keep the paper's values
    python main.py --help          # list all parameters

Writes results/results.txt and the two figures to results/ (or to --outdir).
"""
import argparse
from dataclasses import fields
from pathlib import Path
import sys

from params import Params
import model
import figures

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Grenadier and Weiss (1997): results and figures.")
    for f in fields(Params):
        parser.add_argument(f"--{f.name}", type=float, default=f.default, 
                            help=f"default {f.default} (paper)")
    parser.add_argument("--ET", type=float, default=2.0, 
                        help="expected arrival time (years) for the strategy probabilities and Figure 2 (default 2)")
    parser.add_argument("--outdir", default="results", help="output folder (default: results)")
    return parser.parse_args()


def report(p: Params, ET: float) -> str:
    res = model.solve(p)
    lam0 = model.lambda_from_expected_arrival(ET, p)
    decision = "adopt now" if lam0 <= res.trigger else "wait"
    probs = model.strategy_probabilities(lam0, p)
    lines = [
        "Grenadier and Weiss (1997)",
        "",
        "Parameters: " + ", ".join(f"{f.name}={getattr(p, f.name)}" for f in fields(Params)),
        "",
        f"beta_plus       {res.beta_plus:.4f}",
        f"beta_minus      {res.beta_minus:.4f}",
        f"gamma           {res.gamma:.4f}",
        f"B1              {res.B1:.4f}",
        f"B0              {res.B0:.4f}",
        f"trigger lambda  {res.trigger:.4f}",
        f"critical horizon {res.critical_horizon:.2f} years",
        f"A_minus         {res.A_minus:.4f}",
        f"A_plus          {res.A_plus:.4f}",
        "",
        f"New technology expected in E[T] = {ET} years (lambda0 = {lam0:.4f}): {decision}",
        f"  firm value V       {model.value(lam0, p):.4f}",
        f"  P(adopt early)     {model.H(lam0, p):.4f}",
    ]
    lines += [f"  {k:<26} {v:.4f}" for k, v in probs.items()]
    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    p = Params(**{f.name: getattr(args, f.name) for f in fields(Params)})
    try:
        p.validate()
        text = report(p, args.ET)
    except ValueError as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.txt").write_text(text + "\n")
    figures.figure1(p, out / "figure1_strategies_vs_ET.pdf")
    figures.figure2(p, args.ET, out / "figure2_strategies_vs_mu.pdf")
    print(text)
    print(f"\nSaved results and figures to {out}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
