"""Exact, single-channel B3-P sign-separation probe (no data or training)."""

from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

GateRule = Literal["spike", "residual"]
ResetRule = Literal["standard", "separating"]

_BETA = {1: Fraction(7, 8), -1: Fraction(3, 8), 0: Fraction(5, 8)}
_RESET_SIZE = {"standard": Fraction(1), "separating": Fraction(5, 4)}


@dataclass(frozen=True)
class ProbeStep:
    current: Fraction
    beta: Fraction
    pre_reset: Fraction
    spike: int
    post_reset: Fraction


def trace(
    currents: Iterable[int | Fraction],
    *,
    gate: GateRule,
    reset: ResetRule = "standard",
) -> tuple[ProbeStep, ...]:
    """Run from zero state with inclusive thresholds at ±1.

    Both rules use the silent rate after no spike. The residual-sign rule also
    uses the silent rate after a spike with exactly zero residual, where the
    choice cannot affect the next voltage. Use integers or Fractions for inputs.
    """
    if gate not in ("spike", "residual"):
        raise ValueError("gate must be 'spike' or 'residual'")
    if reset not in _RESET_SIZE:
        raise ValueError("reset must be 'standard' or 'separating'")
    reset_size = _RESET_SIZE[reset]

    voltage = Fraction(0)
    previous_spike = 0
    steps = []
    for current in currents:
        if not isinstance(current, (int, Fraction)):
            raise TypeError("currents must be integers or Fractions")
        current = Fraction(current)
        branch = previous_spike
        if previous_spike != 0 and gate == "residual":
            branch = int(voltage > 0) - int(voltage < 0)
        beta = _BETA[branch]
        pre_reset = beta * voltage + current
        spike = int(pre_reset >= 1) - int(pre_reset <= -1)
        voltage = pre_reset - reset_size * spike
        steps.append(ProbeStep(current, beta, pre_reset, spike, voltage))
        previous_spike = spike
    return tuple(steps)


def main() -> None:
    """Print both gates' exact trajectories for the protocol's controls."""
    print("B3-P exact trajectories from zero state; thresholds -1 and +1 are inclusive.")
    print("Each step: (I, beta, U, s, V); fractions are reduced.")
    for reset, reset_size in _RESET_SIZE.items():
        print(f"{reset} reset (V = U - {reset_size} * s)")
        for label, currents in (
            ("protocol", (Fraction(9, 8), Fraction(69, 64))),
            ("silent nonzero residual", (Fraction(1, 2), Fraction(11, 16))),
            ("firing zero residual", (reset_size, Fraction(3, 4))),
        ):
            for sign in (1, -1):
                signed = tuple(sign * current for current in currents)
                print(f"  {label}, {'positive' if sign == 1 else 'negative'}:")
                for gate in ("spike", "residual"):
                    steps = trace(signed, gate=gate, reset=reset)
                    formatted = " -> ".join(
                        f"({step.current}, {step.beta}, {step.pre_reset}, "
                        f"{step.spike:+d}, {step.post_reset})"
                        for step in steps
                    )
                    print(f"    {gate:8s} {formatted}")
    print("The synthetic comparison separates the rules; it does not favor a new SHD reset.")


if __name__ == "__main__":
    main()
