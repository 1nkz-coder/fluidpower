"""Fluid cleanliness: ISO 4406 codes and filter beta ratios (ISO 16889).

ISO 4406 assigns a scale number to the number of particles per millilitre
equal to or larger than 4, 6 and 14 um(c). Each step doubles the count. The
upper limit of scale number ``n`` is tabulated below (ISO 4406:1999/2021,
Table 1).
"""

from __future__ import annotations

import bisect
import math

#: Upper limit (particles per mL, inclusive) of scale numbers 0 to 28.
ISO4406_UPPER = (
    0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64, 1.3, 2.5, 5.0, 10.0, 20.0, 40.0, 80.0, 160.0,
    320.0, 640.0, 1300.0, 2500.0, 5000.0, 10000.0, 20000.0, 40000.0, 80000.0, 160000.0,
    320000.0, 640000.0, 1300000.0, 2500000.0,
)


def iso4406_scale_number(count_per_ml: float) -> int:
    """ISO 4406 scale number for a particle count per mL.

    Counts above 2 500 000 per mL return 29 (reported as ``>28``).
    """
    if count_per_ml < 0:
        raise ValueError("count must be non-negative")
    return bisect.bisect_left(ISO4406_UPPER, count_per_ml)


def iso4406_range(scale_number: int) -> tuple[float, float]:
    """(more than, up to and including) particle counts per mL for a scale number."""
    if not 0 <= scale_number <= 28:
        raise ValueError("scale number must be 0 to 28")
    lo = 0.0 if scale_number == 0 else ISO4406_UPPER[scale_number - 1]
    return lo, ISO4406_UPPER[scale_number]


def iso4406_code(n4: float, n6: float, n14: float) -> str:
    """Three-part code R4/R6/R14 from cumulative counts per mL."""
    if not n4 >= n6 >= n14:
        raise ValueError("cumulative counts must satisfy n4 >= n6 >= n14")
    parts = []
    for n in (n4, n6, n14):
        s = iso4406_scale_number(n)
        parts.append(">28" if s > 28 else str(s))
    return "/".join(parts)


def parse_iso4406(code: str) -> tuple[int, ...]:
    """Parse a code such as ``"18/16/13"`` into scale numbers."""
    return tuple(int(p) for p in code.strip().split("/"))


def iso4406_max_counts(code: str) -> tuple[float, ...]:
    """Upper particle counts per mL allowed by a code."""
    return tuple(iso4406_range(s)[1] for s in parse_iso4406(code))


# ---------------------------------------------------------------------------
# Filtration
# ---------------------------------------------------------------------------


def beta_ratio(upstream: float, downstream: float) -> float:
    """Filtration ratio beta_x = upstream count / downstream count (ISO 16889)."""
    if downstream <= 0:
        return math.inf
    return upstream / downstream


def filter_efficiency(beta: float) -> float:
    """Capture efficiency (fraction) for a beta ratio: ``1 - 1/beta``."""
    return 1.0 - 1.0 / beta


def beta_from_efficiency(efficiency: float) -> float:
    """Beta ratio for a capture efficiency (fraction)."""
    return 1.0 / (1.0 - efficiency)


def downstream_count(upstream: float, beta: float) -> float:
    return upstream / beta


def steady_state_count(ingression_rate: float, flow: float, beta: float) -> float:
    """Equilibrium particle concentration with one full-flow filter.

    Particles enter at ``ingression_rate`` (particles per unit time) and the
    filter removes ``(1 - 1/beta)`` of those passing it at volumetric ``flow``.
    Balance gives ``c = ingression / (flow (1 - 1/beta))`` (particles per
    unit volume, in the units of ``ingression_rate / flow``).
    """
    return ingression_rate / (flow * filter_efficiency(beta))


def code_improvement_steps(beta: float) -> float:
    """How many ISO 4406 scale numbers a single pass through a filter lowers the count."""
    return math.log2(beta)


__all__ = [
    "ISO4406_UPPER", "iso4406_scale_number", "iso4406_range", "iso4406_code",
    "parse_iso4406", "iso4406_max_counts", "beta_ratio", "filter_efficiency",
    "beta_from_efficiency", "downstream_count", "steady_state_count", "code_improvement_steps",
]
