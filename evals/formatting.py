"""Number formatting for the Markdown reports, matching the dashboard digit for digit.

Python's ``format`` rounds an exact tie to even, so 3.625 prints as "3.62". The dashboard's
``toFixed`` and ``Math.round`` round it up to "3.63". These helpers round half away from zero
on the float's exact value, as JavaScript does, so a number reads the same in both places.
"""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal


def fixed(value: float, digits: int) -> str:
    """``value.toFixed(digits)`` in JavaScript."""
    return str(Decimal(value).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP))


def percent(rate: float) -> str:
    """``Math.round(rate * 100) + "%"`` in JavaScript."""
    return f"{fixed(rate * 100, 0)}%"
