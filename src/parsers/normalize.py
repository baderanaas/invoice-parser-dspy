"""Deterministic post-processing applied to LLM extraction output."""

import re
from datetime import date
from typing import Literal, Optional

DateOrder = Literal["DMY", "MDY"]

_NUMERIC_DATE = re.compile(r"(?<![\d.])(\d{1,2})[./-](\d{1,2})[./-](\d{4}|\d{2})(?![\d.])")


def _full_year(year: str) -> int:
    value = int(year)
    return value + 2000 if len(year) == 2 else value


def numeric_dates(text: str) -> list[tuple[int, int, int]]:
    """All ``(first, second, year)`` numeric dates such as 12/02/2022 or 23.02.22 in ``text``."""
    return [(int(a), int(b), _full_year(y)) for a, b, y in _NUMERIC_DATE.findall(text)]


def infer_date_order(text: str) -> Optional[DateOrder]:
    """Day/month order the document proves, or None if nothing in it settles the question."""
    dates = numeric_dates(text)
    day_first = any(a > 12 and b <= 12 for a, b, _ in dates)
    month_first = any(b > 12 and a <= 12 for a, b, _ in dates)
    if day_first == month_first:
        return None
    return "DMY" if day_first else "MDY"


def resolve_date_order(iso_date: Optional[str], text: str) -> Optional[str]:
    """Fix an ISO date whose day and month were swapped, using evidence from ``text``.

    The value is changed only when the document proves its date order and contains
    the numeric date the model read the wrong way round; otherwise it is returned as is.
    """
    if not iso_date:
        return iso_date
    try:
        parsed = date.fromisoformat(iso_date)
    except ValueError:
        return iso_date
    if parsed.day > 12 or parsed.day == parsed.month:
        return iso_date

    order = infer_date_order(text)
    if order is None:
        return iso_date

    for first, second, year in numeric_dates(text):
        if year != parsed.year:
            continue
        read_as_mdy = (first, second) == (parsed.month, parsed.day)
        read_as_dmy = (first, second) == (parsed.day, parsed.month)
        if order == "DMY" and read_as_mdy and not read_as_dmy:
            return date(year, second, first).isoformat()
        if order == "MDY" and read_as_dmy and not read_as_mdy:
            return date(year, first, second).isoformat()
    return iso_date
