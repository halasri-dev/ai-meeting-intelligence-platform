"""
Deterministic (code, not LLM) resolution of relative deadline phrases
("tomorrow", "Friday", "by end of week") into absolute YYYY-MM-DD
dates, anchored to when the meeting actually happened.

Built empirically, not from documentation alone -- dateparser's raw
behavior has real gotchas that were found by testing against the
target phrases directly before writing this:
- "due Wednesday" fails to parse at all; "Wednesday" alone works.
  Same for "by tomorrow morning" vs "tomorrow", "next Monday" vs
  "Monday" -- surrounding words silently break matching, so noise
  words get stripped before handing text to dateparser.
- "end of week" / "end of month" aren't understood by dateparser at
  all (returns None) -- handled explicitly instead.
- PREFER_DATES_FROM="future" (needed so "Friday" resolves forward,
  not to a Friday that already passed) will jump an explicit date
  like "July 10th" a full year ahead if that day-of-month has already
  passed this year. PREFER_DATES_FROM="current_period" fixes that but
  breaks weekday resolution (pushes it into the past instead). Routed
  based on whether the phrase looks like an explicit calendar date
  (contains a month name) vs. a relative expression.
"""

import re
from datetime import datetime, timedelta
from typing import Optional

import dateparser

_STRIP_PREFIXES = re.compile(
    r"^\s*(by|due|no later than|before|on)\s+", re.IGNORECASE
)
_STRIP_SUFFIXES = re.compile(
    r"\s+(morning|afternoon|evening|EOD|COB)\s*$", re.IGNORECASE
)
_WEEKDAYS = r"(monday|tuesday|wednesday|thursday|friday|saturday|sunday)"
# Only strip "next"/"this" when followed by a weekday name -- "next
# Monday" needs the qualifier stripped for dateparser to match, but
# "next week"/"next month" need it KEPT (verified empirically: without
# this restriction, "next week" broke).
_STRIP_QUALIFIERS = re.compile(
    rf"^\s*(this coming|this|next)\s+(?={_WEEKDAYS})", re.IGNORECASE
)
_MONTH_NAME = re.compile(
    r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b",
    re.IGNORECASE,
)
_NULLISH = {"", "null", "none", "n/a", "not specified", "unspecified", "no date", "tbd"}


def resolve_deadline(raw_deadline: Optional[str], anchor_date: datetime) -> Optional[str]:
    """raw_deadline is whatever phrase the Action Item Agent extracted
    verbatim from the transcript (e.g. "tomorrow", "by end of week"),
    never asked to compute a date itself. anchor_date is when the
    meeting happened. Returns YYYY-MM-DD or None."""

    if not raw_deadline:
        return None

    text = raw_deadline.strip()
    if text.lower() in _NULLISH:
        return None

    lowered = text.lower()

    if "end of week" in lowered:
        # business convention: Friday of the current week (or next
        # Friday if the meeting itself falls on a weekend)
        days_until_friday = (4 - anchor_date.weekday()) % 7
        return (anchor_date + timedelta(days=days_until_friday)).strftime("%Y-%m-%d")

    if "end of month" in lowered:
        if anchor_date.month == 12:
            last_day = datetime(anchor_date.year, 12, 31)
        else:
            last_day = datetime(anchor_date.year, anchor_date.month + 1, 1) - timedelta(days=1)
        return last_day.strftime("%Y-%m-%d")

    if "end of day" in lowered or lowered in ("eod", "cob"):
        return anchor_date.strftime("%Y-%m-%d")

    cleaned = _STRIP_PREFIXES.sub("", text)
    cleaned = _STRIP_QUALIFIERS.sub("", cleaned)
    cleaned = _STRIP_SUFFIXES.sub("", cleaned).strip()

    if not cleaned:
        return None

    prefer = "current_period" if _MONTH_NAME.search(cleaned) else "future"

    parsed = dateparser.parse(
        cleaned,
        settings={"RELATIVE_BASE": anchor_date, "PREFER_DATES_FROM": prefer},
    )

    return parsed.strftime("%Y-%m-%d") if parsed else None
