"""Checks a drafted report against the facts and headlines it was given.

These are plain code rather than a second model call, so the same draft always gets the
same verdict and every rejection has a reason that can be sent back to the writer.
"""

import re
from collections.abc import Iterable
from datetime import date

from pydantic import BaseModel, Field

from .data import Headline
from .facts import Fact


class Driver(BaseModel):
    text: str = Field(description="One sentence on what the cited headlines report.")
    headline_ids: list[str] = Field(description="Ids of the headlines behind it, such as H2.")


class Report(BaseModel):
    summary: str = Field(description="Two to four sentences on the size and context of the move.")
    drivers: list[Driver] = Field(description="Possible reasons, each tied to headlines.")
    explained: bool = Field(description="True only if the headlines plausibly explain the move.")


NUMBER = re.compile(
    r"(?<![\w.,])(?P<sign>[-+\u2212]?)[$€£¥]?(?P<digits>\d[\d,]*(?:\.\d+)?)"
    r"(?:\s?(?P<unit>%|percent\b|thousand\b|million\b|billion\b|[KMB]\b))?"
)
SCALE = {"thousand": 1e3, "k": 1e3, "million": 1e6, "m": 1e6, "billion": 1e9, "b": 1e9}
# Digits that name something instead of measuring it.
LABELS = re.compile(
    r"\b(?:(?:5|20)[- ](?:day|session|trading)\w*|S&P 500|Nasdaq[- ]100|Russell 2000)\b", re.I
)
UP = {"up", "rose", "rise", "gained", "gain", "climbed", "advanced", "jumped", "added", "higher", "increased"}
DOWN = {
    "down",
    "fell",
    "fall",
    "lost",
    "loss",
    "dropped",
    "declined",
    "slid",
    "slipped",
    "lower",
    "decreased",
}


def _direction(text_before: str) -> int:
    """+1 or -1 if one of the last four words before a number says which way it moved."""
    clause = re.split(r"[.;,]\s", text_before)[-1]
    for word in reversed(re.findall(r"[A-Za-z]+", clause)[-4:]):
        if word.lower() in UP:
            return 1
        if word.lower() in DOWN:
            return -1
    return 0


def _states(text: str, fact: Fact) -> bool:
    """True when some percentage in `text` is `fact` at the precision written."""
    percents = [match for match in NUMBER.finditer(text) if match["unit"] in ("%", "percent")]
    return any(not unsupported_numbers(match[0].lstrip("+-\u2212"), [fact]) for match in percents)


def unsupported_numbers(text: str, facts: Iterable[Fact], sources: str = "") -> list[str]:
    """Numbers in `text` that match no fact at the precision written and are not in `sources`."""
    facts = list(facts)
    quoted = {match["digits"] for match in NUMBER.finditer(sources)}
    text = LABELS.sub(lambda match: " " * len(match[0]), text)
    problems = []
    for match in NUMBER.finditer(text):
        digits, unit = match["digits"].rstrip(","), (match["unit"] or "").lower()
        if digits in quoted:
            continue
        scale = SCALE.get(unit, 1)
        value = float(digits.replace(",", "")) * scale
        decimals = len(digits.partition(".")[2])
        tolerance = 0.5 * 10**-decimals * scale * 1.0001
        is_percent = unit in ("%", "percent")
        matching = [
            fact
            for fact in facts
            if (fact.kind in ("percent", "size")) == is_percent and abs(abs(fact.value) - value) <= tolerance
        ]
        stated = match[0].strip()
        if not matching:
            problems.append(f"{stated} is not in the facts.")
            continue
        direction = {"-": -1, "\u2212": -1, "+": 1}.get(match["sign"]) or _direction(text[: match.start()])
        wrong_way = all(fact.kind == "percent" and fact.value * direction < 0 for fact in matching)
        if is_percent and direction and wrong_way:
            problems.append(f"{stated} is described as moving the wrong way.")
    return problems


def check_report(report: Report, facts: dict[str, Fact], headlines: list[Headline], day: date) -> list[str]:
    """Return every problem found. An empty list means the report can be shown."""
    by_id = {headline.id: headline for headline in headlines}
    summary = report.summary.replace(day.isoformat(), "")
    problems = unsupported_numbers(summary, facts.values())

    daily = facts["daily change"]
    if not _states(summary, daily):
        problems.append(f"The summary must state the daily change ({daily}).")

    for driver in report.drivers:
        unknown = [each for each in driver.headline_ids if each not in by_id]
        if unknown:
            problems.append(f"Unknown headline ids: {', '.join(unknown)}.")
        if not driver.headline_ids:
            problems.append(f"No headline is cited for: {driver.text!r}")
        cited = [by_id[each] for each in driver.headline_ids if each in by_id]
        sources = " ".join(f"{headline.title} {headline.summary}" for headline in cited)
        problems += unsupported_numbers(driver.text, facts.values(), sources)

    if report.explained and not report.drivers:
        problems.append("The move is marked as explained, but no headline is cited for it.")
    return problems
