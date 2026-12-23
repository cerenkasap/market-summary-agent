from datetime import UTC, date, datetime

import pytest

from market_summary.checks import Driver, Report, check_report, unsupported_numbers
from market_summary.data import Headline
from market_summary.facts import Fact

DAY = date(2025, 3, 14)
FACTS = {
    fact.name: fact
    for fact in [
        Fact("last price", 213.49, "price"),
        Fact("daily change", 1.8231, "percent"),
        Fact("typical daily move over 20 days", 1.16, "size"),
        Fact("SPY daily change", -0.42, "percent"),
        Fact("volume", 60_107_582, "volume"),
        Fact("volume as a multiple of average", 1.24, "ratio"),
    ]
}
HEADLINES = [
    Headline(
        "H1", "Example Corp to buy back $5 billion of stock", "Test Wire", datetime(2025, 3, 14, tzinfo=UTC)
    )
]


def report(summary="Shares rose 1.82%.", drivers=(), explained=False):
    return Report(summary=summary, drivers=list(drivers), explained=explained)


@pytest.mark.parametrize(
    "text",
    [
        "Shares rose 1.82% to $213.49.",
        "Shares gained 1.8% while SPY fell 0.4%.",
        "The move was +1.82%, against \u22120.42% for SPY.",
        "Volume was 60.1 million, or 1.2 times the 20-day average.",
        "The move was down from a typical 1.16%.",
        "The S&P 500 was lower, with SPY down 0.42%.",
        "Volume reached 60,107,582, well above average.",
    ],
)
def test_supported_numbers_pass(text):
    assert unsupported_numbers(text, FACTS.values()) == []


@pytest.mark.parametrize(
    "text",
    [
        "Shares rose 1.83%.",  # close, but wrong at this precision
        "Shares rose 213.49%.",  # a price presented as a percentage
        "Shares closed at 1.82.",  # a percentage presented as a price
        "Shares fell 1.82%.",  # wrong direction
        "SPY gained 0.42%.",
        "The move was -1.82%.",
        "Volume was 60.1 billion.",
        "Analysts see $250 next year.",
    ],
)
def test_unsupported_numbers_are_caught(text):
    assert len(unsupported_numbers(text, FACTS.values())) == 1


def test_good_report_passes():
    drivers = [Driver(text="The company announced a $5 billion buyback.", headline_ids=["H1"])]
    assert check_report(report(drivers=drivers, explained=True), FACTS, HEADLINES, DAY) == []


def test_summary_must_state_the_daily_change():
    problems = check_report(report("Shares closed at 213.49. SPY fell 0.42%."), FACTS, HEADLINES, DAY)
    assert problems == ["The summary must state the daily change (+1.82%)."]


@pytest.mark.parametrize(
    ("drivers", "explained", "expected"),
    [
        ([Driver(text="Earnings beat.", headline_ids=["H9"])], True, "Unknown headline ids"),
        ([Driver(text="Earnings beat.", headline_ids=[])], True, "No headline is cited"),
        ([Driver(text="A $6 billion buyback.", headline_ids=["H1"])], True, "not in the facts"),
        ([], True, "no headline is cited"),
    ],
)
def test_unsupported_reasons_are_caught(drivers, explained, expected):
    problems = check_report(report(drivers=drivers, explained=explained), FACTS, HEADLINES, DAY)
    assert len(problems) == 1 and expected in problems[0]
