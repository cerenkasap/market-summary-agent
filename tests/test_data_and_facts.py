from datetime import UTC, date, datetime, timedelta

import pandas as pd
import pytest

from market_summary.data import (
    DataError,
    PriceHistory,
    fill_latest_close,
    normalize_symbol,
    parse_headlines,
    session_in_progress,
)
from market_summary.facts import comparison_fact, price_facts, session_date


def history(closes, volumes=None, symbol="TEST", **kwargs):
    days = [date(2025, 1, 1) + timedelta(days=n) for n in range(len(closes))]
    bars = pd.DataFrame({"close": closes, "volume": volumes or [1000] * len(closes)}, index=days, dtype=float)
    return PriceHistory(symbol, bars, **kwargs)


# 21 days alternating between 100 and 101, ending on 100.
STEADY = [100 + n % 2 for n in range(21)]


def test_symbols():
    assert normalize_symbol(" aapl ") == "AAPL"
    assert normalize_symbol("eurusd") == "EURUSD=X"
    assert normalize_symbol("GOOGLE") == "GOOGLE"
    with pytest.raises(DataError):
        normalize_symbol("buy now!")


def test_facts_measure_the_last_session_against_earlier_ones():
    facts = price_facts(history([*STEADY, 105], [1000] * 21 + [3000]))
    assert facts["daily change"].value == pytest.approx(5)
    assert facts["typical daily move over 20 days"].value == pytest.approx(0.995, abs=0.001)
    assert facts["move as a multiple of typical"].value == pytest.approx(5.02, abs=0.01)
    assert facts["volume as a multiple of average"].value == pytest.approx(3)


def test_partial_session_volume_is_left_out():
    facts = price_facts(history([*STEADY, 105], in_progress=True))
    assert not any("volume" in name for name in facts)


def test_short_history_is_refused():
    with pytest.raises(DataError):
        price_facts(history([100, 101]))


def test_comparison_uses_the_same_day():
    other = history([50, 51, 60], symbol="SPY")
    assert comparison_fact(other, date(2025, 1, 2)).value == pytest.approx(2)
    with pytest.raises(DataError):
        comparison_fact(other, date(2025, 2, 1))
    assert session_date(other) == date(2025, 1, 3)


def test_session_in_progress():
    end = datetime(2025, 1, 3, 21, tzinfo=UTC)
    metadata = {"currentTradingPeriod": {"regular": {"end": end}}}
    assert session_in_progress(metadata, end.date(), end - timedelta(hours=1))
    assert not session_in_progress(metadata, end.date(), end + timedelta(hours=1))
    assert not session_in_progress(metadata, date(2025, 1, 2), end - timedelta(hours=1))
    assert not session_in_progress({}, end.date(), end)


def test_missing_latest_close_comes_from_the_quote():
    days = pd.to_datetime(["2025-01-02", "2025-01-03"])
    frame = pd.DataFrame({"Close": [100.0, None], "Volume": [10, 20]}, index=days)
    quote = {"regularMarketPrice": 102.0, "regularMarketTime": pd.Timestamp("2025-01-03 16:00")}
    assert fill_latest_close(frame, quote)["Close"].tolist() == [100, 102]
    old_quote = {**quote, "regularMarketTime": pd.Timestamp("2025-01-02 16:00")}
    assert pd.isna(fill_latest_close(frame, old_quote)["Close"].iloc[-1])


def test_headlines_come_from_the_session_window():
    def article(title, published):
        return {"content": {"title": title, "pubDate": published, "provider": None}}

    two_sessions = history([100, 101], timezone="America/New_York")  # January 1 and 2
    found = parse_headlines(
        [
            article("Too old", "2025-01-01T04:00:00Z"),  # still December 31 in New York
            article("Earlier", "2025-01-01T22:00:00Z"),
            article("That evening", "2025-01-03T01:00:00Z"),  # still January 2 in New York
            article("Next day", "2025-01-03T14:00:00Z"),
            article("Undated", None),
        ],
        two_sessions,
    )
    assert [(h.id, h.title) for h in found] == [("H1", "That evening"), ("H2", "Earlier")]
