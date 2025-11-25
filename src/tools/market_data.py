from datetime import date

def get_mock_price_data(ticker: str) -> dict:
    """
    Returns simple fake price data for the last day.
    In a real system you'd query a market data API.
    """
    # NOTE: Completely mocked numbers for demo purposes.
    return {
        "ticker": ticker,
        "as_of": str(date.today()),
        "last_price": 100.5,
        "previous_close": 99.0,
        "pct_change": round((100.5 / 99.0 - 1) * 100, 2),
        "volume": 12_345_678,
    }

def get_mock_headlines(ticker: str) -> list[dict]:
    """
    Returns a few fake headlines related to the ticker.
    In real life you'd integrate with a news API or internal feed.
    """
    return [
        {
            "source": "NewsWire",
            "headline": f"{ticker} beats earnings expectations, raises guidance",
        },
        {
            "source": "MarketDaily",
            "headline": f"Analysts turn more positive on {ticker} after strong results",
        },
        {
            "source": "MacroWatch",
            "headline": "Risk sentiment improves as inflation data cools",
        },
    ]
