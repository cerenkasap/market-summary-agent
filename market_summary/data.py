"""Prices and headlines from Yahoo Finance."""

import re
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Protocol

import pandas as pd
import yfinance as yf

CURRENCIES = {
    "AUD", "BRL", "CAD", "CHF", "CNY", "EUR", "GBP", "HKD", "INR", "JPY",
    "KRW", "MXN", "NOK", "NZD", "PLN", "SEK", "SGD", "TRY", "USD", "ZAR",
}  # fmt: skip

HEADLINE_DAYS = 3


class DataError(Exception):
    """The data source has nothing usable for this symbol."""


@dataclass(frozen=True)
class PriceHistory:
    """Daily bars, oldest first, with `close` and `volume` columns and a date index."""

    symbol: str
    bars: pd.DataFrame
    currency: str | None = None
    in_progress: bool = False


@dataclass(frozen=True)
class Headline:
    id: str
    title: str
    publisher: str
    published: datetime
    summary: str = ""
    url: str = ""


class MarketData(Protocol):
    def prices(self, symbol: str) -> PriceHistory: ...

    def headlines(self, symbol: str, as_of: date) -> list[Headline]: ...


def normalize_symbol(text: str) -> str:
    """Clean up user input and map currency pairs to Yahoo's form (EURUSD -> EURUSD=X)."""
    symbol = text.strip().upper()
    if not re.fullmatch(r"[A-Z0-9.^=\-]{1,15}", symbol):
        raise DataError(f"{text!r} does not look like a ticker symbol.")
    if len(symbol) == 6 and symbol[:3] in CURRENCIES and symbol[3:] in CURRENCIES:
        return f"{symbol}=X"
    return symbol


def session_in_progress(metadata: dict, last_bar: date, now: datetime) -> bool:
    """True when the last daily bar belongs to a session that has not closed yet."""
    end = metadata.get("currentTradingPeriod", {}).get("regular", {}).get("end")
    if not isinstance(end, datetime):
        return False
    return end.date() == last_bar and now < end


def parse_headlines(articles: list[dict], as_of: date, limit: int = 8) -> list[Headline]:
    """Keep dated articles from around the session, newest first, and number them H1, H2, ..."""
    earliest = as_of - timedelta(days=HEADLINE_DAYS)
    found = []
    for article in articles:
        content = article.get("content") or {}
        title, published = content.get("title"), content.get("pubDate")
        if not title or not published:
            continue
        when = datetime.fromisoformat(published)
        if when.date() < earliest:
            continue
        found.append((when, content))

    found.sort(key=lambda item: item[0], reverse=True)
    return [
        Headline(
            id=f"H{number}",
            title=content["title"],
            publisher=(content.get("provider") or {}).get("displayName") or "unknown",
            published=when,
            summary=content.get("summary") or "",
            url=(content.get("canonicalUrl") or {}).get("url") or "",
        )
        for number, (when, content) in enumerate(found[:limit], start=1)
    ]


class YahooFinance:
    def prices(self, symbol: str) -> PriceHistory:
        ticker = yf.Ticker(symbol)
        try:
            # Unadjusted closes, so a dividend does not change the quoted daily move.
            frame = ticker.history(period="3mo", interval="1d", auto_adjust=False)
            metadata = dict(ticker.get_history_metadata() or {}) if len(frame) else {}
        except Exception as error:  # yfinance passes through many network error types
            raise DataError(f"Could not load prices for {symbol}: {error}") from error
        if frame.empty:
            raise DataError(f"Yahoo Finance returned no prices for {symbol}.")

        bars = frame[["Close", "Volume"]].dropna(subset=["Close"])
        bars.columns = ["close", "volume"]
        bars.index = [stamp.date() for stamp in bars.index]
        return PriceHistory(
            symbol=symbol,
            bars=bars,
            currency=metadata.get("currency"),
            in_progress=session_in_progress(metadata, bars.index[-1], datetime.now(UTC)),
        )

    def headlines(self, symbol: str, as_of: date) -> list[Headline]:
        try:
            articles = yf.Ticker(symbol).get_news(count=20)
        except Exception as error:
            raise DataError(f"Could not load headlines for {symbol}: {error}") from error
        return parse_headlines(articles, as_of)
