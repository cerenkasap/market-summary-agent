"""Every number the report may use is calculated here, never by the language model."""

from dataclasses import dataclass
from datetime import date

from .data import DataError, PriceHistory

LOOKBACK = 20


@dataclass(frozen=True)
class Fact:
    name: str
    value: float
    kind: str  # "percent", "size" (a percentage with no direction), "price", "volume" or "ratio"

    def __str__(self) -> str:
        if self.kind == "percent":
            return f"{self.value:+.2f}%"
        if self.kind == "size":
            return f"{self.value:.2f}%"
        if self.kind == "volume":
            return f"{self.value:,.0f}"
        if self.kind == "ratio":
            return f"{self.value:.1f}"
        return f"{self.value:,.2f}" if abs(self.value) >= 10 else f"{self.value:.4f}"


def session_date(history: PriceHistory) -> date:
    return history.bars.index[-1]


def price_facts(history: PriceHistory) -> dict[str, Fact]:
    """Describe the latest session relative to the previous close and the 20 days before it."""
    close, volume = history.bars["close"], history.bars["volume"]
    if len(close) < LOOKBACK + 2:
        raise DataError(f"{history.symbol} has too little price history to judge a move.")

    returns = close.pct_change() * 100
    change = returns.iloc[-1]
    facts = [
        Fact("last price", close.iloc[-1], "price"),
        Fact("previous close", close.iloc[-2], "price"),
        Fact("change", close.iloc[-1] - close.iloc[-2], "price"),
        Fact("daily change", change, "percent"),
        Fact("5-day change", (close.iloc[-1] / close.iloc[-6] - 1) * 100, "percent"),
    ]

    # Today is left out of its own yardstick, so a big move cannot make itself look normal.
    typical = returns.iloc[-LOOKBACK - 1 : -1].abs().mean()
    if typical > 0:
        facts.append(Fact("typical daily move over 20 days", typical, "size"))
        facts.append(Fact("move as a multiple of typical", abs(change) / typical, "ratio"))

    # Volume from a session still trading is not comparable with full days. FX has none.
    average_volume = volume.iloc[-LOOKBACK - 1 : -1].mean()
    if average_volume > 0 and volume.iloc[-1] > 0 and not history.in_progress:
        facts.append(Fact("volume", volume.iloc[-1], "volume"))
        facts.append(Fact("average volume over 20 days", average_volume, "volume"))
        facts.append(Fact("volume as a multiple of average", volume.iloc[-1] / average_volume, "ratio"))

    return {fact.name: Fact(fact.name, float(fact.value), fact.kind) for fact in facts}


def comparison_fact(history: PriceHistory, day: date) -> Fact:
    """The same session's move for another symbol, such as an index or a competitor."""
    close = history.bars["close"]
    if day not in close.index[1:]:
        raise DataError(f"{history.symbol} has no price for {day}, so it cannot be compared.")
    position = close.index.get_loc(day)
    change = (close.iloc[position] / close.iloc[position - 1] - 1) * 100
    return Fact(f"{history.symbol} daily change", float(change), "percent")
