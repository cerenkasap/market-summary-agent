from typing import cast
from ..llm import get_llm
from ..tools.market_data import get_mock_price_data, get_mock_headlines
from .state import MarketSummaryState

_llm = get_llm()  # reuse across nodes


def fetch_market_data_node(state: MarketSummaryState) -> MarketSummaryState:
    ticker = cast(str, state.get("ticker"))
    price_data = get_mock_price_data(ticker)
    headlines = get_mock_headlines(ticker)
    state["price_data"] = price_data
    state["headlines"] = headlines
    return state


def summarize_price_node(state: MarketSummaryState) -> MarketSummaryState:
    price_data = cast(dict, state["price_data"])
    prompt = (
        "You are a concise sell-side market analyst. "
        "Summarize today's price move in one sentence for a daily note.\n\n"
        f"Data: {price_data}\n\n"
        "Include direction, magnitude (%), and any noteworthy volume/context if applicable."
    )
    response = _llm.invoke(prompt)
    state["price_summary"] = response.content if hasattr(response, "content") else str(response)
    return state


def summarize_news_node(state: MarketSummaryState) -> MarketSummaryState:
    headlines = cast(list, state["headlines"])
    prompt = (
        "You are a macro & single-name news summarizer for a trading desk.\n"
        "Given these headlines, summarize in 2–3 bullet points the key themes that "
        "might matter for the ticker.\n\n"
        f"Headlines: {headlines}\n\n"
        "Output: 2–3 bullet points."
    )
    response = _llm.invoke(prompt)
    state["news_summary"] = response.content if hasattr(response, "content") else str(response)
    return state


def final_summary_node(state: MarketSummaryState) -> MarketSummaryState:
    ticker = state["ticker"]
    price_summary = state["price_summary"]
    news_summary = state["news_summary"]

    prompt = (
        "You are preparing a short daily market summary for a salesperson on a trading desk.\n\n"
        f"Ticker: {ticker}\n"
        f"Price summary: {price_summary}\n\n"
        f"News themes:\n{news_summary}\n\n"
        "Write 1 short paragraph (3–4 sentences) explaining what happened today for this ticker, "
        "linking price action to the news themes. Avoid any compliance-sensitive language or "
        "forward-looking guarantees; keep it high-level and informational."
    )

    response = _llm.invoke(prompt)
    state["final_summary"] = response.content if hasattr(response, "content") else str(response)
    return state
