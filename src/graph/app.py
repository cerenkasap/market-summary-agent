from langgraph.graph import StateGraph, END
from .state import MarketSummaryState
from .nodes import (
    fetch_market_data_node,
    summarize_price_node,
    summarize_news_node,
    final_summary_node,
)

def build_graph():
    graph = StateGraph(MarketSummaryState)

    graph.add_node("fetch_market_data", fetch_market_data_node)
    graph.add_node("summarize_price", summarize_price_node)
    graph.add_node("summarize_news", summarize_news_node)
    graph.add_node("final_summary", final_summary_node)

    graph.set_entry_point("fetch_market_data")
    graph.add_edge("fetch_market_data", "summarize_price")
    graph.add_edge("summarize_price", "summarize_news")
    graph.add_edge("summarize_news", "final_summary")
    graph.add_edge("final_summary", END)

    return graph.compile()


_app = build_graph()


def run_market_summary(ticker: str) -> MarketSummaryState:
    """
    Convenience entry point used by main.py.
    """
    initial_state: MarketSummaryState = {"ticker": ticker}
    final_state = _app.invoke(initial_state)
    return final_state
