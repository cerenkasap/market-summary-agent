from typing import TypedDict, List, Dict

class MarketSummaryState(TypedDict, total=False):
    """
    State that moves through the LangGraph workflow.
    Fields are gradually filled by each node.
    """
    ticker: str
    price_data: Dict
    headlines: List[Dict]
    price_summary: str
    news_summary: str
    final_summary: str
