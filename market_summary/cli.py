"""Command line entry point."""

import argparse
import json
import os
import sys

from dotenv import load_dotenv

from .agent import State, build_graph
from .data import YahooFinance

DEFAULT_MODEL = "gpt-6-luna"


def load_model():
    from langchain_openai import ChatOpenAI

    # Reasoning models only allow tool calls next to reasoning on the Responses API.
    return ChatOpenAI(model=os.getenv("OPENAI_MODEL") or DEFAULT_MODEL, use_responses_api=True)


def as_dict(state: State) -> dict:
    if state["status"] == "no data":
        return {"ticker": state["ticker"], "status": "no data", "note": state["note"]}
    report = state["draft"]
    cited = {each for driver in report.drivers for each in driver.headline_ids}
    return {
        "ticker": state["symbol"],
        "session": state["day"].isoformat(),
        "session_in_progress": state["history"].in_progress,
        "currency": state["history"].currency,
        "status": state["status"],
        "note": state.get("note"),
        "facts": {name: round(fact.value, 4) for name, fact in state["facts"].items()},
        **report.model_dump(),
        "sources": [
            {"id": h.id, "title": h.title, "publisher": h.publisher, "url": h.url}
            for h in state["headlines"]
            if h.id in cited
        ],
        "rejected_drafts": state.get("rejected", []),
    }


def as_text(state: State) -> str:
    if state["status"] == "no data":
        return f"{state['ticker']}: {state['note']}"
    result = as_dict(state)
    trading = ", still trading" if result["session_in_progress"] else ""
    lines = [f"{result['ticker']}, session of {result['session']}{trading}", "", result["summary"]]
    for driver in result["drivers"]:
        lines.append(f"- {driver['text']} [{', '.join(driver['headline_ids'])}]")
    lines += ["", "Facts"]
    lines += [f"  {name}: {fact}" for name, fact in state["facts"].items()]
    if result["sources"]:
        lines += ["", "Sources"]
        lines += [f"  [{s['id']}] {s['title']} ({s['publisher']}) {s['url']}" for s in result["sources"]]
    if result["note"]:
        lines += ["", f"Note: {result['note']} This text was filled in from the facts above."]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Explain a ticker's latest price move.")
    parser.add_argument("ticker", help="Yahoo Finance symbol, such as AAPL, BTC-USD or EURUSD")
    parser.add_argument("--json", action="store_true", help="print structured output")
    parser.add_argument(
        "--no-llm", action="store_true", help="report the calculated facts only; needs no API key"
    )
    args = parser.parse_args(argv)

    load_dotenv()
    if not args.no_llm and not os.getenv("OPENAI_API_KEY"):
        print(
            "OPENAI_API_KEY is not set. Add it to .env, or use --no-llm for the facts only.", file=sys.stderr
        )
        return 2

    graph = build_graph(YahooFinance(), None if args.no_llm else load_model())
    state = graph.invoke({"ticker": args.ticker})
    print(json.dumps(as_dict(state), indent=2) if args.json else as_text(state))
    return 1 if state["status"] == "no data" else 0
