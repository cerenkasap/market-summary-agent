"""Runs the whole graph with a scripted model and invented prices, so no network is needed."""

from datetime import UTC, datetime

import pytest
from langchain_core.messages import AIMessage
from openai import OpenAIError

from market_summary.agent import MAX_DRAFTS, MAX_RESEARCH_ROUNDS, build_graph
from market_summary.checks import Driver, Report
from market_summary.cli import as_dict, as_text
from market_summary.data import DataError, Headline
from tests.test_data_and_facts import STEADY, history

HEADLINE = Headline("H1", "Test Corp wins a large order", "Test Wire", datetime(2025, 1, 22, tzinfo=UTC))
GOOD = Report(
    summary="TEST rose 5.00% while SPY rose 1.00%.",
    drivers=[Driver(text="The company may have been helped by a large order.", headline_ids=["H1"])],
    explained=True,
)
BAD = Report(summary="TEST rose 7.00%.", drivers=[], explained=False)


class FakeData:
    def prices(self, symbol):
        if symbol == "TEST":
            return history([*STEADY, 105])
        if symbol == "SPY":
            return history([*STEADY, 101], symbol="SPY")
        raise DataError(f"No prices for {symbol}.")

    def headlines(self, symbol, as_of):
        return [HEADLINE]


class ScriptedModel:
    """Replays tool calls and drafts in order, repeating the last one, and records prompts."""

    def __init__(self, research, drafts):
        self.steps = {"research": research, "write": drafts}
        self.prompts = {"research": [], "write": []}

    def _bind(self, stage):
        model = self

        class Bound:
            def invoke(self, messages):
                model.prompts[stage].append(messages)
                steps = model.steps[stage]
                step = steps[min(len(model.prompts[stage]), len(steps)) - 1]
                if isinstance(step, Exception):
                    raise step
                # A real model never sends the same message id twice.
                return step.model_copy(update={"id": None}) if isinstance(step, AIMessage) else step

        return Bound()

    def bind_tools(self, tools):
        return self._bind("research")

    def with_structured_output(self, schema):
        return self._bind("write")


def calls(*requested):
    return AIMessage(
        "",
        tool_calls=[
            {"name": name, "args": args, "id": f"{name}-{n}"} for n, (name, args) in enumerate(requested)
        ],
    )


DONE = AIMessage("done")
RESEARCH = [calls(("get_headlines", {}), ("compare_with", {"symbol": "SPY"})), DONE]


def run(model, ticker="test"):
    return build_graph(FakeData(), model).invoke({"ticker": ticker})


def test_researched_and_checked_report():
    result = as_dict(run(ScriptedModel(RESEARCH, [GOOD])))
    assert result["status"] == "checked"
    assert result["facts"]["SPY daily change"] == pytest.approx(1)
    assert [source["id"] for source in result["sources"]] == ["H1"]
    assert result["rejected_drafts"] == []


def test_agent_can_skip_the_tools():
    model = ScriptedModel([DONE], [Report(summary="TEST rose 5.00%.", drivers=[], explained=False)])
    state = run(model)
    assert state["status"] == "checked" and state["headlines"] == []


def test_rejected_draft_is_revised_with_the_reason():
    model = ScriptedModel(RESEARCH, [BAD, GOOD])
    state = run(model)
    assert state["status"] == "checked" and state["draft"] == GOOD
    assert "7.00% is not in the facts." in model.prompts["write"][1][-1].content
    assert len(as_dict(state)["rejected_drafts"]) == 1


def test_repeated_bad_drafts_never_reach_the_reader():
    model = ScriptedModel(RESEARCH, [BAD])
    state = run(model)
    assert state["status"] == "template"
    assert len(model.prompts["write"]) == MAX_DRAFTS
    assert "7.00" not in as_text(state) and "rose 5.00%" in as_text(state)


def test_research_is_bounded():
    model = ScriptedModel(
        [calls(("compare_with", {"symbol": "SPY"}))],
        [GOOD.model_copy(update={"drivers": [], "explained": False})],
    )
    assert run(model)["status"] == "checked"
    assert len(model.prompts["research"]) == MAX_RESEARCH_ROUNDS


def test_tool_errors_go_back_to_the_model():
    model = ScriptedModel([calls(("compare_with", {"symbol": "NOPE"}), ("made_up", {})), DONE], [BAD])
    run(model)
    replies = [message.content for message in model.prompts["research"][1][-2:]]
    assert replies == ["No prices for NOPE.", "There is no tool called made_up."]


@pytest.mark.parametrize(
    "model",
    [ScriptedModel([OpenAIError("offline")], []), ScriptedModel([DONE], [OpenAIError("offline")])],
)
def test_model_outage_still_gives_the_facts(model):
    state = run(model)
    assert state["status"] == "template" and "could not be reached" in as_text(state)


def test_without_a_model():
    assert "rose 5.00% to 105.00" in as_text(run(None))


def test_unknown_ticker():
    state = run(None, "NOPE")
    assert state["status"] == "no data" and as_text(state) == "NOPE: No prices for NOPE."
