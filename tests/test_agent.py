import sqlite3
from types import SimpleNamespace

import pandas as pd
from langgraph.types import Command

from agent import Plan, allocate, build_graph, check_brief, check_plan
from analytics import channel_stats
from make_data import make_data

BRIEF = dict(product="App", goal="Sign-ups", audience="Women 25-34", budget=500000, days=30,
             channels=["Google Ads", "Instagram", "Email"], max_share=60)


class FakeLLM:
    """Returns the given share lists in order, quoting correct ROI."""
    def __init__(self, df, *splits):
        self.stats = channel_stats(df, BRIEF["channels"], BRIEF["audience"], BRIEF["goal"])
        self.splits = list(splits)

    def bind_tools(self, tools):
        return SimpleNamespace(invoke=lambda p: SimpleNamespace(tool_calls=[]))

    def with_structured_output(self, schema):
        def invoke(prompt):
            split = self.splits.pop(0) if len(self.splits) > 1 else self.splits[0]
            return Plan(risks="r", lines=[dict(channel=c, share_percent=s, reason="x",
                        quoted_roi=self.stats[c]["roi"]) for c, s in zip(BRIEF["channels"], split)])
        return SimpleNamespace(invoke=invoke)


def start(tmp_path, *splits):
    make_data(tmp_path / "c.csv")
    df = pd.read_csv(tmp_path / "c.csv")
    graph = build_graph(FakeLLM(df, *splits), df, tmp_path / "h.db")
    config = {"configurable": {"thread_id": "1"}}
    graph.invoke({"brief": BRIEF}, config)
    return graph, config


def saved(tmp_path):
    with sqlite3.connect(tmp_path / "h.db") as con:
        return [r[0] for r in con.execute("SELECT status FROM plans")]


def test_brief_validation(tmp_path):
    make_data(tmp_path / "c.csv")
    df = pd.read_csv(tmp_path / "c.csv")
    assert check_brief(BRIEF, df) == []
    for bad in ({"max_share": 30}, {"max_share": 150}, {"channels": ["TV"]}, {"goal": "Fame"}, {"budget": "5"}):
        assert check_brief({**BRIEF, **bad}, df), bad


def test_amounts_add_up_exactly():
    assert sum(allocate(100, [33.33, 33.33, 33.34])) == 100
    assert sum(allocate(500001, [45, 35, 20])) == 500001


def test_every_channel_required():
    plan = {"lines": [dict(channel="Email", share_percent=100, quoted_roi=1, reason="x")]}
    errors = check_plan(plan, {**BRIEF, "max_share": 100}, {"Email": {"roi": 1}})
    assert any("Missing" in e for e in errors)


def test_tool_call_path(tmp_path):
    make_data(tmp_path / "c.csv")
    df = pd.read_csv(tmp_path / "c.csv")
    llm = FakeLLM(df, [50, 30, 20])
    call = {"args": {"match_audience": True, "match_goal": False}}
    llm.bind_tools = lambda tools: SimpleNamespace(invoke=lambda p: SimpleNamespace(tool_calls=[call]))
    graph = build_graph(llm, df, tmp_path / "h.db")
    config = {"configurable": {"thread_id": "tool"}}
    graph.invoke({"brief": BRIEF}, config)
    state = graph.get_state(config).values
    assert state["used_tool_call"]
    assert state["evidence"] == channel_stats(df, BRIEF["channels"], BRIEF["audience"])


def test_revise_then_approve(tmp_path):
    graph, config = start(tmp_path, [65, 25, 10], [55, 30, 15])
    assert graph.get_state(config).next == ("approval",)
    assert graph.get_state(config).values["attempts"] == 2
    graph.invoke(Command(resume={"approved": True}), config)
    assert saved(tmp_path) == ["approved"]


def test_feedback_then_reject(tmp_path):
    graph, config = start(tmp_path, [50, 30, 20])
    graph.invoke(Command(resume={"approved": False, "feedback": "more email"}), config)
    assert graph.get_state(config).next == ("approval",)
    graph.invoke(Command(resume={"approved": False}), config)
    assert saved(tmp_path) == ["superseded", "rejected"]


def test_gives_up_after_two_revisions(tmp_path):
    graph, config = start(tmp_path, [90, 5, 5])
    assert graph.get_state(config).values["attempts"] == 3
    assert saved(tmp_path) == ["failed checks"]
