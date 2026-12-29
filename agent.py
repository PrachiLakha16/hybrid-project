"""LangGraph: validate -> analyse -> plan -> check -> (revise) -> approval -> save."""
import json
import sqlite3
import uuid
from typing import TypedDict

from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from pydantic import BaseModel

from analytics import channel_stats

MAX_AUTO_REVISIONS = 2
MAX_HUMAN_ROUNDS = 2


class Line(BaseModel):
    channel: str
    share_percent: float
    quoted_roi: float
    reason: str


class Plan(BaseModel):
    lines: list[Line]
    risks: str


class State(TypedDict, total=False):
    brief: dict
    evidence: dict
    plan: dict
    errors: list
    attempts: int
    human_rounds: int
    feedback: str
    status: str
    used_tool_call: bool
    run_id: str


def check_brief(b, df):
    missing = [k for k in ("product", "goal", "audience", "budget", "days", "channels", "max_share") if k not in b]
    if missing:
        return [f"Missing fields: {', '.join(missing)}."]
    errors = []
    if not isinstance(b["product"], str) or not b["product"].strip():
        errors.append("Enter a product.")
    for key in ("budget", "days"):
        if not isinstance(b[key], int) or b[key] <= 0:
            errors.append(f"{key} must be a positive whole number.")
    for key in ("goal", "audience"):
        if b[key] not in set(df[key]):
            errors.append(f"Unknown {key}: {b[key]}.")
    channels, cap = b["channels"], b["max_share"]
    if not isinstance(channels, list) or not channels:
        return errors + ["Choose at least one channel."]
    unknown = [c for c in channels if c not in set(df.channel)]
    if unknown or len(channels) != len(set(channels)):
        errors.append(f"Channels are unknown or repeated: {channels}.")
    if not isinstance(cap, (int, float)) or not 0 < cap <= 100:
        errors.append("Maximum share must be above 0 and at most 100.")
    elif cap * len(channels) < 100:
        errors.append(f"Impossible limit: {len(channels)} channels at {cap}% cannot reach 100%.")
    return errors


def allocate(budget, shares):
    """Whole-rupee amounts that add up exactly to the budget (largest remainder)."""
    raw = [budget * s / sum(shares) for s in shares]
    amounts = [int(x) for x in raw]
    order = sorted(range(len(raw)), key=lambda i: raw[i] - amounts[i], reverse=True)
    for i in order[: budget - sum(amounts)]:
        amounts[i] += 1
    return amounts


def check_plan(plan, brief, evidence):
    errors = []
    names = [line["channel"] for line in plan["lines"]]
    if len(names) != len(set(names)):
        errors.append("A channel appears twice.")
    missing = [c for c in brief["channels"] if c not in names]
    if missing:
        errors.append(f"Include every selected channel, using 0% if needed. Missing: {', '.join(missing)}.")
    total = sum(line["share_percent"] for line in plan["lines"])
    if abs(total - 100) > 0.01:
        errors.append(f"Shares add to {total:g}%, not 100%. Change them by {100 - total:+g} points in total.")
    for line in plan["lines"]:
        name, share = line["channel"], line["share_percent"]
        if name not in brief["channels"]:
            errors.append(f"{name} is not an allowed channel.")
            continue
        if share < 0:
            errors.append(f"{name} has a negative share.")
        if share > brief["max_share"] + 0.01:
            errors.append(f"{name} is {share:g}%, above the {brief['max_share']}% limit.")
        if any(word in line["reason"].lower() for word in ("industry", "benchmark")):
            errors.append(f"{name}: remove industry claims and use only the data given.")
        roi = evidence[name].get("roi")
        if roi is None:
            if share > 0:
                errors.append(f"{name} has no past data, so give it 0%.")
        elif abs(line["quoted_roi"] - roi) > 0.01:
            errors.append(f"{name} ROI was quoted as {line['quoted_roi']}, data says {roi}.")
    return errors


def build_graph(llm, df, db_path="history.db"):
    def log(run_id, event, detail=None):
        con = sqlite3.connect(db_path)
        with con:
            con.execute("CREATE TABLE IF NOT EXISTS events (at TEXT DEFAULT CURRENT_TIMESTAMP, "
                        "run_id TEXT, event TEXT, detail TEXT)")
            con.execute("INSERT INTO events (run_id, event, detail) VALUES (?,?,?)",
                        (run_id, event, json.dumps(detail)))
        con.close()

    def validate(state):
        errors = check_brief(state["brief"], df)
        run_id = str(uuid.uuid4())
        log(run_id, "brief", {"brief": state["brief"], "errors": errors})
        return {"run_id": run_id, "errors": errors, "attempts": 0, "human_rounds": 0,
                "status": "invalid brief" if errors else "running"}

    def analyse(state):
        b = state["brief"]

        @tool
        def past_performance(match_audience: bool, match_goal: bool) -> str:
            """Past channel results, optionally filtered to this brief's audience and goal."""
            return json.dumps(channel_stats(df, b["channels"],
                                            b["audience"] if match_audience else None,
                                            b["goal"] if match_goal else None))

        reply = llm.bind_tools([past_performance]).invoke(
            f"Call past_performance to study campaigns for audience {b['audience']} and goal {b['goal']}.")
        evidence, used = None, False
        if reply.tool_calls:
            try:
                evidence = json.loads(past_performance.invoke(reply.tool_calls[0]["args"]))
                used = True
            except Exception:  # bad arguments from the model
                pass
        if evidence is None:  # small local models sometimes skip the tool
            evidence = channel_stats(df, b["channels"], b["audience"], b["goal"])
        log(state["run_id"], "analysis", {"used_tool_call": used, "evidence": evidence})
        return {"evidence": evidence, "used_tool_call": used}

    def plan(state):
        b = state["brief"]
        prompt = (
            "You plan marketing budgets. Give each allowed channel a share_percent. Shares total 100 and "
            f"none exceeds {b['max_share']}. Copy quoted_roi exactly from the data (use 0 if there is none). "
            "Explain each choice briefly and list risks. Use only the data given; never mention industry averages or benchmarks.\n"
            f"Brief: {json.dumps(b)}\nData: {json.dumps(state['evidence'])}\n")
        usable = [c for c in b["channels"] if "roi" in state["evidence"][c]]
        low = max(0, 100 - (len(usable) - 1) * b["max_share"])
        prompt += (f"Include every one of these channels once: {b['channels']}. Each channel with data "
                   f"must get between {low:g} and {min(b['max_share'], 100):g} percent.\n")
        if state.get("plan"):
            prompt += f"Previous plan: {json.dumps(state['plan'])}\n"
        if state.get("errors"):
            prompt += f"Fix these errors: {state['errors']}\n"
        if state.get("feedback"):
            prompt += f"Reviewer feedback: {state['feedback']}\n"
        try:
            return {"plan": llm.with_structured_output(Plan).invoke(prompt).model_dump()}
        except Exception as exc:
            return {"plan": {}, "errors": [f"Model output was not a valid plan: {type(exc).__name__}"]}

    def check(state):
        if state["plan"]:
            errors = check_plan(state["plan"], state["brief"], state["evidence"])
        else:
            errors = state["errors"]
        attempt = state["attempts"] + 1
        log(state["run_id"], "check", {"attempt": attempt, "plan": state["plan"], "errors": errors})
        return {"errors": errors, "attempts": attempt}

    def after_check(state):
        if not state["errors"]:
            return "approval"
        return "plan" if state["attempts"] <= MAX_AUTO_REVISIONS else "save"

    def approval(state):
        answer = interrupt({"plan": state["plan"]})
        log(state["run_id"], "human", answer)
        if answer["approved"]:
            return {"status": "approved"}
        rounds = state["human_rounds"]
        if answer.get("feedback") and rounds < MAX_HUMAN_ROUNDS:
            return {"status": "revising", "feedback": answer["feedback"],
                    "human_rounds": rounds + 1, "attempts": 0}
        return {"status": "rejected"}

    def save(state):
        status = state["status"] if state["status"] in ("approved", "rejected") else "failed checks"
        record(state, status)
        log(state["run_id"], "outcome", status)
        return {"status": status}

    def record(state, status):
        con = sqlite3.connect(db_path)
        with con:
            con.execute("CREATE TABLE IF NOT EXISTS plans (at TEXT DEFAULT CURRENT_TIMESTAMP, "
                        "status TEXT, brief TEXT, plan TEXT, errors TEXT)")
            con.execute("INSERT INTO plans (status, brief, plan, errors) VALUES (?,?,?,?)",
                        (status, json.dumps(state["brief"]), json.dumps(state.get("plan")),
                         json.dumps(state.get("errors"))))
        con.close()

    def after_approval(state):
        if state["status"] == "revising":
            record(state, "superseded")
            return "plan"
        return "save"

    g = StateGraph(State)
    for name, node in [("validate", validate), ("analyse", analyse), ("plan", plan),
                       ("check", check), ("approval", approval), ("save", save)]:
        g.add_node(name, node)
    g.add_edge(START, "validate")
    g.add_conditional_edges("validate", lambda s: END if s["errors"] else "analyse", ["analyse", END])
    g.add_edge("analyse", "plan")
    g.add_edge("plan", "check")
    g.add_conditional_edges("check", after_check, ["approval", "plan", "save"])
    g.add_conditional_edges("approval", after_approval, ["plan", "save"])
    g.add_edge("save", END)
    return g.compile(checkpointer=MemorySaver())
