"""Runs 30 briefs through the real model. Usage: python evaluate.py"""
import os
import random

import pandas as pd
from langchain_ollama import ChatOllama

from agent import build_graph
from make_data import AUDIENCES, BASE_ROI, GOALS, make_data


def make_briefs(n=30, seed=1):
    rng, briefs = random.Random(seed), []
    for i in range(n):
        channels = rng.sample(list(BASE_ROI), rng.randint(2, 4))
        cap = rng.choice([c for c in (40, 55, 60, 70) if c * len(channels) >= 100])
        briefs.append(dict(product=f"Product {i + 1}", goal=rng.choice(GOALS), audience=rng.choice(AUDIENCES),
                           budget=rng.randrange(100000, 1000001, 25000), days=rng.randint(7, 60),
                           channels=channels, max_share=cap))
    return briefs


def evaluate(llm, df, db_path="eval_history.db", briefs=None):
    graph, rows = build_graph(llm, df, db_path), []
    for i, brief in enumerate(briefs or make_briefs(), 1):
        config = {"configurable": {"thread_id": f"eval-{i}"}}
        row = dict(brief=i, first_pass=False, final_pass=False, attempts=0, tool_call=False,
                   roi_match_first=None, errors="")
        try:
            first = None
            for update in graph.stream({"brief": brief}, config, stream_mode="updates"):
                if "check" in update and first is None:
                    first = update["check"]["errors"]
            state = graph.get_state(config)
            passed = "approval" in state.next
            values = state.values
            row.update(final_pass=passed, first_pass=passed and values["attempts"] == 1,
                       attempts=values["attempts"], tool_call=values["used_tool_call"],
                       errors="; ".join(values.get("errors", [])))
            if first is not None and not any("not a valid plan" in e for e in first):
                row["roi_match_first"] = not any("ROI was quoted" in e for e in first)
        except Exception as exc:
            row["errors"] = f"crashed: {type(exc).__name__}: {exc}"
        rows.append(row)
        print(f"{i}: {'pass' if row['final_pass'] else 'FAIL'} {row['errors']}")
    return pd.DataFrame(rows)


if __name__ == "__main__":
    if not os.path.exists("campaigns.csv"):
        make_data()
    result = evaluate(ChatOllama(model=os.getenv("OLLAMA_MODEL", "llama3.2:3b"), temperature=0),
                      pd.read_csv("campaigns.csv"))
    result.to_csv("eval_results.csv", index=False)
    n, matched = len(result), result.roi_match_first.dropna()
    fixed = int(result.final_pass.sum() - result.first_pass.sum())
    print(f"\nValid on first attempt: {result.first_pass.sum()}/{n}")
    print(f"Valid after revisions:  {result.final_pass.sum()}/{n}")
    print(f"Failed first attempts fixed: {fixed}/{n - result.first_pass.sum()}")
    print(f"ROI quoted correctly (first attempt): {int(matched.sum())}/{len(matched)}")
    print(f"Model made the tool call: {result.tool_call.sum()}/{n}")
