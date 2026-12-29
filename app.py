import os
import uuid

import pandas as pd
import streamlit as st
from langchain_ollama import ChatOllama
from langgraph.types import Command

from agent import allocate, build_graph
from make_data import AUDIENCES, BASE_ROI, GOALS, make_data

st.set_page_config(page_title="Campaign Budget Planner", layout="wide")
st.title("Campaign Budget Planner")
st.caption("Past results are synthetic sample data. Past ROI does not guarantee future returns.")

if not os.path.exists("campaigns.csv"):
    make_data()
if "graph" not in st.session_state:
    llm = ChatOllama(model=os.getenv("OLLAMA_MODEL", "llama3.2:3b"), temperature=0)
    st.session_state.graph = build_graph(llm, pd.read_csv("campaigns.csv"))
graph = st.session_state.graph

with st.form("brief"):
    product = st.text_input("Product", "Fitness app")
    goal = st.selectbox("Goal", GOALS)
    audience = st.selectbox("Audience", AUDIENCES)
    budget = st.number_input("Budget (₹)", value=500000, step=10000)
    days = st.number_input("Duration (days)", value=30)
    channels = st.multiselect("Channels", list(BASE_ROI), ["Google Ads", "Instagram", "Email"])
    max_share = st.slider("Maximum share per channel (%)", 10, 100, 60)
    submitted = st.form_submit_button("Create plan")


def run(payload):
    try:
        with st.spinner("Working..."):
            graph.invoke(payload, st.session_state.config)
    except Exception as exc:
        st.error(f"Could not run the model. Is Ollama running? ({type(exc).__name__}: {exc})")
        st.stop()


if submitted:
    st.session_state.config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    run({"brief": dict(product=product, goal=goal, audience=audience, budget=budget, days=days,
                       channels=channels, max_share=max_share)})

if "config" not in st.session_state:
    st.stop()

snapshot = graph.get_state(st.session_state.config)
state = snapshot.values
if state.get("plan"):
    lines, budget = state["plan"]["lines"], state["brief"]["budget"]
    # Exact rupee amounts only for a plan that passed every check
    amounts = allocate(budget, [l["share_percent"] for l in lines]) if not state.get("errors") else [None] * len(lines)
    rows = [{"Channel": l["channel"], "Share %": l["share_percent"],
             "Budget ₹": amount,
             "Past ROI": state["evidence"].get(l["channel"], {}).get("roi"),
             "Past campaigns": state["evidence"].get(l["channel"], {}).get("campaigns"),
             "Note": state["evidence"].get(l["channel"], {}).get("warning", ""),
             "Reason": l["reason"]} for l, amount in zip(lines, amounts)]
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.write("**Risks:**", state["plan"]["risks"])
for error in state.get("errors", []):
    st.error(error)

if "approval" in snapshot.next:
    st.success(f"All checks passed (attempt {state['attempts']}).")
    feedback = st.text_input("Feedback, if rejecting")
    left, right = st.columns(2)
    if left.button("Approve"):
        run(Command(resume={"approved": True}))
        st.rerun()
    if right.button("Reject"):
        run(Command(resume={"approved": False, "feedback": feedback}))
        st.rerun()
else:
    st.info(f"Status: {state.get('status')}")
