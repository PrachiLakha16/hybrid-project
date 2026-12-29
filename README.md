# Campaign Budget Planning Agent

A LangGraph agent that studies past campaigns, proposes a channel budget, checks it in Python,
revises it if needed and waits for human approval. The campaign data is **synthetic**.

## Run
    python -m venv .venv
    .venv\Scripts\activate        # Windows; use: source .venv/bin/activate on macOS/Linux
    pip install -r requirements.txt
    ollama pull llama3.2:3b
    streamlit run app.py
    python -m pytest              # no model needed

## Files
- `agent.py`: the graph, the plan checks and the run history
- `analytics.py`: Pandas figures the model is allowed to quote
- `make_data.py`: synthetic campaign history
- `app.py`: Streamlit screen

## Evaluate
    python evaluate.py    # 30 briefs, needs Ollama; writes eval_results.csv

Every step of a run is logged in the `events` table of `history.db`.
