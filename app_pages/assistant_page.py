import json
import os

import pandas as pd
import streamlit as st

from app_pages.ui import page_header, service_or_stop
from studentrisk.assistant import HELP_TEXT, Assistant, claude_available
from studentrisk.assistant_checks import run_checks

# Credentials: Streamlit secrets (cloud) or a local .env file; never hard-coded.
try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass
try:
    for _k in ("ANTHROPIC_API_KEY", "ASSISTANT_MODEL"):
        if _k in st.secrets and not os.getenv(_k):
            os.environ[_k] = str(st.secrets[_k])
except Exception:  # no secrets file configured
    pass

svc = service_or_stop()
page_header("🤖 Smart Data Mining Assistant",
            "Ask about the dataset, risk patterns, models, clusters or predictions. Answers are computed from the project's "
            "real data and models at question time - every answer shows the tools and numbers it used.")


@st.cache_resource
def get_assistant(use_claude: bool):
    return Assistant(svc, use_claude=use_claude)


with st.sidebar:
    st.subheader("Assistant engine")
    has_key = claude_available()
    use_claude = st.toggle("Use Claude (LLM) to interpret questions", value=has_key, disabled=not has_key,
                           help="Needs ANTHROPIC_API_KEY in the environment or Streamlit secrets. Claude can only answer "
                                "through the same project tools; without a key the deterministic grounded engine is used.")
    if not has_key:
        st.caption("No API key configured → grounded engine (deterministic intent router over the same tools).")
    if st.button("Clear chat"):
        st.session_state.pop("chat", None)

assistant = get_assistant(use_claude)
engine = assistant.claude.name if assistant.claude else assistant.grounded.name
st.caption(f"Engine: **{engine}**")

chat_tab, verify_tab = st.tabs(["💬 Chat", "✅ Verify answers against ground truth"])

with chat_tab:
    st.session_state.setdefault("chat", [])
    examples = ["How many students are in the dataset and how many are high risk?",
                "What is the average final grade by study time?",
                "Which model performed best?",
                "How many students with past failures are high risk?",
                "Describe the student clusters",
                "What would the model predict for a student with failures 2 and higher no?"]
    st.markdown("**Try:**")
    cols = st.columns(3)
    clicked = None
    for i, q in enumerate(examples):
        if cols[i % 3].button(q, key=f"ex{i}", width="stretch"):
            clicked = q

    for turn in st.session_state.chat:
        with st.chat_message(turn["role"]):
            st.markdown(turn["text"])
            if turn.get("table") is not None:
                st.dataframe(pd.DataFrame(turn["table"]), hide_index=True, width="stretch")
            if turn.get("calls"):
                with st.expander(f"Evidence: {len(turn['calls'])} tool call(s)"):
                    for c in turn["calls"]:
                        st.markdown(f"`{c['tool']}({json.dumps(c['args'], default=str)})`")
                        st.json(c["result"], expanded=False)

    q = st.chat_input("Ask a question about the students, models or groups ...") or clicked
    if q:
        st.session_state.chat.append({"role": "user", "text": q})
        with st.spinner("Computing from project data ..."):
            ans = assistant.ask(q)
        st.session_state.chat.append({"role": "assistant", "text": ans.text,
                                      "table": None if ans.table is None else ans.table.to_dict(orient="records"),
                                      "calls": ans.tool_calls})
        st.rerun()
    if not st.session_state.chat:
        st.info(HELP_TEXT)

with verify_tab:
    st.markdown("Runs fixed test questions through the assistant and checks that the numbers in each answer equal values "
                "**recomputed independently** from the raw CSV files and the saved training artifacts.")
    if st.button("Run verification", type="primary"):
        with st.spinner("Asking the assistant and recomputing ground truth ..."):
            res = run_checks(assistant)
        ok = res.found_in_answer.mean()
        (st.success if ok == 1 else st.warning)(f"{res.found_in_answer.sum()} / {len(res)} facts verified "
                                                f"across {res.question.nunique()} questions.")
        st.dataframe(res, hide_index=True, width="stretch")
