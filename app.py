import os
import requests
import streamlit as st

BACKEND_URL = os.environ.get("BACKEND_URL", "http://localhost:8000/ask")

MODES = {
    "No RAG (Vanilla LLM)": "none",
    "Keyword Search": "keyword",
    "Semantic Search": "semantic",
    "Hybrid Search": "hybrid",
}

st.set_page_config(page_title="CampusHelp AI", page_icon="🎓")
st.title("🎓 CampusHelp AI")
st.write(
    "Ask questions about the NITK Academic & Hostel Rulebook. "
    "With RAG on, answers come only from the handbook and cite the chunks they used. "
    "Switch the search mode to compare a plain LLM with Keyword, Semantic and Hybrid retrieval."
)

mode_label = st.radio("Search Mode", list(MODES.keys()), index=3, horizontal=True)
compare = st.checkbox("Also show the No RAG answer side by side")
query = st.text_input("Your question", placeholder="e.g. What is the hostel curfew time?")
ask_clicked = st.button("Ask", type="primary")


def call_backend(question, mode):
    resp = requests.post(BACKEND_URL, json={"query": question, "search_mode": mode}, timeout=180)
    if resp.status_code != 200:
        raise RuntimeError(f"{resp.status_code}: {resp.json().get('detail', resp.text)}")
    return resp.json()


def show_result(title, data):
    st.subheader(title)
    st.markdown(data["answer"])
    with st.expander("View Retrieved Sources"):
        if not data["sources"]:
            st.write("No sources: this mode sends the question straight to the LLM.")
        for src in data["sources"]:
            st.markdown(f"**{src['id']}** (score {src['score']})")
            st.text(src["text"])


if ask_clicked:
    if not query.strip():
        st.warning("Please type a question first.")
    else:
        mode = MODES[mode_label]
        try:
            if compare and mode != "none":
                left, right = st.columns(2)
                with st.spinner("Asking both..."):
                    vanilla = call_backend(query, "none")
                    rag = call_backend(query, mode)
                with left:
                    show_result("No RAG (Vanilla LLM)", vanilla)
                with right:
                    show_result(mode_label, rag)
            else:
                with st.spinner("Thinking..."):
                    data = call_backend(query, mode)
                show_result(mode_label, data)
        except requests.exceptions.ConnectionError:
            st.error("Cannot reach the backend. Start it with: uvicorn backend:app --reload")
        except Exception as exc:
            st.error(f"Backend error: {exc}")
