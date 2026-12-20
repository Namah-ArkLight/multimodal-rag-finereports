"""Streamlit front end for the FastAPI service.

    streamlit run app/streamlit_app.py   # expects the API at MMRAG_API_URL (default http://localhost:8000)
"""

from __future__ import annotations

import os

import httpx
import streamlit as st

API = os.environ.get("MMRAG_API_URL", "http://localhost:8000")

st.set_page_config(page_title="Financial report Q&A", layout="wide")
st.title("Ask your annual reports")
st.caption("Pages are retrieved as images with ColQwen2 and answered by Qwen2.5-VL, so tables and charts count.")

with st.sidebar:
    st.subheader("Index a report")
    up = st.file_uploader("PDF", type=["pdf"])
    if up is not None and st.button("Ingest"):
        with st.spinner("Rendering and embedding pages..."):
            r = httpx.post(f"{API}/ingest", files={"file": (up.name, up.getvalue(), "application/pdf")}, timeout=None)
        st.success(r.json()) if r.status_code == 200 else st.error(r.text)
    try:
        st.json(httpx.get(f"{API}/health", timeout=10).json())
    except httpx.HTTPError as e:
        st.error(f"API not reachable at {API}: {e}")
    baseline = st.toggle("Text-only baseline", value=False, help="BM25 over extracted text, for comparison")

question = st.text_input("Question", placeholder="What was revenue from operations in FY24, in Rs crore?")
if question:
    with st.spinner("Thinking..."):
        r = httpx.post(f"{API}/query", json={"question": question, "text_baseline": baseline}, timeout=None)
    if r.status_code != 200:
        st.error(r.text)
    else:
        ans = r.json()
        st.markdown(f"### {ans['answer']}")
        cols = st.columns(4)
        cols[0].metric("Confidence", f"{ans.get('confidence', 0):.2f}")
        cols[1].metric("Supported", {True: "yes", False: "no", None: "n/a"}[ans.get("supported")])
        cols[2].metric("Query rewrites", max(0, len(ans.get("queries_tried", [])) - 1))
        cols[3].metric("Latency", f"{ans['timings_ms'].get('total', 0) / 1000:.2f} s")
        if len(ans.get("queries_tried", [])) > 1:
            st.write("Queries tried:", ans["queries_tried"])
        st.subheader("Sources")
        cites = ans.get("citations", [])
        for col, c in zip(st.columns(max(1, len(cites))), cites):
            col.caption(f"{c['doc_id']} · page {c['page']} · score {c['score']}")
            col.image(f"{API}/pages/{c['doc_id']}/{c['page']}")
