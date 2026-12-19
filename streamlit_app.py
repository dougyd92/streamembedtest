"""Check whether a local embedding model runs inside a Streamlit Community Cloud app.

The model is downloaded and run inside the app, with no embedding API key.
The page reports download/load time, embedding speed, and memory use, then
runs a small search by meaning over a few sample chunks.
"""

import os
import time

import numpy as np
import psutil
import streamlit as st
from fastembed import TextEmbedding

MODELS = [
    "BAAI/bge-small-en-v1.5",  # 384 dims, ~67 MB
    "BAAI/bge-base-en-v1.5",   # 768 dims, ~210 MB
    "nomic-ai/nomic-embed-text-v1.5",  # 768 dims, ~520 MB
]

CHUNKS = [
    "A parking ticket may be contested within 21 days of issue by requesting a hearing with the Parking Clerk.",
    "Overnight parking on residential streets is prohibited from 2 a.m. to 6 a.m. between December 1 and March 31.",
    "The council approved the minutes of the previous meeting by a vote of 7 to 0.",
    "Dogs must be leashed in all city parks except the designated off-leash area at Fenwick Field.",
    "Any department seeking to acquire surveillance technology must submit an impact report to the council.",
    "Public comment is limited to three minutes per speaker unless the chair grants additional time.",
]

CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".model_cache")


def memory_mb() -> float:
    return psutil.Process().memory_info().rss / 1_000_000


@st.cache_resource(show_spinner=False)
def load_model(name: str):
    start = time.perf_counter()
    model = TextEmbedding(model_name=name, cache_dir=CACHE_DIR)
    return model, time.perf_counter() - start


@st.cache_data(show_spinner=False)
def embed_chunks(name: str, chunks: tuple[str, ...]):
    model, _ = load_model(name)
    start = time.perf_counter()
    vectors = np.array(list(model.passage_embed(list(chunks))))
    return vectors, time.perf_counter() - start


st.title("Local embedding check")
st.caption("Runs an embedding model inside this app, with no API call.")

name = st.selectbox("Model", MODELS)

before = memory_mb()
with st.spinner(f"Downloading and loading {name} (first run only)..."):
    model, load_seconds = load_model(name)
with st.spinner("Embedding sample chunks..."):
    vectors, embed_seconds = embed_chunks(name, tuple(CHUNKS))
after = memory_mb()

col1, col2, col3 = st.columns(3)
col1.metric("Load time (first run)", f"{load_seconds:.1f} s")
col2.metric(f"Embed {len(CHUNKS)} chunks", f"{embed_seconds:.2f} s")
col3.metric("Dimensions", vectors.shape[1])

col4, col5 = st.columns(2)
col4.metric("App memory now", f"{after:,.0f} MB")
col5.metric("Total machine memory", f"{psutil.virtual_memory().total / 1_000_000:,.0f} MB")

st.divider()
query = st.text_input("Ask a question", "How long do I have to fight a parking ticket?")
k = st.slider("k (results to show)", 1, len(CHUNKS), 3)

if query:
    start = time.perf_counter()
    q = np.array(list(model.query_embed(query)))[0]
    query_seconds = time.perf_counter() - start

    # Cosine similarity: normalize, then dot product
    scores = (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)) @ (q / np.linalg.norm(q))
    top = np.argsort(scores)[::-1][:k]

    st.caption(f"Query embedded in {query_seconds * 1000:.0f} ms")
    for i in top:
        st.write(f"**{scores[i]:.3f}**  {CHUNKS[i]}")
