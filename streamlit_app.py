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


def process_mb() -> float:
    """Memory held by this Python process (resident set size)."""
    return psutil.Process().memory_info().rss / 1_000_000


def read_bytes(path: str):
    try:
        with open(path) as f:
            value = f.read().strip()
    except OSError:
        return None
    if value == "max" or not value.isdigit():
        return None
    value = int(value)
    # cgroup v1 reports "no limit" as a huge number
    return None if value > 1 << 60 else value


def container_memory():
    """(used, limit) in MB for this container, from cgroup v2 or v1. None if unavailable."""
    for used_path, limit_path in [
        ("/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory.max"),
        ("/sys/fs/cgroup/memory/memory.usage_in_bytes", "/sys/fs/cgroup/memory/memory.limit_in_bytes"),
    ]:
        used = read_bytes(used_path)
        if used is not None:
            limit = read_bytes(limit_path)
            return used / 1_000_000, (limit / 1_000_000 if limit else None)
    return None, None


@st.cache_resource
def loaded_models() -> set:
    """Model names loaded in this process. Cached so it survives reruns and is shared across users."""
    return set()


LOADED = loaded_models()


@st.cache_resource(show_spinner=False)
def load_model(name: str):
    start = time.perf_counter()
    model = TextEmbedding(model_name=name, cache_dir=CACHE_DIR)
    LOADED.add(name)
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

with st.spinner(f"Downloading and loading {name} (first run only)..."):
    model, load_seconds = load_model(name)
with st.spinner("Embedding sample chunks..."):
    vectors, embed_seconds = embed_chunks(name, tuple(CHUNKS))

col1, col2, col3 = st.columns(3)
col1.metric("Load time (first run)", f"{load_seconds:.1f} s")
col2.metric(f"Embed {len(CHUNKS)} chunks", f"{embed_seconds:.2f} s")
col3.metric("Dimensions", vectors.shape[1])

used, limit = container_memory()
col4, col5, col6 = st.columns(3)
col4.metric("Python process", f"{process_mb():,.0f} MB")
col5.metric("Container in use", f"{used:,.0f} MB" if used is not None else "n/a")
col6.metric("Container limit", f"{limit:,.0f} MB" if limit else "not found")
if used is not None and limit:
    st.progress(min(used / limit, 1.0), text=f"{used / limit:.0%} of the container's memory limit")
st.caption(f"Models loaded in this app process: {len(LOADED)}. Each one stays in memory until the app restarts.")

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
