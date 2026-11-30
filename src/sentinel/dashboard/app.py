"""Sentinel analyst dashboard (Streamlit). It talks only to the API."""

import os

import httpx
import pandas as pd
import streamlit as st

API_URL = os.environ.get("SENTINEL_API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Sentinel", layout="wide")
st.title("Sentinel")
st.caption("Real-time fraud scoring with an AI investigator")


def api_get(path: str, **params):
    """GET an API endpoint and return its JSON; raise if the call fails."""
    response = httpx.get(f"{API_URL}{path}", params=params, timeout=10)
    response.raise_for_status()
    return response.json()


try:
    health = api_get("/health")
except httpx.HTTPError as error:
    st.error(f"API not reachable at {API_URL}: {error}")
    st.stop()

st.success(
    f"API healthy · model {health['model_trees']} trees · "
    f"investigate from {health['thresholds']['investigate']:.3f} · "
    f"block from {health['thresholds']['block']:.3f}"
)

# --- KPI tiles -------------------------------------------------------------
stats = api_get("/stats")
counts = stats["counts"]

col1, col2, col3, col4 = st.columns(4)
col1.metric("Scored", f"{stats['total']:,}")
col2.metric("Approved", f"{counts['approve']:,}")
col3.metric("Investigated (AI)", f"{counts['investigate']:,}")
col4.metric("Blocked", f"{counts['block']:,}")
st.caption(f"{stats['llm_share']:.1%} of scored traffic reached the AI investigator.")

# --- Decision feed ---------------------------------------------------------
st.subheader("Decision feed")
zone = st.selectbox("Zone", ["all", "approve", "investigate", "block"])
params = {"limit": 50} if zone == "all" else {"limit": 50, "zone": zone}
feed = pd.DataFrame(api_get("/decisions", **params))
feed["cc_num"] = feed["cc_num"].astype(str)
st.dataframe(feed, hide_index=True)
