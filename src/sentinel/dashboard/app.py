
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

st.subheader("Decision feed")
zone = st.selectbox("Zone", ["all", "approve", "investigate", "block"])
params = {"limit": 50} if zone == "all" else {"limit": 50, "zone": zone}
feed = pd.DataFrame(api_get("/decisions", **params))
feed["cc_num"] = feed["cc_num"].astype(str)
st.dataframe(feed, hide_index=True)
