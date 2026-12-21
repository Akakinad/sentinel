"""Sentinel analyst dashboard (Streamlit). It talks only to the API."""

import os
import uuid
from datetime import date, datetime

import altair as alt
import httpx
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
API_URL = os.environ.get("SENTINEL_API_URL", "http://127.0.0.1:8000")
# Sent with every API call; read from the environment (.env), never shown in the UI.
HEADERS = {"X-API-Key": os.environ.get("SENTINEL_API_KEY", "")}
CATEGORIES = [
    "entertainment",
    "food_dining",
    "gas_transport",
    "grocery_net",
    "grocery_pos",
    "health_fitness",
    "home",
    "kids_pets",
    "misc_net",
    "misc_pos",
    "personal_care",
    "shopping_net",
    "shopping_pos",
    "travel",
]

# Real customers from the data, so the API finds a purchase history.
SCENARIOS = {
    "Night purchase, misc_net (investigate)": {
        "cc_num": 374930071163758,
        "amt": 579.55,
        "category": "misc_net",
        "merchant": "fraud_Lehner, Mosciski and King",
        "city_pop": 31515,
        "lat": 42.2203,
        "long": -83.3583,
        "merch_lat": 41.572272,
        "merch_long": -83.620336,
        "when": datetime(2020, 7, 1, 1, 43, 17),
    },
    "Evening online shopping (approve)": {
        "cc_num": 2703186189652095,
        "amt": 390.0,
        "category": "shopping_net",
        "merchant": "fraud_Kilback LLC",
        "city_pop": 3495,
        "lat": 36.0788,
        "long": -81.1781,
        "merch_lat": 36.5,
        "merch_long": -81.6,
        "when": datetime(2020, 7, 2, 23, 14, 0),
    },
    "Large purchase the model approves (guardrail)": {
        "cc_num": 581686439828,
        "amt": 2451.48,
        "category": "misc_net",
        "merchant": "fraud_Kerluke, Kertzmann and Wiza",
        "city_pop": 5507,
        "lat": 41.5205,
        "long": -80.0573,
        "merch_lat": 41.86995,
        "merch_long": -80.963887,
        "when": datetime(2020, 7, 4, 8, 44, 7),
    },
}

st.set_page_config(page_title="Sentinel", layout="wide")
st.title("Sentinel")
st.caption("Real-time fraud scoring with an AI investigator")


def api_get(path: str, **params):
    """GET an API endpoint and return its JSON; raise if the call fails."""
    response = httpx.get(f"{API_URL}{path}", params=params, headers=HEADERS, timeout=10)
    response.raise_for_status()
    return response.json()


def api_post(path: str, payload: dict, timeout: float = 60):
    """POST JSON to an API endpoint; investigations can take several seconds."""
    response = httpx.post(f"{API_URL}{path}", json=payload, headers=HEADERS, timeout=timeout)
    response.raise_for_status()
    return response.json()


def show_report(report: dict) -> None:
    """Draw one agent report: used for live and stored reports alike."""
    st.markdown(
        f"**Agent report: {report['recommended_action']}** · confidence {report['confidence']}"
    )
    st.write(report["summary"])
    st.markdown("**Evidence**")
    for item in report["evidence"]:
        st.markdown(f"- *{item['source']}*: {item['finding']}")
    st.markdown("**Cited policies**")
    for policy in report["cited_policies"]:
        st.markdown(f"- **{policy['policy_id']}**: {policy['reason']}")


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

# --- Simulate a transaction ------------------------------------------------
st.subheader("Simulate a transaction")
scenario = SCENARIOS[st.selectbox("Scenario", list(SCENARIOS))]

with st.form("simulate"):
    c1, c2, c3, c4 = st.columns(4)
    amount = c1.number_input("Amount (USD)", min_value=0.01, value=scenario["amt"], step=10.0)
    category = c2.selectbox("Category", CATEGORIES, index=CATEGORIES.index(scenario["category"]))
    day = c3.date_input(
        "Date",
        value=scenario["when"].date(),
        min_value=date(2020, 7, 1),
        max_value=date(2020, 12, 31),
    )
    clock = c4.time_input("Time", value=scenario["when"].time(), step=60)
    submitted = st.form_submit_button("Score transaction")

if submitted:
    tx = {k: v for k, v in scenario.items() if k != "when"}
    tx.update(
        {
            "trans_num": f"sim-{uuid.uuid4().hex[:12]}",
            "amt": amount,
            "category": category,
            "trans_date_trans_time": datetime.combine(day, clock).isoformat(),
        }
    )

    with st.spinner("Scoring, and investigating if needed ..."):
        try:
            result = api_post("/score", tx)
        except httpx.HTTPError as error:
            st.error(f"Scoring failed: {error}")
            st.stop()

    zone_box = {"approve": st.success, "investigate": st.warning, "block": st.error}
    message = f"Score {result['score']:.4f} · zone: {result['zone'].upper()}"
    if result.get("rule"):
        message += f" · raised by rule: {result['rule']}"
    zone_box[result["zone"]](message)

    explanation = result.get("explanation")
    if explanation:
        st.caption(
            "Why this score: the strongest pushes on the model's score (+ toward fraud, - away)"
        )
        pushes = pd.DataFrame(explanation["top"])
        pushes["value"] = pushes["value"].map(lambda v: round(v, 2) if isinstance(v, float) else v)
        # Keep the strongest-first order, and colour by direction: red toward fraud.
        chart = (
            alt.Chart(pushes)
            .mark_bar()
            .encode(
                x=alt.X("feature:N", sort=None, title=None),
                y=alt.Y("shap:Q", title="push on the score"),
                color=alt.condition("datum.shap > 0", alt.value("#e45756"), alt.value("#4c78a8")),
            )
        )
        st.altair_chart(chart)
        st.dataframe(pushes.set_index("feature"))

    with st.expander("Features used by the model"):
        st.json(result["features"])

    report = result.get("report")
    if report:
        show_report(report)
    elif result.get("investigation_error"):
        st.warning(
            f"The AI investigation failed ({result['investigation_error']}); the score above still stands."
        )

# --- Investigation reports -------------------------------------------------
st.subheader("Investigation reports")
cases = api_get("/decisions", zone="investigate", limit=500)
if not cases:
    st.info("No investigate cases yet.")
else:
    labels = {
        case[
            "trans_num"
        ]: f"{case['trans_date_trans_time']} · ${case['amt']:,.2f} · score {case['score']:.3f}"
        for case in cases
    }
    # Open on the newest investigated case, so a report shows first.
    first_report = next((i for i, case in enumerate(cases) if case.get("investigated")), 0)
    chosen = st.selectbox("Case", list(labels), index=first_report, format_func=labels.get)
    try:
        show_report(api_get(f"/reports/{chosen}"))
    except httpx.HTTPStatusError as error:
        if error.response.status_code == 404:
            st.info("Not investigated yet. Run `uv run python scripts/investigate_pending.py`.")
        else:
            st.error(f"Could not load the report: {error}")
