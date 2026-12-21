# Sentinel

[![CI](https://github.com/Akakinad/sentinel/actions/workflows/ci.yml/badge.svg)](https://github.com/Akakinad/sentinel/actions/workflows/ci.yml)

Real-time fraud risk scoring with an AI investigator agent.

https://github.com/user-attachments/assets/298af40d-e1d5-4c43-9a2e-1ef41f857ddf

**In the demo:** a $2,451 purchase that the model scores as safe (0.0073). A large-amount guardrail sends it to investigation anyway, SHAP shows what drove the score, and an LLM agent recommends a HOLD, citing the bank policies that apply.

## How it works

```mermaid
flowchart LR
    T[Transaction] --> API[FastAPI /score]
    API --> M[LightGBM model + SHAP]
    M --> Z{Zone}
    G[Guardrail: large amount] --> Z
    Z -- below 0.023 --> A[Approve]
    Z -- 0.719 and above --> B[Block]
    Z -- in between, or guardrail --> I[AI investigator]
    I --> P1[Policies decided by code: POL-001 to 009]
    I --> P2[Policy search, RAG: POL-010 to 012]
    I --> R[Report: recommendation, evidence, cited policies]
```

- **Scoring:** a LightGBM model scores every transaction in milliseconds and explains each score with SHAP.
- **Routing:** clear cases are approved or blocked automatically. Only the uncertain middle (about 0.6% of traffic) goes to the AI investigator.
- **Guardrails:** simple rules catch what the model misses, such as a large amount the model considers safe.
- **Investigation:** policies with clear conditions are checked by code and given to the agent. The agent searches only for procedural guidance, so it can't miss or invent a rule.

## Architecture

![Sentinel architecture](docs/architecture.svg)

## Results

| Area | Result |
|---|---|
| Fraud model (LightGBM) | test PR-AUC **0.914** (validation 0.925), unseen months Apr–Jun 2020 |
| At a fixed review budget (top 0.98% of traffic) | recall **0.937**, precision 0.539 |
| PyTorch MLP challenger (tuned) | test PR-AUC 0.887, recall 0.911 at the same budget, so LightGBM stays champion |
| AI investigator evals | **1.0 on every metric**, gold set (15 cases × 3 runs) and held-out set (25 cases × 3 runs) |
| Retrieval experiment | hybrid search (BM25 + RRF) found 151 of 192 needed policies vs 163 for dense search, so it was rejected |
| Drift | December alarm (PSI 0.905) traced to holiday shopping: 0.003 against December 2019 |
| Tests | 100 locally; CI runs all but the 3 PyTorch tests on every push (PyTorch stays out of CI to keep it fast) |

## Design decisions

- **Time-based split, not random.** Fraud patterns change over time. Training on 2019 and testing on later months measures what production would see; a random split would leak the future into training.
- **PR-AUC, not accuracy.** Fraud is rare, so a model that approves everything looks "accurate". PR-AUC and recall at a fixed review budget measure what matters.
- **LightGBM over a neural network.** A tuned PyTorch MLP was trained as a challenger and lost on the same test months. Trees also score a transaction in microseconds.
- **Three zones instead of one threshold.** Clear cases are approved or blocked automatically, so the AI investigator only sees the uncertain middle.
- **Guardrails for what the model can't know.** No fraud in training was as large as some real purchases, so the model can't judge them. A rule sends those amounts to investigation.
- **Two-channel policy context.** Policies with clear conditions are checked in code and handed to the agent; it only searches for procedural guidance. Its citations are then aligned with the code's checks, so it can't miss or invent a rule.
- **Measured, not assumed.** Every agent version gets a fingerprint, and eval results are tied to it. Ideas that didn't help (hybrid search, an extra policy guardrail costing 241 reviews to catch 1 of 5 missed frauds) were rejected on data.
- **Secure by default.** API key on every endpoint except `/health`, failing closed if no key is set; services bound to localhost; secrets only in a git-ignored `.env`; the dashboard gets only the key it needs.

## Run it locally

You need [uv](https://docs.astral.sh/uv/), Docker (Docker Desktop or Colima), a Kaggle account with an API token, and an OpenAI API key.

```bash
git clone https://github.com/Akakinad/sentinel.git
cd sentinel
uv sync
cp .env.example .env
```

Fill in `.env`: your `OPENAI_API_KEY`, and a `SENTINEL_API_KEY` of your choice (any long random string).

Build the data, the model and the policy index once:

```bash
uv run python scripts/download_data.py       # Sparkov data from Kaggle
uv run python scripts/build_history_db.py    # transaction history before the replay period
uv run python scripts/train_model.py         # LightGBM, logged to MLflow
uv run python scripts/build_policy_index.py  # vector index of the policy manual
```

Score some live traffic and let the agent investigate a few cases:

```bash
uv run python scripts/replay.py --limit 2000
uv run python scripts/investigate_pending.py --limit 3
```

Start the API and the dashboard:

```bash
docker compose up --build
```

Dashboard: http://localhost:8501 · API docs: http://localhost:8000/docs

Run the tests with `uv run pytest` (add `--group compare` to include the PyTorch tests).

## Next steps

- **Serve the model from the registry.** The API loads the champion from a file; loading `@champion` from the MLflow registry would make promotion a one-line change.
- **Live deployment.** API and dashboard in one container on a small paid host, with an OpenAI spending cap and a rate limit on live investigations.
- **Stronger auth.** Per-user accounts (OAuth) instead of one shared API key.
- **CI for the neural model.** A separate job with CPU-only PyTorch, run only when the comparison code changes.
- **Latency monitoring.** Track p50/p95 scoring latency alongside the drift report.
