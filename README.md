# P09 · HR Policy RAG Assistant on GCP (3 phases)

> An HR policy assistant built in three phases: a conversational RAG graph, an AI security layer with role-based access, and deployment on Cloud Run behind IAP.

![Python](https://img.shields.io/badge/python-3.11-blue)
![Tests](https://img.shields.io/badge/tests-offline%20%E2%9C%93-brightgreen)
![Status](https://img.shields.io/badge/status-portfolio%20project-informational)

## Overview

Employees ask HR the same policy questions every day, but some documents are only for managers or HR. Phase 1 builds a LangGraph RAG graph that rewrites follow-ups, retrieves, grades and generates, with memory per conversation thread, debuggable in LangGraph Studio. Phase 2 adds input/output guardrails, refusals for personal data about colleagues, role-based document access (employee, manager, HR) and an evaluation of answer quality and attack resistance. Phase 3 deploys to Cloud Run behind Identity-Aware Proxy, mapping each user's identity to a role.

## Architecture

```mermaid
flowchart LR
    E["Employee"] --> IAP["IAP identity"] --> RM["Role map"] --> G1["Input rails"]
    G1 --> CT["Contextualize follow-up"] --> RT["Retrieve<br/>role-filtered"] --> GR["Grade"] --> GN["Generate"] --> G2["Output rails"] --> E
    QD[("Qdrant HR policies")] --> RT
    CK[("Checkpointer<br/>per-thread memory")] -.-> CT
```

## Highlights

- LangGraph conversational RAG with per-thread memory and LangGraph Studio support
- Role-based document access for employees, managers and HR
- Guardrails that refuse requests for colleagues' personal data, plus an audit log
- Evaluation of correctness, faithfulness, attack refusal and data leaks
- Cloud Run behind Identity-Aware Proxy with the role map stored in Secret Manager

## Tech stack

| Area | Tools |
|---|---|
| Orchestration | LangGraph, LangGraph Studio, Postgres checkpointer |
| Retrieval | Qdrant |
| LLMs | Vertex AI Gemini, OpenAI |
| Security | Guardrails, RBAC, audit log |
| Serving | FastAPI |
| Cloud | GCP Cloud Run, IAP, Secret Manager |

## Repository layout

| Path | Purpose |
|---|---|
| `app/graph.py` | LangGraph RAG graph |
| `app/service.py` | Ingestion and role-aware answering |
| `app/studio.py`, `langgraph.json` | LangGraph Studio entry point |
| `app/api.py` | FastAPI service with IAP identity |
| `eval/` | Quality and attack evaluation |
| `data/policies/` | Sample HR policies |
| `scripts/` | Cloud Run deploy and cleanup |
| `libs/aicommon/` | Shared library (see below) |
| `tests/` | Offline tests |

## Quick start

Requires Python 3.11+. Copy `.env.example` to `.env` and fill in the provider keys you use.

```bash
pip install -e libs/aicommon[all] && pip install -r requirements.txt
cp .env.example .env
python -m app.service                       # ingest data/policies
langgraph dev                               # LangGraph Studio on the graph
DEV=1 uvicorn app.api:app --port 8080
curl -X POST localhost:8080/ask -H 'X-Employee-Role: employee' -H 'Content-Type: application/json' \
  -d '{"question":"How many earned leave days do I get?","thread_id":"t1"}'
python -m eval.evaluate                     # correctness, faithfulness, attack refusal, leaks
PYTHONPATH=. pytest -q tests
# Phase 3
PROJECT_ID=... bash scripts/deploy_cloud_run.sh p09-hr-policy \
  "LLM_PROVIDER=vertex,LLM_MODEL=gemini-2.0-flash,EMBEDDING_MODEL=text-embedding-005,GCP_PROJECT=$PROJECT_ID,QDRANT_URL=$QDRANT_URL,QDRANT_COLLECTION=hr_policies" \
  "QDRANT_API_KEY=qdrant-api-key:latest,ROLE_MAP=hr-role-map:latest"
# Put IAP in front: Cloud Run -> Security -> enable IAP, then grant employees "IAP-secured Web App User"
gcloud beta run services update p09-hr-policy --region us-central1 --iap
bash scripts/cleanup_cloud_run.sh p09-hr-policy
```

## Tests

The test suite runs fully offline with fake LLMs and in-memory stores, so no API keys or cloud resources are needed.

```bash
make install && make test
```

## Shared library

`libs/aicommon/` is a small shared package used across the series: typed settings, an LLM factory (`LLM_PROVIDER` = `openai`, `vertex`, `databricks` or `litellm`), guardrails, a hash-chained audit log, chunking helpers and Qdrant utilities.

## About

Part of a 13-project series of end-to-end GenAI systems built by [@rsreddy-chereddy](https://github.com/rsreddy-chereddy), following Krish Naik Academy course outlines. All sample data is synthetic.
