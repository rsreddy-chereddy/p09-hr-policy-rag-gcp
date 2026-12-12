# P09 · HR Policy RAG Assistant on GCP (3 phases)

**Phase 1 – RAG development:** policies → Qdrant; LangGraph graph (contextualize follow-ups →
retrieve → grade → generate) with per-thread memory; debug in LangGraph Studio.
**Phase 2 – AI security:** input/output rails, refusals for personal data about colleagues,
role-based document access (employee/manager/hr), audit log, and an eval of quality + attacks.
**Phase 3 – deployment:** Cloud Run behind IAP (identity → role map), cleanup.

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

---
Part of a set of 13 GenAI end-to-end projects, written from Krish Naik Academy course outlines.
`libs/aicommon/` is the shared library (settings, LLM factory with `LLM_PROVIDER` = openai, vertex,
databricks or litellm, guardrails, hash-chained audit log, chunking, Qdrant helpers).

Run the offline tests (fake LLMs, in-memory stores): `make install && make test`
