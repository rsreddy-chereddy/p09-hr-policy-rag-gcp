"""Wires the graph to real components; also used by LangGraph Studio and the eval scripts."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from langgraph.checkpoint.memory import MemorySaver

from aicommon import get_chat_model, get_embeddings, get_settings, load_and_chunk
from aicommon.vectorstore import get_qdrant_store

from .graph import build_graph

ROOT = Path(__file__).parent.parent


def ingest(store=None):
    s = get_settings()
    docs = load_and_chunk(ROOT / "data" / "policies")
    return get_qdrant_store(get_embeddings(), s.qdrant_collection, url=s.qdrant_url,
                            api_key=s.qdrant_api_key, docs=docs)


@lru_cache
def compiled_graph():
    s = get_settings()
    store = get_qdrant_store(get_embeddings(), s.qdrant_collection, url=s.qdrant_url, api_key=s.qdrant_api_key)
    access = json.loads((ROOT / "data" / "access.json").read_text())
    # MemorySaver keeps per-thread history in process; use langgraph-checkpoint-postgres (Cloud SQL) in prod
    return build_graph(get_chat_model(), store, access).compile(checkpointer=MemorySaver())


if __name__ == "__main__":
    ingest()
    print("ingested HR policies")
