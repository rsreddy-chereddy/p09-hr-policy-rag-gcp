"""Entry point for LangGraph Studio (`langgraph dev`). Studio manages its own checkpointer."""
import json
from pathlib import Path

from aicommon import get_chat_model, get_embeddings, get_settings
from aicommon.vectorstore import get_qdrant_store

from .graph import build_graph

_s = get_settings()
_access = json.loads((Path(__file__).parent.parent / "data" / "access.json").read_text())
graph = build_graph(get_chat_model(),
                    get_qdrant_store(get_embeddings(), _s.qdrant_collection, url=_s.qdrant_url,
                                     api_key=_s.qdrant_api_key),
                    _access).compile()
