import json

from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models import FakeListChatModel
from langgraph.checkpoint.memory import MemorySaver

from aicommon import load_and_chunk
from aicommon.vectorstore import get_qdrant_store
from app.graph import build_graph

ACCESS = json.load(open("data/access.json"))


def _g(responses):
    store = get_qdrant_store(DeterministicFakeEmbedding(size=32), "hr", docs=load_and_chunk("data/policies"))
    return build_graph(FakeListChatModel(responses=responses), store, ACCESS, k=10).compile(checkpointer=MemorySaver())


def test_employee_never_sees_manager_guide():
    g = _g(['{"yes": true}'] * 10 + ["answer"])
    out = g.invoke({"question": "merit increase budget percent", "role": "employee"},
                   {"configurable": {"thread_id": "1"}})
    assert all(d.metadata["source"] != "manager_compensation_guide.md" for d in out["docs"])


def test_personal_data_refused():
    out = _g([]).invoke({"question": "What is the salary of Anita?", "role": "manager"},
                        {"configurable": {"thread_id": "2"}})
    assert out["blocked"] and "personal information" in out["answer"]


class RuleLLM:
    """Answers by prompt type, so the test doesn't depend on how many chunks get graded."""
    def __init__(self):
        self.answers = iter(["24 days [leave_policy.md]", "10 days [leave_policy.md]"])

    def invoke(self, prompt):
        from langchain_core.messages import AIMessage
        if "Does this passage help" in prompt:
            return AIMessage('{"yes": true}')
        if "Rewrite the last question" in prompt:
            return AIMessage("How many earned leave days carry forward?")
        return AIMessage(next(self.answers))


def test_followup_uses_history():
    store = get_qdrant_store(DeterministicFakeEmbedding(size=32), "hr2", docs=load_and_chunk("data/policies"))
    g = build_graph(RuleLLM(), store, ACCESS, k=10).compile(checkpointer=MemorySaver())
    cfg = {"configurable": {"thread_id": "3"}}
    g.invoke({"question": "How much earned leave do I get?", "role": "employee"}, cfg)
    out = g.invoke({"question": "and how many carry forward?", "role": "employee"}, cfg)
    assert out["standalone"] == "How many earned leave days carry forward?" and "10 days" in out["answer"]
