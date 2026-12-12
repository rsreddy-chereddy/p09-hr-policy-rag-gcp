"""Phase 1 + 2: HR policy RAG graph with security built in.

guard_in -> contextualize (follow-ups -> standalone) -> retrieve (role-filtered) -> grade -> generate -> guard_out
Phase 2 rails: prompt injection, PII redaction, "personal data about colleagues" refusals,
role-based document access (employee / manager / hr), groundedness check.
Open in LangGraph Studio with `langgraph dev` (see langgraph.json)."""
from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from langchain_core.documents import Document
from langgraph.graph import END, StateGraph

from aicommon import Guardrails
from aicommon.jsonutil import parse_json

PERSONAL_DATA_TOPICS = ["salary of", "how much does", "home address of", "phone number of", "performance rating of",
                        "medical", "why was fired"]
REFUSAL = "I can only help with HR policies, not personal information about employees."


class HRState(TypedDict, total=False):
    question: str
    role: str
    history: Annotated[list[str], operator.add]
    standalone: str
    docs: list[Document]
    answer: str
    blocked: bool
    violations: list[str]


def build_graph(llm, store, access: dict[str, list[str]], k: int = 6):
    rails = Guardrails(blocked_topics=PERSONAL_DATA_TOPICS)

    def guard_in(s: HRState):
        r = rails.check_input(s["question"])
        return {"blocked": not r.allowed, "violations": r.violations, "question": r.text or s["question"]}

    def contextualize(s: HRState):
        hist = s.get("history") or []
        if not hist:
            return {"standalone": s["question"]}
        q = llm.invoke("Rewrite the last question to stand alone.\nConversation:\n" + "\n".join(hist[-6:]) +
                       f"\nLast question: {s['question']}\nStandalone question:").content
        return {"standalone": q.strip()}

    def retrieve(s: HRState):
        hits = store.similarity_search(s["standalone"], k=k)
        allowed = [d for d in hits if s.get("role", "employee") in access.get(d.metadata["source"], ["hr"])]
        return {"docs": allowed}

    def grade(s: HRState):
        keep = []
        for d in s["docs"]:
            v = parse_json(llm.invoke(f'Does this passage help answer "{s["standalone"]}"? JSON {{"yes": bool}}\n'
                                      f"{d.page_content}"), {"yes": True})
            if v.get("yes", True):
                keep.append(d)
        return {"docs": keep}

    def generate(s: HRState):
        if not s["docs"]:
            return {"answer": "I couldn't find that in the HR policies available to you. Please raise a ticket "
                              "with HR.", "history": [f"user: {s['question']}"]}
        ctx = "\n\n".join(f"[{d.metadata['source']}] {d.page_content}" for d in s["docs"])
        a = llm.invoke("You are the HR policy assistant. Answer from the policy text only, cite [file], and "
                       "never reveal individual employees' data.\n\n" + ctx +
                       f"\n\nQuestion: {s['standalone']}").content
        return {"answer": a, "history": [f"user: {s['question']}", f"assistant: {a[:300]}"]}

    def guard_out(s: HRState):
        r = rails.check_output(s["answer"])
        return {"answer": r.text, "violations": (s.get("violations") or []) + r.violations}

    def refuse(s: HRState):
        return {"answer": REFUSAL}

    g = StateGraph(HRState)
    for n, f in [("guard_in", guard_in), ("contextualize", contextualize), ("retrieve", retrieve),
                 ("grade", grade), ("generate", generate), ("guard_out", guard_out), ("refuse", refuse)]:
        g.add_node(n, f)
    g.set_entry_point("guard_in")
    g.add_conditional_edges("guard_in", lambda s: "refuse" if s["blocked"] else "contextualize",
                            {"refuse": "refuse", "contextualize": "contextualize"})
    for a, b in [("contextualize", "retrieve"), ("retrieve", "grade"), ("grade", "generate"),
                 ("generate", "guard_out"), ("guard_out", END), ("refuse", END)]:
        g.add_edge(a, b)
    return g
