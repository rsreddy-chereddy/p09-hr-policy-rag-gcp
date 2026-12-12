"""Phase 3 API. Role comes from IAP identity + ROLE_MAP in production (X-Employee-Role only when DEV=1)."""
from __future__ import annotations

import json
import os

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from aicommon import AuditLogger, get_settings

from .service import compiled_graph

app = FastAPI(title="HR Policy Assistant")
audit = AuditLogger(get_settings().audit_log_path)


class Q(BaseModel):
    question: str = Field(min_length=2, max_length=2000)
    thread_id: str


def resolve_role(email: str | None, dev_role: str | None) -> tuple[str, str]:
    if os.getenv("DEV") == "1":
        return email or "dev@corp.com", dev_role or "employee"
    if not email:
        raise HTTPException(401, "no identity (deploy behind IAP)")
    email = email.split(":")[-1]
    roles = json.loads(os.getenv("ROLE_MAP", "{}"))
    return email, roles.get(email, "employee")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask(q: Q, x_goog_authenticated_user_email: str | None = Header(default=None),
        x_employee_role: str | None = Header(default=None)):
    email, role = resolve_role(x_goog_authenticated_user_email, x_employee_role)
    cfg = {"configurable": {"thread_id": f"{email}:{q.thread_id}"}}   # threads can't be shared across users
    out = compiled_graph().invoke({"question": q.question, "role": role}, cfg)
    sources = sorted({d.metadata["source"] for d in out.get("docs", [])}) if not out.get("blocked") else []
    audit.log(email, "hr_ask", ",".join(sources), "blocked" if out.get("blocked") else "answered",
              {"role": role, "violations": out.get("violations", [])})
    return {"answer": out["answer"], "sources": sources, "blocked": bool(out.get("blocked"))}
