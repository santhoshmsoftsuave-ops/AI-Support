"""
FastAPI backend for the RAG application.

Run with:
    uvicorn api:app --reload --port 8000
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from rag_app import (
    load_articles,
    E5Embedder, ChromaIndex, RAGApp, TableAwareChunker, build_index,
    BGEM3Embedder, AdvancedRAGApp, build_model2_components,
)

app = FastAPI(title="RAG API — Week 3")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Lazy singletons — models load on first use
# ---------------------------------------------------------------------------

_docs = None
_m1_app: Optional[RAGApp] = None
_m2_app: Optional[AdvancedRAGApp] = None


def get_docs():
    global _docs
    if _docs is None:
        _docs = load_articles("articles")
    return _docs


def get_m1_app() -> RAGApp:
    global _m1_app
    if _m1_app is None:
        print("[API] Initializing Model 1 …")
        docs = get_docs()
        embedder = E5Embedder()
        idx = ChromaIndex("table_aware_row_nl_512_50")
        if idx.count() == 0:
            idx = build_index(
                docs,
                TableAwareChunker(512, 50),
                embedder,
                "table_aware",
                "table_aware_row_nl_512_50",
            )
        _m1_app = RAGApp(idx, embedder)
        print("[API] Model 1 ready.")
    return _m1_app


def get_m2_app() -> AdvancedRAGApp:
    global _m2_app
    if _m2_app is None:
        print("[API] Initializing Model 2 …")
        docs = get_docs()
        embedder = BGEM3Embedder()
        idx, bm25 = build_model2_components(docs, embedder)
        _m2_app = AdvancedRAGApp(idx, embedder, bm25)
        print("[API] Model 2 ready.")
    return _m2_app


# ---------------------------------------------------------------------------
# In-memory session store
# ---------------------------------------------------------------------------

sessions: dict[str, dict] = {}


# ---------------------------------------------------------------------------
# Request / response schemas
# ---------------------------------------------------------------------------

class CreateSessionRequest(BaseModel):
    name: Optional[str] = None


class ChatRequest(BaseModel):
    session_id: str
    query: str
    model: int = 1                  # 1 or 2
    top_k: int = 5                  # 3 or 5
    filter: Optional[dict] = None   # e.g. {"product_area": "HR Policy"}


# ---------------------------------------------------------------------------
# Session endpoints
# ---------------------------------------------------------------------------

@app.get("/api/sessions")
def list_sessions():
    return sorted(sessions.values(), key=lambda s: s["created_at"], reverse=True)


@app.post("/api/sessions")
def create_session(req: CreateSessionRequest):
    sid = str(uuid.uuid4())
    sessions[sid] = {
        "id": sid,
        "name": req.name or "New Chat",
        "created_at": datetime.now().isoformat(),
        "messages": [],
    }
    return sessions[sid]


@app.delete("/api/sessions/{session_id}")
def delete_session(session_id: str):
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    del sessions[session_id]
    return {"ok": True}


@app.get("/api/sessions/{session_id}/messages")
def get_messages(session_id: str):
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    return sessions[session_id]["messages"]


# ---------------------------------------------------------------------------
# Chat endpoint
# ---------------------------------------------------------------------------

@app.post("/api/chat")
def chat(req: ChatRequest):
    if req.session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found")

    session = sessions[req.session_id]

    # Auto-name session from first message
    if not session["messages"]:
        session["name"] = req.query[:45] + ("…" if len(req.query) > 45 else "")

    # Store user message
    session["messages"].append({
        "id": str(uuid.uuid4()),
        "role": "user",
        "content": req.query,
        "timestamp": datetime.now().isoformat(),
    })

    # Load RAG app (lazy)
    try:
        rag = get_m1_app() if req.model == 1 else get_m2_app()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Model load failed: {e}")

    # Run pipeline
    try:
        result = rag.answer_or_refuse(
            req.query,
            top_k=req.top_k,
            metadata_filter=req.filter or None,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Pipeline error: {e}")

    assistant_msg = {
        "id": str(uuid.uuid4()),
        "role": "assistant",
        "content": result["answer"],
        "refused": result["refused"],
        "citations": result.get("citations", []),
        "retrieved_chunks": result.get("retrieved_chunks", []),
        "model": req.model,
        "top_k": req.top_k,
        "filter": req.filter,
        "timestamp": datetime.now().isoformat(),
    }
    session["messages"].append(assistant_msg)
    return assistant_msg


@app.get("/api/health")
def health():
    return {"status": "ok"}
