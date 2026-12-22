"""
Chat endpoints: direct RAG chat, plus the agent-routed "smart" endpoint that
dispatches to chat/summary/compare/etc based on the research agent's decision.
"""
from __future__ import annotations

import time
import uuid
from collections import defaultdict

from fastapi import APIRouter, HTTPException

from app.agents.research_agent import WorkflowType, decide
from app.core.config import get_settings
from app.core.logging_config import get_logger
from app.models.schemas import ChatRequest, ChatResponse
from app.services import paper_registry, rag_service

router = APIRouter(prefix="/api/chat", tags=["chat"])
logger = get_logger(__name__)
settings = get_settings()

# Lightweight multi-turn conversation memory keyed by conversation_id
_conversations: dict[str, list[tuple[str, str]]] = defaultdict(list)


def _format_history(conversation_id: str, max_turns: int = 4) -> str:
    turns = _conversations.get(conversation_id, [])[-max_turns:]
    return "\n".join(f"User: {q}\nAssistant: {a}" for q, a in turns)


@router.post("", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """Grounded Q&A over one or more papers (bypasses the agent — direct RAG call)."""
    _validate_papers(req.paper_ids)
    conv_id = req.conversation_id or str(uuid.uuid4())[:8]
    top_k = req.top_k or settings.TOP_K
    t0 = time.perf_counter()
    answer, sources = rag_service.answer_query(
        paper_ids=req.paper_ids,
        query=req.query,
        history=_format_history(conv_id),
        top_k=top_k,
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    _conversations[conv_id].append((req.query, answer))
    used = sorted({s.paper_id for s in sources})
    return ChatResponse(
        answer=answer,
        sources=sources,
        conversation_id=conv_id,
        used_papers=used,
        workflow="chat",
        retrieval_ms=elapsed_ms,
    )


@router.post("/agent", response_model=ChatResponse)
async def agent_chat(req: ChatRequest):
    """
    Natural-language entry point: the research agent decides whether this
    is a chat question, a summary request, a comparison, etc., and routes
    accordingly. The frontend chat box should call this endpoint.
    """
    conv_id = req.conversation_id or str(uuid.uuid4())[:8]
    decision = decide(req.query, req.paper_ids)
    logger.info("Agent routed query to %s (%s)", decision.workflow, decision.reasoning)
    top_k = req.top_k or settings.TOP_K
    t0 = time.perf_counter()

    if decision.workflow == WorkflowType.SUMMARY and decision.paper_ids:
        content, sources = rag_service.generate_summary(
            decision.paper_ids[0], decision.summary_type or "executive", top_k
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
        _conversations[conv_id].append((req.query, content))
        return ChatResponse(
            answer=content, sources=sources,
            conversation_id=conv_id,
            used_papers=decision.paper_ids,
            workflow=decision.workflow.value,
            retrieval_ms=elapsed_ms,
        )

    if decision.workflow == WorkflowType.COMPARE and decision.paper_ids:
        table, sources = rag_service.generate_comparison(decision.paper_ids, [
            "dataset", "architecture", "accuracy", "novelty", "limitations", "future_work"
        ], top_k_per_paper=max(2, top_k // max(1, len(decision.paper_ids))))
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
        _conversations[conv_id].append((req.query, table))
        return ChatResponse(
            answer=table, sources=sources,
            conversation_id=conv_id,
            used_papers=decision.paper_ids,
            workflow=decision.workflow.value,
            retrieval_ms=elapsed_ms,
        )

    # Default / fallback: grounded chat
    answer, sources = rag_service.answer_query(
        paper_ids=decision.paper_ids or req.paper_ids,
        query=req.query,
        history=_format_history(conv_id),
        top_k=top_k,
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    _conversations[conv_id].append((req.query, answer))
    used = sorted({s.paper_id for s in sources})
    return ChatResponse(
        answer=answer, sources=sources,
        conversation_id=conv_id,
        used_papers=used,
        workflow=decision.workflow.value,
        retrieval_ms=elapsed_ms,
    )


def _validate_papers(paper_ids: list[str]) -> None:
    for pid in paper_ids:
        if not paper_registry.get(pid):
            raise HTTPException(status_code=404, detail=f"Unknown paper_id: {pid}")
