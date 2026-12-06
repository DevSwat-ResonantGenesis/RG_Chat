"""HTTP endpoints for the assistant: text chat (SSE + JSON) and live voice."""
from __future__ import annotations

import hashlib
import json
import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ..db import get_session
from ..models import ResonantChat, ResonantChatMessage
from ..routers.chat_models import MessageData, ResonantChatResponse, SendMessageRequest
from ..services import chat_billing
from ..services.user_api_keys import user_api_key_service
from . import loop, tools, voice

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/resonant-chat", tags=["assistant"])
HISTORY_MESSAGES = 20


def _identity(request: Request) -> Tuple[str, str, str]:
    user_id = request.headers.get("x-user-id")
    if not user_id:
        raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        uuid.UUID(user_id)
    except ValueError:
        raise HTTPException(status_code=401, detail="Invalid user")
    return user_id, request.headers.get("x-org-id") or user_id, request.headers.get("x-user-role") or "user"


async def _chat_for(session: AsyncSession, user_id: str, org_id: str, chat_id: Optional[str], title: str,
                    agent_hash: Optional[str] = None) -> ResonantChat:
    """The caller's own chat, or a new one. Someone else's chat id is treated as not found."""
    if chat_id:
        try:
            row = (await session.execute(select(ResonantChat).where(
                ResonantChat.id == uuid.UUID(chat_id), ResonantChat.user_id == uuid.UUID(user_id)))).scalar_one_or_none()
        except ValueError:
            row = None
        if row:
            return row
    chat = ResonantChat(user_id=user_id, org_id=org_id, title=(title[:50] + ("…" if len(title) > 50 else "")) or "New chat",
                        status="active", agent_hash=agent_hash)
    session.add(chat)
    await session.commit()
    await session.refresh(chat)
    return chat


async def _history(session: AsyncSession, chat_id: str) -> List[Dict[str, str]]:
    rows = (await session.execute(select(ResonantChatMessage).where(ResonantChatMessage.chat_id == uuid.UUID(chat_id))
                                  .order_by(ResonantChatMessage.created_at.desc()).limit(HISTORY_MESSAGES))).scalars().all()
    return [{"role": m.role, "content": m.content} for m in reversed(rows)
            if m.role in ("user", "assistant") and (m.content or "").strip()]


async def _keys(user_id: str) -> Optional[Dict[str, str]]:
    try:
        raw = await user_api_key_service.get_user_api_keys(user_id)
        return user_api_key_service.format_keys_for_router(raw) if raw else None
    except Exception as e:
        logger.warning("BYOK key lookup failed for %s: %s", user_id[:8], type(e).__name__)
        return None


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:32]


def _sse(data: Dict[str, Any]) -> str:
    return f"data: {json.dumps(data, default=str)}\n\n"


async def _prepare(body: SendMessageRequest, request: Request, session: AsyncSession):
    user_id, org_id, role = _identity(request)
    message = (body.message or "").strip()
    if not message and not body.images:
        raise HTTPException(status_code=422, detail="Empty message")
    chat = await _chat_for(session, user_id, org_id, body.chat_id, message or "Image", body.agent_hash)
    chat_id = str(chat.id)
    history = await _history(session, chat_id)
    session.add(ResonantChatMessage(chat_id=chat.id, role="user", content=message or "(image)", hash=_hash(message),
                                    agent_hash=body.agent_hash))
    await session.commit()
    keys = await _keys(user_id)
    ctx = tools.ToolContext(user_id=user_id, org_id=org_id, chat_id=chat_id, role=role, last_user_text=message,
                            tavily_key=(keys or {}).get("tavily"))
    return ctx, chat_id, message, history, keys


async def _finish(session: AsyncSession, ctx: tools.ToolContext, chat_id: str, message: str, reply: str,
                  provider: str, model: str) -> str:
    msg = ResonantChatMessage(chat_id=uuid.UUID(chat_id), role="assistant", content=reply or "(no reply)",
                              ai_provider=(provider or "assistant")[:50], hash=_hash(reply),
                              meta_data={"model": model, "actions": ctx.actions} if (model or ctx.actions) else {})
    session.add(msg)
    await session.commit()
    await session.refresh(msg)
    return str(msg.id)


@router.post("/message/stream")
async def message_stream(body: SendMessageRequest, request: Request, background: BackgroundTasks,
                         session: AsyncSession = Depends(get_session)):
    ctx, chat_id, message, history, keys = await _prepare(body, request, session)

    async def events():
        yield _sse({"event": "start", "chat_id": chat_id, "streaming": True})
        reply, provider, model = "", "", ""
        async for ev in loop.run(message, history, ctx, provider=body.preferred_provider, model=body.preferred_model,
                                 user_keys=keys, memory_scope=(body.memory_scope or "all"), tz=body.client_timezone,
                                 images=body.images):
            if ev["type"] == "chunk":
                reply += ev["content"]
                yield _sse({"event": "chunk", "content": ev["content"]})
            elif ev["type"] == "tool":
                yield _sse({"event": "step", "step": ev["name"], "status": ev["status"],
                            "message": f"{ev['name'].replace('_', ' ')}…" if ev["status"] == "running" else ""})
            elif ev["type"] == "ui":
                yield _sse({"event": "ui_action", "action": ev["action"]})
            elif ev["type"] == "error":
                yield _sse({"event": "error", "error": ev["error"]})
                return
            elif ev["type"] == "done":
                reply, provider, model = ev["content"], ev["provider"], ev["model"]
        message_id = await _finish(session, ctx, chat_id, message, reply, provider, model)
        yield _sse({"event": "done", "content": reply, "message_id": message_id, "provider": provider or "assistant",
                    "model": model, "chat_id": chat_id, "actions": ctx.actions})
        await tools.ingest(ctx, message, "user")
        await tools.ingest(ctx, reply, "assistant")

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@router.post("/message", response_model=ResonantChatResponse)
async def message(body: SendMessageRequest, request: Request, background: BackgroundTasks,
                  session: AsyncSession = Depends(get_session)):
    ctx, chat_id, text, history, keys = await _prepare(body, request, session)
    reply, provider, model = "", "", ""
    async for ev in loop.run(text, history, ctx, provider=body.preferred_provider, model=body.preferred_model,
                             user_keys=keys, memory_scope=(body.memory_scope or "all"), tz=body.client_timezone,
                             images=body.images):
        if ev["type"] == "error":
            raise HTTPException(status_code=502, detail=ev["error"])
        if ev["type"] == "done":
            reply, provider, model = ev["content"], ev["provider"], ev["model"]
    message_id = await _finish(session, ctx, chat_id, text, reply, provider, model)
    background.add_task(tools.ingest, ctx, text, "user")
    background.add_task(tools.ingest, ctx, reply, "assistant")
    return ResonantChatResponse(
        message=MessageData(id=message_id, role="assistant", content=reply, timestamp=datetime.now(timezone.utc).isoformat()),
        aiProvider=provider or "assistant", llmProvider=provider or None, chatId=chat_id, memoryUpdated=True)


# ── live voice ───────────────────────────────────────────────────────────────────────────────────

class VoiceConnect(BaseModel):
    sdp: str
    chat_id: Optional[str] = None
    memory_scope: Optional[str] = None
    client_timezone: Optional[str] = None


@router.post("/voice/connect")
async def voice_connect(body: VoiceConnect, request: Request, session: AsyncSession = Depends(get_session)):
    user_id, org_id, role = _identity(request)
    if not body.sdp.startswith("v=0"):
        raise HTTPException(status_code=422, detail="Invalid offer")
    chat = await _chat_for(session, user_id, org_id, body.chat_id, "Voice conversation")
    history = await _history(session, str(chat.id))
    headers = {k.lower(): v for k, v in request.headers.items()}
    ctx = tools.ToolContext(user_id=user_id, org_id=org_id, chat_id=str(chat.id), role=role)
    try:
        out = await voice.connect(sdp=body.sdp, ctx=ctx, privileged=chat_billing._privileged(headers), history=history,
                                  memory_scope=body.memory_scope or "all", tz=body.client_timezone)
    except voice.VoiceError as e:
        return JSONResponse(status_code=e.status, content={"error": e.detail})
    return {**out, "chat_id": str(chat.id)}


class VoiceHangup(BaseModel):
    call_id: str


@router.post("/voice/hangup")
async def voice_hangup(body: VoiceHangup, request: Request):
    user_id, _, _ = _identity(request)
    return {"ended": await voice.hangup(body.call_id, user_id)}
