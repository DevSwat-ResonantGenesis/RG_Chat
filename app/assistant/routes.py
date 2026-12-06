"""HTTP endpoints for the assistant: text chat (SSE + JSON) and live voice."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import httpx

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
    # Messages relayed by a Claude Code session (RG MCP tool rg_ask) are labeled, and can never confirm an action.
    from_claude = request.headers.get("x-rg-source") == "claude-code"
    if from_claude:
        message = f"[From Claude Code on the user's computer] {message}"
    chat = await _chat_for(session, user_id, org_id, body.chat_id,
                           "Claude Code" if from_claude else (message or "Image"), body.agent_hash)
    chat_id = str(chat.id)
    history = await _history(session, chat_id)
    session.add(ResonantChatMessage(chat_id=chat.id, role="user", content=message or "(image)", hash=_hash(message),
                                    agent_hash=body.agent_hash))
    await session.commit()
    keys = await _keys(user_id)
    autonomy = await tools.load_autonomy(user_id)
    ctx = tools.ToolContext(autonomy=autonomy, user_id=user_id, org_id=org_id, chat_id=chat_id, role=role,
                            last_user_text="" if from_claude else message, source="claude-code" if from_claude else "user",
                            tavily_key=(keys or {}).get("tavily"))
    return ctx, chat_id, message, history, keys


async def _finish(session: AsyncSession, ctx: tools.ToolContext, chat_id: str, message: str, reply: str,
                  provider: str, model: str) -> str:
    msg = ResonantChatMessage(chat_id=uuid.UUID(chat_id), role="assistant", content=reply or "(no reply)",
                              ai_provider=(provider or "assistant")[:50], hash=_hash(reply),
                              meta_data={k: v for k, v in {"model": model, "actions": ctx.actions, "media": ctx.media}.items() if v})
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
                    "model": model, "chat_id": chat_id, "actions": ctx.actions, "media": ctx.media})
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


# ── providers & models (live, only what this user can actually use) ──────────────────────────────

_PROVIDERS = {
    # id: (display name, base url, auth style)
    "openai": ("OpenAI", "https://api.openai.com/v1", "bearer"),
    "anthropic": ("Claude", "https://api.anthropic.com/v1", "anthropic"),
    "google": ("Gemini", "https://generativelanguage.googleapis.com/v1beta", "google"),
    "groq": ("Groq", "https://api.groq.com/openai/v1", "bearer"),
    "deepseek": ("DeepSeek", "https://api.deepseek.com/v1", "bearer"),
    "mistral": ("Mistral", "https://api.mistral.ai/v1", "bearer"),
    "together": ("Together AI", "https://api.together.xyz/v1", "bearer"),
    "fireworks": ("Fireworks AI", "https://api.fireworks.ai/inference/v1", "bearer"),
    "openrouter": ("OpenRouter", "https://openrouter.ai/api/v1", "bearer"),
    "xai": ("xAI Grok", "https://api.x.ai/v1", "bearer"),
}
_NOT_CHAT = re.compile(r"realtime|audio|tts|transcribe|whisper|image|dall-e|embedding|moderation|search|"
                       r"computer-use|codex|translate|instruct|babbage|davinci|-\d{4}-\d{2}-\d{2}$|guard|vision-preview", re.I)
_model_cache: Dict[str, Tuple[float, List[str]]] = {}


async def _live_models(provider: str, key: str) -> List[str]:
    cache_key = f"{provider}:{hashlib.sha256(key.encode()).hexdigest()[:12]}"
    hit = _model_cache.get(cache_key)
    if hit and time.time() - hit[0] < 3600:
        return hit[1]
    name, base, auth = _PROVIDERS[provider]
    headers, params = {}, {}
    if auth == "bearer":
        headers["Authorization"] = f"Bearer {key}"
    elif auth == "anthropic":
        headers.update({"x-api-key": key, "anthropic-version": "2023-06-01"})
    else:
        params["key"] = key
    try:
        async with httpx.AsyncClient(timeout=10) as c:
            r = await c.get(f"{base}/models", headers=headers, params=params)
        data = r.json() if r.status_code == 200 else {}
    except Exception:
        data = {}
    items = data.get("data") or data.get("models") or []
    ids = []
    for m in items:
        mid = (m.get("id") or m.get("name") or "").replace("models/", "")
        if provider == "google" and "generateContent" not in (m.get("supportedGenerationMethods") or []):
            continue
        if mid and not _NOT_CHAT.search(mid):
            ids.append(mid)
    if provider == "openai":
        ids = [i for i in ids if re.match(r"(gpt-[45]|o[1-9])", i)]
    ids = sorted(set(ids), key=lambda x: (not x.startswith(("gpt-5", "claude", "gemini-2.5", "gemini-3")), x), reverse=False)
    _model_cache[cache_key] = (time.time(), ids)
    return ids


@router.get("/providers")
async def providers(request: Request):
    """Providers this user can use right now (platform-paid with credits, or their own keys), with live model lists."""
    user_id, _, _ = _identity(request)
    keys = (await _keys(user_id)) or {}
    default_model = os.getenv("DEFAULT_MODEL", "gpt-5.4-mini")
    out = []
    for pid, (name, _, _) in _PROVIDERS.items():
        user_key = keys.get(pid) or (keys.get("gemini") if pid == "google" else None)
        platform_key = os.getenv(f"{pid.upper()}_API_KEY") if pid != "google" else (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"))
        key = user_key or platform_key
        if not key:
            continue
        models = await _live_models(pid, key)
        if not models:
            continue
        model = default_model if default_model in models else models[0]
        out.append({"id": pid, "name": name, "model": model, "models": models, "available": True,
                    "has_user_key": bool(user_key), "uses_credits": not user_key, "status": "online"})
    return {"providers": out, "default": out[0]["id"] if out else None}


@router.get("/media-models")
async def media_models(request: Request):
    _identity(request)
    return tools.MEDIA_MODELS


class Regenerate(BaseModel):
    chat_id: str
    kind: str
    prompt: str
    model: str


_KIND_TOOL = {"image": "create_image", "video": "create_video", "music": "create_music", "speech": "create_speech"}


@router.post("/media/regenerate")
async def media_regenerate(body: Regenerate, request: Request, session: AsyncSession = Depends(get_session)):
    """Make the same prompt again with another model; the result is saved to the chat as a new message."""
    user_id, org_id, role = _identity(request)
    if body.kind not in _KIND_TOOL or body.model not in {m["id"] for m in tools.MEDIA_MODELS.get(body.kind, [])}:
        raise HTTPException(status_code=422, detail="Unknown media kind or model")
    chat = await _chat_for(session, user_id, org_id, body.chat_id, body.prompt)
    if str(chat.id) != body.chat_id:
        raise HTTPException(status_code=404, detail="Chat not found")
    ctx = tools.ToolContext(user_id=user_id, org_id=org_id, chat_id=body.chat_id, role=role)
    args = {"text": body.prompt} if body.kind == "speech" else {"prompt": body.prompt}
    args["model"] = body.model
    result = await tools.execute(_KIND_TOOL[body.kind], args, ctx)
    if not ctx.media:
        raise HTTPException(status_code=502, detail=result[:300])
    item = ctx.media[-1]
    label = next((m["label"] for m in tools.MEDIA_MODELS[body.kind] if m["id"] == body.model), body.model)
    content = (f"![{body.prompt[:80]}]({item['url']})" if body.kind == "image" else f"[{body.kind} ({label})]({item['url']})") + \
              f"\n\n_{label}_"
    msg = ResonantChatMessage(chat_id=chat.id, role="assistant", content=content, ai_provider="media",
                              meta_data={"media": ctx.media})
    session.add(msg)
    await session.commit()
    await session.refresh(msg)
    return {"message_id": str(msg.id), "content": content, "media": ctx.media}


@router.get("/media/{media_id}")
async def media(media_id: str, request: Request, session: AsyncSession = Depends(get_session)):
    """Generated media, for its owner only."""
    from fastapi.responses import Response
    from ..models import ChatMedia
    user_id, _, _ = _identity(request)
    try:
        row = (await session.execute(select(ChatMedia).where(ChatMedia.id == uuid.UUID(media_id),
                                                             ChatMedia.user_id == uuid.UUID(user_id)))).scalar_one_or_none()
    except ValueError:
        row = None
    if not row:
        raise HTTPException(status_code=404, detail="Not found")
    return Response(content=row.data, media_type=row.mime, headers={"Cache-Control": "private, max-age=86400"})


class Autonomy(BaseModel):
    autonomy: Dict[str, bool]


@router.get("/settings/autonomy")
async def get_autonomy(request: Request):
    user_id, _, _ = _identity(request)
    return {"autonomy": await tools.load_autonomy(user_id), "keys": tools.AUTONOMY_KEYS, "always_asks": ["deleting"]}


@router.put("/settings/autonomy")
async def put_autonomy(body: Autonomy, request: Request, session: AsyncSession = Depends(get_session)):
    """What the assistant may do without asking. Deleting always asks; payments aren't available to it at all."""
    from ..models import AssistantSettings
    user_id, _, role = _identity(request)
    if request.headers.get("x-rg-source") == "claude-code":
        raise HTTPException(status_code=403, detail="Only you can change the assistant's permissions")
    clean = {k: bool(v) for k, v in body.autonomy.items() if k in tools.AUTONOMY_KEYS}
    row = await session.get(AssistantSettings, uuid.UUID(user_id))
    if row:
        row.autonomy = clean
    else:
        session.add(AssistantSettings(user_id=uuid.UUID(user_id), autonomy=clean))
    await session.commit()
    return {"autonomy": clean}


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
    ctx = tools.ToolContext(user_id=user_id, org_id=org_id, chat_id=str(chat.id), role=role,
                            autonomy=await tools.load_autonomy(user_id))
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
