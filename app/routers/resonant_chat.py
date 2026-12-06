"""
Resonant Chat Router - Full Pipeline
Ported from old backend: ResonantGraphAIV0.1/backend/fastapi_app/routers/resonant_chat.py

This router implements the complete Resonant Chat flow:
1. Authentication & Context
2. Resonance Hashing
3. Memory Extraction (RAG + Hash Sphere)
4. Context Building
5. LLM Provider Routing
6. Response Storage
7. Background Tasks
8. Response Enhancement
"""
from __future__ import annotations

import logging
import json
from typing import Any, Dict, List
from uuid import UUID
import re

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy import select
from sqlalchemy.orm.attributes import flag_modified
from sqlalchemy.ext.asyncio import AsyncSession

# Import crypto identity helper
try:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))
    from shared.crypto_identity import get_crypto_identity
    CRYPTO_IDENTITY_AVAILABLE = True
except ImportError:
    CRYPTO_IDENTITY_AVAILABLE = False

from ..db import get_session
from ..models import ResonantChat, ResonantChatMessage
from ..services.resonance_hashing import ResonanceHasher
from ..services.pmi_layer import pmi_manager
# Autonomous Services
# DSID-P Integration (HSU-Spec Layer 1-2)
from ..services.dsid_integration import create_message_dsid
# Web Search & Image Generation (optional - requires rebuild)
try:
    from ..services.web_search import web_search, WebSearchResult
    WEB_SEARCH_AVAILABLE = True
except ImportError:
    web_search = None
    WebSearchResult = None
    WEB_SEARCH_AVAILABLE = False
    
try:
    from ..services.image_generation import image_generation, GeneratedImage
    IMAGE_GENERATION_AVAILABLE = True
except ImportError:
    image_generation = None
    GeneratedImage = None
    IMAGE_GENERATION_AVAILABLE = False
# Plan Limits Enforcement (GTM Critical)
# Layer 9: Output Correction (Hash Sphere Architecture)
# Enhanced Metrics Calculation (NLP + Semantic Analysis)
# Tools System (Neural Tool Classification)
# Extracted modules (Phase A decomposition)
from ..infrastructure.service_client import service_client
from ..services import chat_billing
from .chat_models import (
    SaveAgenticRequest, CreateChatRequest, CreateChatResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/resonant-chat", tags=["resonant-chat"])

# ============================================
# ARCHITECT SESSION TRACKER (survives page refresh)
# ============================================
# In-memory store for active/completed architect sessions.
# Key: chat_id, Value: dict with status, accumulated text, events, etc.
_architect_sessions: Dict[str, Dict[str, Any]] = {}
def _simple_hash(text: str) -> str:
    """Simple hash for fallback when resonance hasher unavailable."""
    import hashlib
    return hashlib.sha256(text.encode()).hexdigest()[:32]


def _hash_to_xyz_simple(hash_str: str) -> tuple:
    """Convert hash to XYZ coordinates (simple version)."""
    try:
        x = int(hash_str[:8], 16) / 0xFFFFFFFF
        y = int(hash_str[8:16], 16) / 0xFFFFFFFF
        z = int(hash_str[16:24], 16) / 0xFFFFFFFF
        return (x, y, z)
    except:
        return (0.5, 0.5, 0.5)


def _sanitize_sensitive_tokens(text: str) -> str:
    """Redact secrets from user-entered text before persistence/logging.

    Keeps intent/repo URLs intact while removing raw token values.
    """
    value = text or ""

    # GitHub classic/fine-grained token formats
    value = re.sub(r'\b(?:gh[pousr]_[A-Za-z0-9]{20,255}|github_pat_[A-Za-z0-9_]{20,255})\b', '[REDACTED_GITHUB_TOKEN]', value)

    # Generic token hints in prompts, e.g. token=... / github_token: ...
    value = re.sub(
        r'((?:github[_\s-]?token|token)\s*[:=]\s*)([A-Za-z0-9_\-]{12,})',
        r'\1[REDACTED_TOKEN]',
        value,
        flags=re.IGNORECASE,
    )
    return value


def _calculate_resonance_score(
    response_text: str,
    user_message: str,
    memories: List[Dict[str, Any]],
    context_messages: List[Dict[str, str]],
) -> float:
    """
    Calculate a resonance score based on response quality factors:
    - Response length and completeness
    - Memory utilization (did we use relevant memories?)
    - Context coherence (does response relate to the conversation?)
    - Error indicators (apologies, uncertainty markers)
    
    Returns a score between 0.0 and 1.0
    """
    score = 0.5  # Base score
    
    # Factor 1: Response length (longer responses tend to be more complete)
    response_len = len(response_text)
    if response_len > 500:
        score += 0.1
    elif response_len > 200:
        score += 0.05
    elif response_len < 50:
        score -= 0.1
    
    # Factor 2: Memory utilization
    if memories and len(memories) > 0:
        # Check if response references memory content
        memory_keywords = set()
        for mem in memories[:5]:  # Increased from 5 to 20 for better context
            content = mem.get("content", "")
            if content:
                words = content.lower().split()[:10]
                memory_keywords.update(words)
        
        response_lower = response_text.lower()
        matches = sum(1 for kw in memory_keywords if kw in response_lower and len(kw) > 4)
        if matches > 3:
            score += 0.15
        elif matches > 0:
            score += 0.05
    
    # Factor 3: Context coherence - check if response relates to user message
    user_words = set(user_message.lower().split())
    response_words = set(response_text.lower().split())
    overlap = len(user_words & response_words)
    if overlap > 5:
        score += 0.1
    elif overlap > 2:
        score += 0.05
    
    # Factor 4: Error/uncertainty indicators (reduce score)
    error_phrases = [
        "i apologize", "i'm sorry", "i cannot", "i don't have",
        "i'm not sure", "i don't know", "unavailable", "error",
        "no ai providers", "api key"
    ]
    response_lower = response_text.lower()
    for phrase in error_phrases:
        if phrase in response_lower:
            score -= 0.1
            break
    
    # Factor 5: Structured response (code blocks, lists)
    if "```" in response_text:
        score += 0.05
    if any(marker in response_text for marker in ["1.", "2.", "- ", "* "]):
        score += 0.05
    
    # Clamp to valid range
    return max(0.1, min(0.95, score))


@router.get("/conversations")
async def list_conversations(
    request: Request,
    limit: int = 50,
    session: AsyncSession = Depends(get_session),
):
    """Compatibility endpoint mapping /conversations -> /history."""
    return await get_chat_list(request, limit, session)


@router.post("/create", response_model=CreateChatResponse)
async def create_chat(
    request_body: CreateChatRequest,
    request: Request,
    session: AsyncSession = Depends(get_session),
):
    """Create a new chat."""
    user_id = request.headers.get("x-user-id")
    org_id = request.headers.get("x-org-id") or user_id
    
    if not user_id:
        raise HTTPException(status_code=401, detail="User ID required")
    
    chat = ResonantChat(
        user_id=user_id,
        org_id=org_id,
        title=request_body.title or "New Chat",
        status="active",
        agent_hash=request_body.agent_hash,
    )
    session.add(chat)
    await session.commit()
    await session.refresh(chat)
    
    return CreateChatResponse(
        chatId=str(chat.id),
        title=chat.title,
    )


@router.post("/conversations", response_model=CreateChatResponse)
async def create_conversation(
    request_body: CreateChatRequest,
    request: Request,
    session: AsyncSession = Depends(get_session),
):
    """Compatibility endpoint mapping /conversations -> /create."""
    return await create_chat(request_body, request, session)


@router.post("/save-agentic")
async def save_agentic_message(
    body: SaveAgenticRequest,
    request: Request,
    session: AsyncSession = Depends(get_session),
):
    """Save agentic-chat messages into the resonant chat pipeline.

    Allows AI Assistant (agentic-chat) messages to appear alongside regular
    resonant chat messages with full pipeline support:
      - Resonance hashing + XYZ coordinates
      - DSID creation (message lineage)
      - Memory ingestion to Hash Sphere
      - PMI Layer blockchain events
    Messages are tagged with ai_provider='agentic_assistant' so the UI can
    distinguish them, just like agent/team/debate messages.
    """
    # ── Auth ──
    if CRYPTO_IDENTITY_AVAILABLE:
        identity = get_crypto_identity(request)
        user_id = identity.user_id
        org_id = identity.org_id or user_id
    else:
        user_id = request.headers.get("x-user-id")
        org_id = request.headers.get("x-org-id") or user_id

    if not user_id:
        raise HTTPException(status_code=401, detail="User ID required")

    safe_user_message = _sanitize_sensitive_tokens(body.user_message or "")
    safe_assistant = body.assistant_response or ""

    # ── Get or create resonant chat ──
    chat = None
    chat_id = body.chat_id
    if chat_id:
        try:
            result = await session.execute(
                select(ResonantChat).where(ResonantChat.id == UUID(chat_id))
            )
            chat = result.scalar_one_or_none()
        except (ValueError, Exception):
            chat = None

    if not chat:
        title = safe_user_message[:50] + ("..." if len(safe_user_message) > 50 else "")
        chat = ResonantChat(
            user_id=user_id,
            org_id=org_id,
            title=title or "AI Assistant Chat",
            status="active",
        )
        session.add(chat)
        await session.commit()
        await session.refresh(chat)

    chat_id = str(chat.id)

    # ── Resonance hashing ──
    try:
        hasher = ResonanceHasher()
        user_hash = hasher.hash_text(safe_user_message)
        user_xyz = hasher.hash_to_coords(user_hash)
        assistant_hash = hasher.hash_text(safe_assistant)
        assistant_xyz = hasher.hash_to_coords(assistant_hash)
    except Exception:
        user_hash = _simple_hash(safe_user_message)
        user_xyz = _hash_to_xyz_simple(user_hash)
        assistant_hash = _simple_hash(safe_assistant)
        assistant_xyz = _hash_to_xyz_simple(assistant_hash)

    # ── Store user message ──
    user_msg = ResonantChatMessage(
        chat_id=UUID(chat_id),
        role="user",
        content=safe_user_message,
        hash=user_hash,
        resonance_score=0.5,
        xyz_x=user_xyz[0],
        xyz_y=user_xyz[1],
        xyz_z=user_xyz[2],
    )
    session.add(user_msg)
    await session.commit()
    await session.refresh(user_msg)

    # ── Store assistant message ──
    resonance_score = _calculate_resonance_score(safe_assistant, safe_user_message, [], [])

    assistant_msg = ResonantChatMessage(
        chat_id=UUID(chat_id),
        role="assistant",
        content=safe_assistant,
        ai_provider="agentic_assistant",
        hash=assistant_hash,
        resonance_score=resonance_score,
        xyz_x=assistant_xyz[0],
        xyz_y=assistant_xyz[1],
        xyz_z=assistant_xyz[2],
        meta_data={
            "source": "agentic_assistant",
            "model": body.model,
            "tokens_used": body.tokens_used or 0,
            "loops": body.loops or 0,
            "tool_calls": body.tool_calls or [],
            "toolResults": body.tool_results or [],
        },
    )
    session.add(assistant_msg)
    await session.commit()
    await session.refresh(assistant_msg)

    # ── DSID creation (lineage tracking) ──
    try:
        user_dsid = create_message_dsid(
            message_id=str(user_msg.id),
            content=safe_user_message,
            role="user",
            chat_id=chat_id,
            user_id=user_id,
            parent_message_id=None,
            metadata={"hash": user_hash, "xyz": list(user_xyz), "source": "agentic_assistant"},
        )
        assistant_dsid = create_message_dsid(
            message_id=str(assistant_msg.id),
            content=safe_assistant,
            role="assistant",
            chat_id=chat_id,
            user_id=user_id,
            parent_message_id=str(user_msg.id),
            metadata={"hash": assistant_hash, "xyz": list(assistant_xyz), "source": "agentic_assistant"},
        )

        # Persist DSID to meta_data
        a_meta = assistant_msg.meta_data or {}
        a_meta["dsid"] = {
            "dsid_id": assistant_dsid.dsid,
            "content_hash": assistant_dsid.content_hash,
            "parent_dsid": assistant_dsid.parent_dsid,
            "root_dsid": assistant_dsid.root_dsid,
            "lineage_depth": assistant_dsid.lineage_depth,
        }
        assistant_msg.meta_data = a_meta
        flag_modified(assistant_msg, "meta_data")
        await session.commit()
    except Exception as e:
        logger.warning(f"[save-agentic] DSID creation failed (non-critical): {e}")

    # ── Memory ingestion to Hash Sphere ──
    try:
        await service_client.call_service(
            "memory_service", "POST",
            "http://memory_service:8000/memory/ingest",
            json={
                "user_id": user_id, "org_id": org_id, "chat_id": chat_id,
                "source": "agentic_assistant",
                "content": safe_user_message,
                "metadata": {"role": "user", "hash": user_hash, "xyz": list(user_xyz)},
            },
        )
        await service_client.call_service(
            "memory_service", "POST",
            "http://memory_service:8000/memory/ingest",
            json={
                "user_id": user_id, "org_id": org_id, "chat_id": chat_id,
                "source": "agentic_assistant",
                "content": safe_assistant,
                "metadata": {"role": "assistant", "hash": assistant_hash, "xyz": list(assistant_xyz)},
            },
        )
    except Exception as e:
        logger.warning(f"[save-agentic] Memory ingestion failed (non-critical): {e}")

    # ── PMI Layer blockchain events ──
    try:
        pmi_manager.create_memory_event(
            user_id=user_id, org_id=org_id, chat_id=chat_id,
            session_id=chat_id, message_text=safe_user_message,
            event_type=pmi_manager.EVENT_PROMPT,
        )
        pmi_manager.create_memory_event(
            user_id=user_id, org_id=org_id, chat_id=chat_id,
            session_id=chat_id, message_text=safe_assistant,
            event_type=pmi_manager.EVENT_RESPONSE,
        )
    except Exception as e:
        logger.warning(f"[save-agentic] PMI Layer failed (non-critical): {e}")

    logger.info(
        f"[save-agentic] Saved agentic messages to resonant pipeline: "
        f"chat_id={chat_id}, user_msg={str(user_msg.id)[:8]}, "
        f"assistant_msg={str(assistant_msg.id)[:8]}, model={body.model}"
    )

    return {
        "chat_id": chat_id,
        "user_message_id": str(user_msg.id),
        "assistant_message_id": str(assistant_msg.id),
        "resonance_score": resonance_score,
    }


@router.get("/conversations/{chat_id}")
async def get_conversation(
    chat_id: str,
    request: Request,
    session: AsyncSession = Depends(get_session),
):
    """Compatibility endpoint mapping /conversations/{chat_id} -> /history/{chat_id}."""
    return await get_chat_history(chat_id, request, session)


@router.put("/conversations/{chat_id}/archive")
async def archive_conversation(
    chat_id: str,
    request: Request,
    session: AsyncSession = Depends(get_session),
):
    """Archive a chat conversation (sets status='archived')."""
    user_id = request.headers.get("x-user-id")
    if not user_id:
        raise HTTPException(status_code=401, detail="User ID required")

    try:
        chat_uuid = UUID(chat_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid chat ID format")

    result = await session.execute(select(ResonantChat).where(ResonantChat.id == chat_uuid))
    chat = result.scalar_one_or_none()

    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found")

    if str(chat.user_id) != user_id:
        raise HTTPException(status_code=403, detail="Access denied")

    chat.status = "archived"
    session.add(chat)
    await session.commit()

    return {"ok": True, "chat_id": str(chat.id), "status": chat.status}


@router.delete("/conversations/{chat_id}")
async def delete_conversation(
    chat_id: str,
    request: Request,
    session: AsyncSession = Depends(get_session),
):
    """Delete a chat conversation (sets status='deleted')."""
    user_id = request.headers.get("x-user-id")
    if not user_id:
        raise HTTPException(status_code=401, detail="User ID required")

    try:
        chat_uuid = UUID(chat_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid chat ID format")

    result = await session.execute(select(ResonantChat).where(ResonantChat.id == chat_uuid))
    chat = result.scalar_one_or_none()

    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found")

    if str(chat.user_id) != user_id:
        raise HTTPException(status_code=403, detail="Access denied")

    chat.status = "deleted"
    session.add(chat)
    await session.commit()

    return {"ok": True, "chat_id": str(chat.id), "status": chat.status}


@router.delete("/conversations/{chat_id}/messages/{message_id}")
async def delete_conversation_message(
    chat_id: str,
    message_id: str,
    request: Request,
    session: AsyncSession = Depends(get_session),
):
    """Delete a message from a chat conversation."""
    user_id = request.headers.get("x-user-id")
    if not user_id:
        raise HTTPException(status_code=401, detail="User ID required")

    try:
        chat_uuid = UUID(chat_id)
        message_uuid = UUID(message_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid chat/message ID format")

    result = await session.execute(select(ResonantChat).where(ResonantChat.id == chat_uuid))
    chat = result.scalar_one_or_none()
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found")
    if str(chat.user_id) != user_id:
        raise HTTPException(status_code=403, detail="Access denied")

    result = await session.execute(
        select(ResonantChatMessage).where(
            ResonantChatMessage.id == message_uuid,
            ResonantChatMessage.chat_id == chat_uuid,
        )
    )
    msg = result.scalar_one_or_none()
    if not msg:
        raise HTTPException(status_code=404, detail="Message not found")

    await session.delete(msg)
    await session.commit()

    return {"ok": True, "chat_id": str(chat_uuid), "message_id": str(message_uuid)}


@router.get("/history")
async def get_chat_list(
    request: Request,
    limit: int = 50,
    session: AsyncSession = Depends(get_session),
):
    """Get list of user's chats with message counts."""
    user_id = request.headers.get("x-user-id")
    
    if not user_id:
        raise HTTPException(status_code=401, detail="User ID required")
    
    # Get chats with message counts using a subquery
    from sqlalchemy import func as sql_func
    
    # Subquery to count messages per chat
    message_count_subq = (
        select(
            ResonantChatMessage.chat_id,
            sql_func.count(ResonantChatMessage.id).label('message_count'),
            sql_func.max(ResonantChatMessage.created_at).label('last_message_at')
        )
        .group_by(ResonantChatMessage.chat_id)
        .subquery()
    )
    
    # Join chats with message counts - show active chats (not archived)
    # Use != 'archived' to include NULL status and 'active' status
    from sqlalchemy import or_
    result = await session.execute(
        select(
            ResonantChat,
            message_count_subq.c.message_count,
            message_count_subq.c.last_message_at
        )
        .outerjoin(message_count_subq, ResonantChat.id == message_count_subq.c.chat_id)
        .where(ResonantChat.user_id == user_id)
        .where(or_(ResonantChat.status == "active", ResonantChat.status == None, ResonantChat.status == ""))  # Exclude only archived
        .order_by(ResonantChat.created_at.desc())
        .limit(limit)
    )
    rows = result.all()
    
    logger.info(f"[get_chat_list] Found {len(rows)} chats for user {user_id}")
    
    return [
        {
            "id": str(row[0].id),
            "title": row[0].title,
            "status": row[0].status,
            "agent_hash": row[0].agent_hash,
            "created_at": row[0].created_at.isoformat() if row[0].created_at else None,
            "message_count": row[1] or 0,
            "last_message_at": row[2].isoformat() if row[2] else None,
        }
        for row in rows
    ]


@router.get("/history/{chat_id}")
async def get_chat_history(
    chat_id: str,
    request: Request,
    session: AsyncSession = Depends(get_session),
):
    """Get chat history with messages."""
    user_id = request.headers.get("x-user-id")
    
    if not user_id:
        raise HTTPException(status_code=401, detail="User ID required")
    
    try:
        result = await session.execute(
            select(ResonantChat).where(ResonantChat.id == UUID(chat_id))
        )
        chat = result.scalar_one_or_none()
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid chat ID format")
    
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found")
    
    if str(chat.user_id) != user_id:
        raise HTTPException(status_code=403, detail="Access denied")
    
    result = await session.execute(
        select(ResonantChatMessage)
        .where(ResonantChatMessage.chat_id == UUID(chat_id))
        .order_by(ResonantChatMessage.created_at.asc())
    )
    messages = result.scalars().all()
    
    return {
        "chat_id": str(chat.id),
        "agent_hash": chat.agent_hash,
        "messages": [
            {
                "id": str(msg.id),
                "role": msg.role,
                "content": msg.content,
                "timestamp": msg.created_at.isoformat() if msg.created_at else None,
                "aiProvider": msg.ai_provider,
                "llmProvider": (msg.meta_data or {}).get("actual_llm_provider") if isinstance(msg.meta_data, dict) else None,
                "hash": msg.hash,
                "resonanceScore": msg.resonance_score or 0.0,
                "xyz": [msg.xyz_x, msg.xyz_y, msg.xyz_z] if msg.xyz_x is not None else None,
                "generatedImages": (msg.meta_data or {}).get("generatedImages") if isinstance(msg.meta_data, dict) else None,
                "webSearchResults": (msg.meta_data or {}).get("webSearchResults") if isinstance(msg.meta_data, dict) else None,
                "toolResults": (msg.meta_data or {}).get("toolResults") if isinstance(msg.meta_data, dict) else None,
            }
            for msg in messages
        ]
    }


@router.get("/providers")
async def get_providers(
    request: Request,
    session: AsyncSession = Depends(get_session),
):
    """Get list of available AI providers - LIVE STATUS.
    
    This endpoint returns LIVE provider availability by checking actual API status.
    It uses the same status checking as the WebSocket endpoint for consistency.
    
    Features:
    - Live availability check (not hardcoded)
    - User BYOK keys automatically detected
    - Platform keys with credit system
    - Local LLM support
    """
    from .provider_status_ws import status_manager
    from ..services.user_api_keys import user_api_key_service
    
    # Get user info from request
    user_id = request.headers.get("x-user-id")
    user_role = request.headers.get("x-user-role", "free_user")
    is_superuser = request.headers.get("x-is-superuser", "false").lower() == "true"
    unlimited_credits = request.headers.get("x-unlimited-credits", "false").lower() == "true"

    # Plan and balance come from billing; only privileged accounts are unmetered.
    is_paid_user = is_superuser or unlimited_credits or user_role in ("platform_owner", "admin")
    user_plan = "admin" if is_paid_user else "none"
    credits_remaining = 0
    if user_id and not is_paid_user:
        try:
            entitlements = await service_client.call_service(
                "billing_service",
                "GET",
                f"http://billing_service:8000/billing/entitlements/{user_id}",
                headers=chat_billing._headers(),
            )
            if entitlements:
                user_plan = entitlements.get("plan") or "none"
                credits_remaining = (entitlements.get("credits") or {}).get("balance", 0)
        except Exception as e:
            logger.warning(f"Billing service failed: {e}")

    has_credits = is_paid_user or credits_remaining > 0
    
    # Get user's own API keys (BYOK)
    user_keys = {}
    if user_id:
        try:
            user_keys = await user_api_key_service.get_user_api_keys(user_id)
        except Exception:
            pass
    
    # Get LIVE provider status + real model lists in parallel
    import asyncio as _asyncio
    
    async def _fetch_llm_models():
        """Fetch real model lists from llm_service."""
        try:
            import os as _os
            llm_url = _os.getenv("LLM_SERVICE_URL", "http://llm_service:8000")
            headers = {}
            if user_id:
                headers["x-user-id"] = user_id
            async with httpx.AsyncClient(timeout=10.0) as c:
                r = await c.get(f"{llm_url}/llm/providers", headers=headers)
                if r.status_code == 200:
                    return {p["id"]: p.get("models", []) for p in r.json().get("providers", [])}
        except Exception as e:
            logger.warning(f"Failed to fetch models from llm_service: {e}")
        return {}
    
    live_status, llm_models_map = await _asyncio.gather(
        status_manager.check_provider_status(user_id),
        _fetch_llm_models(),
    )
    live_providers = live_status.get("providers", [])
    
    # Map chat_service provider IDs → llm_service provider IDs for model lookup
    # Core providers have ID aliases; all others identity-map
    provider_key_map = {
        "chatgpt": "openai",
        "gemini": "google",
    }
    
    # Enrich live providers with user-specific data + real model lists
    providers = []
    for p in live_providers:
        provider_id = p.get("id", "")
        provider_key = provider_key_map.get(provider_id, provider_id)
        
        # Check if user has their own key for this provider
        has_user_key = bool(user_keys.get(provider_key) or user_keys.get(provider_id))
        
        # Determine if this provider uses credits (platform key, not user key, not local)
        is_local = provider_id in ["local", "codellama"]
        is_byok_only = p.get("byok_only", False)
        uses_credits = not has_user_key and not is_local and not is_byok_only and has_credits
        
        # Provider is available if:
        # 1. User has their own key (always available), OR
        # 2. Platform has key AND (has credits or is local), OR
        # 3. Is local and live status says available
        live_available = p.get("available", False)
        can_use = has_user_key or (has_credits and live_available and not is_byok_only) or (is_local and live_available) or (is_byok_only and has_user_key)
        
        # Use the LONGER model list — status manager has the full 72-model
        # TokenRouter catalog, while llm_service may have a shorter subset
        status_models = p.get("models", [])
        llm_models = llm_models_map.get(provider_key, [])
        real_models = status_models if len(status_models) >= len(llm_models) else llm_models
        if not real_models:
            real_models = llm_models or status_models
        
        providers.append({
            "id": provider_id,
            "provider_key": provider_key,
            "name": p.get("name", provider_id),
            "available": can_use,
            "has_user_key": has_user_key,
            "uses_credits": uses_credits,
            "model": p.get("model", ""),
            "models": real_models,
            "description": f"{p.get('model', '')} - {p.get('status', 'unknown')}",
            "capabilities": p.get("capabilities", []),
            "latency": p.get("latency"),
            "status": p.get("status", "unknown"),
        })
    
    # Inject user BYOK providers NOT already in the status list
    # This ensures user-connected providers (e.g. bedrock, chatgpt) always appear
    existing_ids = {p["id"] for p in providers} | {p.get("provider_key") for p in providers}
    BYOK_PROVIDER_META = {
        # "bedrock" removed 2026-07-09 — no AWS account/keys exist for it yet.
        "chatgpt": {"name": "ChatGPT (Direct)", "model": "chatgpt-4o-latest", "models": ["chatgpt-4o-latest", "gpt-4o-mini"], "capabilities": ["chat", "coding", "vision"]},
        "replicate": {"name": "Replicate", "model": "meta/meta-llama-3-70b-instruct", "models": ["meta/meta-llama-3-70b-instruct"], "capabilities": ["chat"]},
        "stability": {"name": "Stability AI", "model": "stable-diffusion-xl", "models": ["stable-diffusion-xl"], "capabilities": ["image"]},
        "elevenlabs": {"name": "ElevenLabs", "model": "eleven_turbo_v2", "models": ["eleven_turbo_v2"], "capabilities": ["audio"]},
        "kimi": {"name": "Kimi (Moonshot)", "model": "moonshot-v1-128k", "models": ["moonshot-v1-128k"], "capabilities": ["chat"]},
        "meta": {"name": "Meta AI (Llama)", "model": "llama-3.2-90b", "models": ["llama-3.2-90b", "llama-3.2-11b"], "capabilities": ["chat", "coding"]},
        "copilot": {"name": "Microsoft Copilot", "model": "gpt-4o", "models": ["gpt-4o", "gpt-4-turbo"], "capabilities": ["chat", "coding"]},
        "glm": {"name": "GLM (Zhipu AI)", "model": "glm-4", "models": ["glm-4", "glm-4v", "glm-3-turbo"], "capabilities": ["chat"]},
        "tokenrouter": {"name": "TokenRouter (72 Models)", "model": "google/gemini-3-flash-preview", "models": [
            "anthropic/claude-opus-4.7", "anthropic/claude-opus-4.6", "anthropic/claude-opus-4.5",
            "anthropic/claude-sonnet-4.6", "anthropic/claude-sonnet-4.5", "anthropic/claude-sonnet-4",
            "anthropic/claude-haiku-4.5", "openai/gpt-5.5", "openai/gpt-5.4", "openai/gpt-5.2",
            "openai/gpt-5-mini", "openai/gpt-4o-mini", "x-ai/grok-4.3", "x-ai/grok-4.20-beta",
            "x-ai/grok-4.1-fast", "google/gemini-3.1-pro-preview", "google/gemini-3-flash-preview",
            "deepseek/deepseek-v4-pro", "deepseek/deepseek-v4-flash", "deepseek/deepseek-v3.2",
            "z-ai/glm-5.1", "z-ai/glm-5", "z-ai/glm-5-turbo", "z-ai/glm-4.7", "z-ai/glm-4.6",
            "z-ai/glm-4.6v", "z-ai/glm-4.5-air", "qwen/qwen3.6-plus", "qwen/qwen3.5-plus-02-15",
            "qwen/qwen3.5-flash", "qwen/qwen3.5-397b-a17b", "qwen/qwen3.5-122b-a10b",
            "qwen/qwen3.5-35b-a3b", "qwen/qwen3.5-9b", "moonshotai/kimi-k2.6", "moonshotai/kimi-k2.5",
            "minimax/minimax-m2.7", "minimax/minimax-m2.7-highspeed", "minimax/minimax-m2.5",
            "minimax/minimax-m2.1", "minimax/minimax-m2.1-highspeed", "minimax/minimax-m2-her",
            "xiaomi/mimo-v2.5-pro", "xiaomi/mimo-v2.5", "xiaomi/mimo-v2-pro", "xiaomi/mimo-v2-omni",
            "xiaomi/mimo-v2-flash", "stepfun/step-3.5-flash", "mistralai/devstral-2512",
            "nvidia/nemotron-3-super-120b-a12b", "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
            "openai/gpt-5.3-codex", "openai/gpt-5.2-codex", "openai/gpt-5.1-codex-max",
            "openai/gpt-5.1-codex-mini", "qwen/qwen3-coder-next",
            "openai/gpt-5.4-image-2", "openai/gpt-5-image", "openai/gpt-5-image-mini",
            "google/gemini-3.1-flash-image-preview", "google/gemini-3-pro-image-preview",
            "google/gemini-2.5-flash-image", "bytedance-seed/seedream-4.5",
            "happyhorse-1.0-i2v", "happyhorse-1.0-t2v", "dreamina-seedance-2-0-260128",
            "dreamina-seedance-2-0-fast-260128", "kling-v3", "kling-v2-6", "MiniMax-Hailuo-2.3",
            "openai/gpt-audio", "openai/gpt-audio-mini",
        ], "capabilities": ["chat", "coding", "vision", "tools", "image", "video", "audio"]},
    }
    for uk_provider, uk_key in (user_keys or {}).items():
        if uk_provider not in existing_ids and uk_key:
            meta = BYOK_PROVIDER_META.get(uk_provider, {})
            real_models = llm_models_map.get(uk_provider, []) or meta.get("models", [])
            providers.append({
                "id": uk_provider,
                "provider_key": uk_provider,
                "name": meta.get("name", uk_provider.replace("_", " ").title()),
                "available": True,
                "has_user_key": True,
                "uses_credits": False,
                "model": meta.get("model", real_models[0] if real_models else ""),
                "models": real_models,
                "description": f"Connected via your API key",
                "capabilities": meta.get("capabilities", ["chat"]),
                "latency": None,
                "status": "byok_connected",
            })

    # Build fallback chain from available providers (excluding local for now)
    fallback_chain = [p["id"] for p in providers if p["available"] and p["id"] not in ["local", "codellama"]]
    
    # Message based on user status
    message = None
    if not is_paid_user:
        if credits_remaining <= 0:
            message = "You've used all your free credits. Add your own API keys in Settings or upgrade to continue."
        elif credits_remaining < 100:
            message = f"You have {credits_remaining} credits remaining. Add your own API keys for unlimited usage."
    
    return {
        "providers": providers,
        "default": "auto",
        "fallback_chain": fallback_chain,
        "fallback_chain_provider_keys": [provider_key_map.get(pid, pid) for pid in fallback_chain],
        "can_use_platform_keys": has_credits,
        "user_plan": user_plan,
        "is_paid_user": is_paid_user,
        "credits": {
            "remaining": credits_remaining if not is_paid_user else None,
            "total": None,
            "unlimited": is_paid_user
        },
        "message": message
    }


@router.get("/health")
async def health():
    """Health check endpoint."""
    return {"service": "resonant-chat", "status": "ok"}


# ============================================
# ARCHITECT SESSION POLL ENDPOINT
# ============================================

@router.get("/provider/stats")
async def get_provider_stats():
    """Get provider health and latency stats."""
    try:
        # Return mock stats for now - can be enhanced with real monitoring
        providers = {
            "openai": {"health": "healthy", "latency": 150, "available": True},
            "anthropic": {"health": "healthy", "latency": 200, "available": True},
            "google": {"health": "healthy", "latency": 180, "available": True},
            "groq": {"health": "healthy", "latency": 80, "available": True},
            "mistral": {"health": "healthy", "latency": 160, "available": True},
        }
        return {"providers": providers, "status": "ok"}
    except Exception as e:
        logger.error(f"Failed to get provider stats: {e}")
        return {"providers": {}, "status": "error", "error": str(e)}


# ============================================
# MEMORY ANCHORS & CLUSTERS ENDPOINTS
# ============================================

@router.get("/anchors")
async def get_memory_anchors(
    request: Request,
    session: AsyncSession = Depends(get_session),
):
    """Get memory anchors for the user from recent messages."""
    # Extract user_id and crypto identity from headers (set by gateway)
    user_id = request.headers.get("x-user-id")
    if not user_id:
        raise HTTPException(status_code=401, detail="Missing user_id header")
    
    # Extract crypto identity headers for enhanced security
    crypto_hash = request.headers.get("x-crypto-hash")
    user_hash = request.headers.get("x-user-hash")
    universe_id = request.headers.get("x-universe-id")
    
    logger.info(f"Chat request with crypto identity: user_hash={user_hash[:16] if user_hash else 'None'}..., universe_id={universe_id[:16] if universe_id else 'None'}...")
    
    try:
        # Get user's chats first
        chats_result = await session.execute(
            select(ResonantChat.id)
            .where(ResonantChat.user_id == user_id)
        )
        chat_ids = [row[0] for row in chats_result.fetchall()]
        
        if not chat_ids:
            return {"anchors": [], "count": 0}
        
        # Get recent messages from user's chats
        result = await session.execute(
            select(ResonantChatMessage)
            .where(ResonantChatMessage.chat_id.in_(chat_ids))
            .where(ResonantChatMessage.role == "assistant")
            .order_by(ResonantChatMessage.created_at.desc())
            .limit(50)
        )
        messages = result.scalars().all()
        
        # Extract anchors from message metadata
        all_anchors = []
        for msg in messages:
            if msg.meta_data and isinstance(msg.meta_data, dict):
                anchors = msg.meta_data.get("anchors", [])
                all_anchors.extend(anchors)
        
        # Deduplicate and limit — anchors may be dicts (unhashable), so normalise first
        seen = set()
        unique_anchors = []
        for a in all_anchors:
            # If anchor is a dict, use its JSON repr as dedup key; keep the dict as-is
            if isinstance(a, dict):
                key = json.dumps(a, sort_keys=True, default=str)
            else:
                try:
                    key = a
                    hash(key)  # ensure hashable
                except TypeError:
                    key = str(a)
            if key not in seen:
                seen.add(key)
                unique_anchors.append(a)
            if len(unique_anchors) >= 100:
                break
        
        return {"anchors": unique_anchors, "count": len(unique_anchors)}
    except Exception as e:
        logger.error(f"Failed to get memory anchors: {e}")
        return {"anchors": [], "count": 0, "error": str(e)}


@router.get("/clusters")
async def get_resonance_clusters(
    request: Request,
    session: AsyncSession = Depends(get_session),
):
    """Get resonance clusters from user's conversation history."""
    user_id = request.headers.get("x-user-id")
    if not user_id:
        raise HTTPException(status_code=401, detail="User ID required")
    
    try:
        # Get user's chats with their messages
        chats_result = await session.execute(
            select(ResonantChat)
            .where(ResonantChat.user_id == user_id)
            .order_by(ResonantChat.updated_at.desc())
            .limit(20)
        )
        chats = chats_result.scalars().all()
        
        # Build clusters from chats
        cluster_list = []
        for chat in chats:
            # Get message count for this chat
            msg_result = await session.execute(
                select(ResonantChatMessage)
                .where(ResonantChatMessage.chat_id == chat.id)
                .order_by(ResonantChatMessage.created_at.desc())
                .limit(5)
            )
            messages = msg_result.scalars().all()
            
            cluster_list.append({
                "id": str(chat.id),
                "title": chat.title or "Untitled",
                "message_count": len(messages),
                "messages": [
                    {
                        "id": str(msg.id),
                        "role": msg.role,
                        "preview": msg.content[:100] if msg.content else "",
                    }
                    for msg in messages
                ],
            })
        
        return {"clusters": cluster_list, "count": len(cluster_list)}
    except Exception as e:
        logger.error(f"Failed to get resonance clusters: {e}")
        return {"clusters": [], "count": 0, "error": str(e)}


# ============================================
# AGENT & TEAM ENDPOINTS (Phase 4)
# ============================================

# Note: /agents/stats endpoint is defined below in AGENT METRICS ENDPOINTS section
# This duplicate was removed to avoid conflicts


@router.post("/extract-memories")
async def extract_memories_from_conversation(
    request: Request,
    session: AsyncSession = Depends(get_session),
):
    """
    Extract memorable facts from a conversation exchange and save to memory service.
    Called after each AI response. Extracts: user preferences, facts about user,
    key decisions, important context — all per-user (cross-chat).
    
    Body: { "user_message": str, "assistant_message": str, "chat_id": str }
    Returns: { "memories_extracted": [...], "count": int }
    """
    user_id = request.headers.get("x-user-id", "anonymous")
    if user_id == "anonymous":
        return {"memories_extracted": [], "count": 0}
    
    try:
        body = await request.json()
        user_msg = body.get("user_message", "")
        assistant_msg = body.get("assistant_message", "")
        chat_id = body.get("chat_id", "")
        
        if not user_msg or len(user_msg) < 5:
            return {"memories_extracted": [], "count": 0}
        
        extracted = []
        user_lower = user_msg.lower().strip()
        
        # 1. Explicit "remember" requests
        remember_triggers = ["remember that", "remember this", "don't forget", "keep in mind", "note that", "save this", "my name is", "i am called"]
        for trigger in remember_triggers:
            if trigger in user_lower:
                idx = user_lower.index(trigger)
                fact_after = user_msg[idx + len(trigger):].strip()
                
                # If user said just "remember this" with no extra text,
                # summarize the exchange (user question + assistant answer key points)
                if len(fact_after) < 10 and assistant_msg and len(assistant_msg) > 10:
                    # Find the previous user question (look at the context)
                    # Create a concise summary: "Topic: key answer"
                    # Take first 2 sentences of assistant response as summary
                    sentences = assistant_msg.replace('\n', ' ').replace('  ', ' ').split('.')
                    summary_parts = [s.strip() for s in sentences if len(s.strip()) > 15][:3]
                    content = '. '.join(summary_parts)
                    if len(content) > 400:
                        content = content[:400] + '...'
                    if not content:
                        content = assistant_msg[:400].strip()
                    extracted.append({"content": content, "type": "explicit", "source": "user_request"})
                elif len(fact_after) >= 10:
                    extracted.append({"content": fact_after, "type": "explicit", "source": "user_request"})
                else:
                    # Fallback: save the full user message
                    extracted.append({"content": user_msg.strip(), "type": "explicit", "source": "user_request"})
                break
        
        # 2. Personal preferences ("I prefer", "I like", "I use", "I work with")
        if not extracted:
            pref_patterns = [
                ("i prefer ", "preference"), ("i like ", "preference"), ("i love ", "preference"),
                ("i hate ", "preference"), ("i don't like ", "preference"), ("i dislike ", "preference"),
                ("i use ", "tool"), ("i work with ", "tool"), ("i'm using ", "tool"),
                ("my favorite ", "preference"), ("i always ", "habit"), ("i never ", "habit"),
                ("i usually ", "habit"), ("i'm a ", "identity"), ("i am a ", "identity"),
                ("my job is ", "identity"), ("i work as ", "identity"), ("i work at ", "identity"),
                ("my name is ", "identity"), ("call me ", "identity"),
                ("i live in ", "location"), ("i'm from ", "location"), ("i'm based in ", "location"),
                ("my project ", "project"), ("i'm building ", "project"), ("i'm working on ", "project"),
            ]
            
            for pattern, mem_type in pref_patterns:
                if pattern in user_lower:
                    sentences = user_msg.replace("!", ".").replace("?", ".").split(".")
                    for sent in sentences:
                        if pattern in sent.lower() and len(sent.strip()) > 10:
                            extracted.append({"content": sent.strip(), "type": mem_type, "source": "auto_extract"})
                            break
                    break
        
        # 3. Tech stack detection from longer messages
        if not extracted and assistant_msg and len(user_msg) > 50:
            tech_indicators = ["python", "javascript", "typescript", "react", "vue", "angular", 
                             "node", "django", "flask", "fastapi", "postgres", "mongodb",
                             "docker", "kubernetes", "aws", "gcp", "azure"]
            mentioned_tech = [t for t in tech_indicators if t in user_lower]
            if len(mentioned_tech) >= 2:
                tech_str = ", ".join(mentioned_tech[:5])
                extracted.append({
                    "content": f"User works with: {tech_str}",
                    "type": "tech_stack",
                    "source": "auto_extract"
                })
        
        if not extracted:
            return {"memories_extracted": [], "count": 0}
        
        # Save extracted memories via memory_service HTTP API
        # Path is /memory/rag/memories (memory_service mounts rag under /memory prefix)
        import httpx
        saved = []
        
        # Build proxy headers for memory_service billing checks
        extract_headers = {"x-user-id": user_id}
        for h in ("x-user-role", "x-unlimited-credits", "x-is-superuser", "x-org-id"):
            val = request.headers.get(h)
            if val:
                extract_headers[h] = val
        
        for mem in extracted[:3]:
            try:
                content = mem["content"]
                async with httpx.AsyncClient(timeout=10.0) as client:
                    resp = await client.post(
                        "http://memory_service:8000/memory/rag/memories",
                        json={
                            "content": content,
                            "metadata": {
                                "type": mem["type"],
                                "source": mem["source"],
                                "chat_id": chat_id,
                                "auto_extracted": True,
                            }
                        },
                        headers=extract_headers,
                    )
                    logger.info(f"[MEMORY] memory_service response: status={resp.status_code} body={resp.text[:200]}")
                    if resp.status_code in (200, 201):
                        data = resp.json()
                        saved.append({
                            "id": data.get("id"),
                            "content": content[:100],
                            "type": mem["type"],
                        })
                        logger.info(f"[MEMORY] Saved memory for user {user_id[:8]}...: {content[:60]}")
                    else:
                        logger.error(f"[MEMORY] memory_service returned {resp.status_code}: {resp.text[:300]}")
            except Exception as e:
                logger.error(f"[MEMORY] Failed to save memory via HTTP: {e}")
        
        return {"memories_extracted": saved, "count": len(saved)}
    
    except Exception as e:
        logger.error(f"[MEMORY] Extract memories error: {e}")
        return {"memories_extracted": [], "count": 0, "error": str(e)}


@router.post("/memories/save")
async def save_memory_proxy(request: Request):
    """
    Proxy endpoint to save a memory via memory_service.
    Frontend calls this instead of /rag/memories directly to avoid auth issues.
    Body: { "content": str, "metadata"?: dict, "summarize"?: bool }
    
    When summarize=true (default for long content), creates a concise summary
    instead of saving raw text. This prevents 15 raw messages from being dumped.
    """
    user_id = request.headers.get("x-user-id", "anonymous")
    if user_id == "anonymous":
        return {"error": "Not authenticated"}, 401
    
    try:
        body = await request.json()
        content = body.get("content", "")
        metadata = body.get("metadata", {})
        should_summarize = body.get("summarize", True)
        
        if not content or len(content.strip()) < 2:
            return {"error": "Content too short"}
        
        # Auto-summarize long content
        save_content = content.strip()
        if should_summarize and len(save_content) > 300:
            save_content = _summarize_for_memory(save_content)
        elif len(save_content) > 500:
            save_content = save_content[:500] + "..."
        
        # Forward auth headers so memory_service billing checks work correctly
        proxy_headers = {"x-user-id": user_id}
        for h in ("x-user-role", "x-unlimited-credits", "x-is-superuser", "x-org-id"):
            val = request.headers.get(h)
            if val:
                proxy_headers[h] = val
        
        import httpx
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(
                "http://memory_service:8000/memory/rag/memories",
                json={"content": save_content, "metadata": metadata},
                headers=proxy_headers,
            )
            logger.info(f"[MEMORY-PROXY] Save memory: status={resp.status_code} (summarized={len(save_content) != len(content.strip())})")
            if resp.status_code in (200, 201):
                return resp.json()
            else:
                logger.error(f"[MEMORY-PROXY] memory_service returned {resp.status_code}: {resp.text[:300]}")
                return {"error": f"Memory service error: {resp.status_code}"}
    except Exception as e:
        logger.error(f"[MEMORY-PROXY] Save memory error: {e}")
        return {"error": str(e)}


def _summarize_for_memory(text: str) -> str:
    """Create a concise memory summary from long text.
    Extracts key facts, strips markdown formatting, and limits to ~300 chars."""
    import re
    
    # Strip markdown formatting
    clean = text
    clean = re.sub(r'\*\*(.+?)\*\*', r'\1', clean)  # Bold
    clean = re.sub(r'\*(.+?)\*', r'\1', clean)  # Italic
    clean = re.sub(r'#+\s+', '', clean)  # Headings
    clean = re.sub(r'```[\s\S]*?```', '[code block]', clean)  # Code blocks
    clean = re.sub(r'`([^`]+)`', r'\1', clean)  # Inline code
    clean = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', clean)  # Links
    clean = re.sub(r'^\s*[-*]\s+', '• ', clean, flags=re.MULTILINE)  # Bullets
    clean = re.sub(r'\n{3,}', '\n\n', clean)  # Extra newlines
    
    # Split into sentences
    sentences = re.split(r'(?<=[.!?])\s+', clean.strip())
    sentences = [s.strip() for s in sentences if len(s.strip()) > 15]
    
    # Take first 3-4 meaningful sentences as summary
    summary_parts = []
    char_count = 0
    for s in sentences:
        if char_count + len(s) > 350:
            break
        summary_parts.append(s)
        char_count += len(s)
    
    result = ' '.join(summary_parts)
    if not result or len(result) < 20:
        # Fallback: take first 300 chars
        result = clean[:300].strip()
    
    if len(result) > 400:
        result = result[:400] + "..."
    
    return result


@router.get("/memories/list")
async def list_memories_proxy(request: Request):
    """
    Proxy endpoint to list memories via memory_service.
    Frontend calls this instead of /rag/memories directly to avoid auth issues.
    """
    user_id = request.headers.get("x-user-id", "anonymous")
    if user_id == "anonymous":
        return []
    
    try:
        limit = request.query_params.get("limit", "50")
        import httpx
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(
                f"http://memory_service:8000/memory/rag/memories?limit={limit}",
                headers={"x-user-id": user_id},
            )
            logger.info(f"[MEMORY-PROXY] List memories: status={resp.status_code}, count={len(resp.json()) if resp.status_code == 200 else 'N/A'}")
            if resp.status_code == 200:
                return resp.json()
            else:
                logger.error(f"[MEMORY-PROXY] memory_service returned {resp.status_code}: {resp.text[:300]}")
                return []
    except Exception as e:
        logger.error(f"[MEMORY-PROXY] List memories error: {e}")
        return []


@router.delete("/memories/{memory_id}")
async def delete_memory_proxy(memory_id: str, request: Request):
    """
    Proxy endpoint to delete a memory via memory_service.
    """
    user_id = request.headers.get("x-user-id", "anonymous")
    if user_id == "anonymous":
        return {"error": "Not authenticated"}
    
    try:
        import httpx
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.delete(
                f"http://memory_service:8000/memory/rag/memories/{memory_id}",
                headers={"x-user-id": user_id},
            )
            logger.info(f"[MEMORY-PROXY] Delete memory {memory_id}: status={resp.status_code}")
            if resp.status_code in (200, 204):
                return {"success": True}
            else:
                return {"error": f"Memory service error: {resp.status_code}"}
    except Exception as e:
        logger.error(f"[MEMORY-PROXY] Delete memory error: {e}")
        return {"error": str(e)}


@router.post("/conversations/categorize")
async def categorize_conversations(
    request: Request,
    session: AsyncSession = Depends(get_session),
):
    """
    Smart-group conversations into topic categories.
    Returns conversations organized by auto-detected topics.
    """
    user_id = request.headers.get("x-user-id", "anonymous")
    if user_id == "anonymous":
        return {"groups": []}
    
    try:
        from sqlalchemy import func as sqlfunc
        
        # Get conversations with message counts via subquery
        msg_count_sub = (
            select(
                ResonantChatMessage.chat_id,
                sqlfunc.count(ResonantChatMessage.id).label("msg_count"),
                sqlfunc.max(ResonantChatMessage.created_at).label("last_msg_at"),
            )
            .group_by(ResonantChatMessage.chat_id)
            .subquery()
        )
        
        result = await session.execute(
            select(
                ResonantChat,
                msg_count_sub.c.msg_count,
                msg_count_sub.c.last_msg_at,
            )
            .outerjoin(msg_count_sub, ResonantChat.id == msg_count_sub.c.chat_id)
            .where(ResonantChat.user_id == user_id)
            .where(ResonantChat.status != "deleted")
            .order_by(ResonantChat.updated_at.desc())
        )
        rows = result.all()
        
        if not rows:
            return {"groups": []}
        
        # Broader topic keywords to match real conversation titles
        topic_keywords = {
            "Coding & Development": ["code", "coding", "python", "javascript", "react", "api", "bug", "error", "function", "class", "database", "sql", "html", "css", "deploy", "git", "debug", "build", "compile", "server", "frontend", "backend", "dev", "programming", "script", "app", "software", "github", "docker", "component", "endpoint"],
            "Shopping & Local": ["shop", "store", "buy", "price", "open", "close", "hours", "target", "walmart", "amazon", "restaurant", "food", "order", "delivery", "near", "location", "address", "directions", "map", "where is", "san francisco", "new york", "los angeles"],
            "Writing & Content": ["write", "writing", "essay", "article", "blog", "story", "email", "letter", "draft", "edit", "grammar", "content", "copy", "text", "document", "report", "summary", "summarize", "translate", "translation"],
            "Research & Learning": ["research", "learn", "study", "explain", "how does", "what is", "why", "understand", "tutorial", "course", "book", "science", "history", "math", "compare", "difference", "between", "tell me about", "check now", "find out"],
            "Business & Work": ["business", "meeting", "project", "plan", "strategy", "marketing", "sales", "revenue", "startup", "company", "client", "proposal", "budget", "schedule", "market", "competitor", "investment", "profit", "team"],
            "Creative & Design": ["design", "creative", "image", "art", "color", "logo", "ui", "ux", "layout", "graphic", "photo", "video", "music", "animation", "draw", "illustration", "brand"],
            "Data & Analysis": ["data", "analysis", "chart", "graph", "statistics", "metrics", "dashboard", "csv", "excel", "insight", "trend", "numbers", "calculate", "formula"],
            "AI & Agents": ["agent", "ai", "model", "prompt", "gpt", "llm", "neural", "training", "fine-tune", "hallucination", "embedding", "vector", "create.*agent", "new agent", "autonomous"],
        }
        
        groups = {}
        uncategorized = []
        
        def _build_conv(chat, msg_count, last_msg_at):
            return {
                "id": str(chat.id),
                "title": chat.title or "Untitled Chat",
                "created_at": chat.created_at.isoformat() if chat.created_at else None,
                "updated_at": chat.updated_at.isoformat() if chat.updated_at else None,
                "message_count": msg_count or 0,
                "last_message_at": last_msg_at.isoformat() if last_msg_at else None,
            }
        
        # Pre-fetch first user message for each chat to use as fallback for categorization
        chat_ids = [chat.id for chat, _, _ in rows]
        first_msgs = {}
        if chat_ids:
            # Get first user message per chat for keyword matching fallback
            first_msg_sub = (
                select(
                    ResonantChatMessage.chat_id,
                    sqlfunc.min(ResonantChatMessage.created_at).label("first_at"),
                )
                .where(ResonantChatMessage.chat_id.in_(chat_ids))
                .where(ResonantChatMessage.role == "user")
                .group_by(ResonantChatMessage.chat_id)
                .subquery()
            )
            fm_result = await session.execute(
                select(ResonantChatMessage.chat_id, ResonantChatMessage.content)
                .join(first_msg_sub, (ResonantChatMessage.chat_id == first_msg_sub.c.chat_id) & (ResonantChatMessage.created_at == first_msg_sub.c.first_at))
                .where(ResonantChatMessage.role == "user")
            )
            for fm_chat_id, fm_content in fm_result.all():
                first_msgs[fm_chat_id] = (fm_content or "")[:200].lower()
        
        def _match_topic(text):
            """Match text against topic keywords, return topic name or None."""
            for topic, keywords in topic_keywords.items():
                if any(kw in text for kw in keywords):
                    return topic
            return None
        
        for chat, msg_count, last_msg_at in rows:
            title = (chat.title or "").lower()
            
            # Try title first, then first message content as fallback
            matched_topic = _match_topic(title)
            if not matched_topic and chat.id in first_msgs:
                matched_topic = _match_topic(first_msgs[chat.id])
            
            if matched_topic:
                if matched_topic not in groups:
                    groups[matched_topic] = []
                groups[matched_topic].append(_build_conv(chat, msg_count, last_msg_at))
            else:
                uncategorized.append(_build_conv(chat, msg_count, last_msg_at))
        
        # Build sorted groups list (most conversations first)
        result_groups = []
        for topic, convs in sorted(groups.items(), key=lambda x: -len(x[1])):
            result_groups.append({
                "topic": topic,
                "count": len(convs),
                "conversations": sorted(convs, key=lambda c: c.get("updated_at") or "", reverse=True),
            })
        
        if uncategorized:
            result_groups.append({
                "topic": "Other",
                "count": len(uncategorized),
                "conversations": sorted(uncategorized, key=lambda c: c.get("updated_at") or "", reverse=True),
            })
        
        return {"groups": result_groups, "total": len(rows)}
    
    except Exception as e:
        logger.error(f"Categorize conversations error: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return {"groups": [], "error": str(e)}

