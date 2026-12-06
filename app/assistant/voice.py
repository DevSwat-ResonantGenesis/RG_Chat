"""Live talk-back voice (OpenAI Realtime over WebRTC), with a server-side "sideband" connection.

1. The browser sends its WebRTC offer to POST /resonant-chat/voice/connect.
2. We open the call at OpenAI with OUR key and the session config (prompt + memory + tools), return the answer SDP.
   The browser streams audio straight to/from OpenAI; our API key never leaves the server.
3. We attach to the same call over a WebSocket (call_id) and:
   - run tool calls ourselves, as the verified user (same tools and confirmation rule as text chat);
   - meter real usage (response.done / transcription usage) into credits, hanging up if credits run out;
   - save both sides' transcripts to the chat and to RG memory;
   - hang up at the time limit.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import httpx
import websockets

from ..db import async_session_factory
from ..models import ResonantChatMessage
from ..services import chat_billing
from . import prompt, tools

logger = logging.getLogger(__name__)

OPENAI = "https://api.openai.com/v1"
MODEL = os.getenv("VOICE_MODEL", "gpt-realtime-2.1-mini")  # ~3x cheaper per minute; set VOICE_MODEL to upgrade
VOICE = os.getenv("VOICE_VOICE", "marin")
TRANSCRIBE_MODEL = os.getenv("VOICE_TRANSCRIBE_MODEL", "gpt-4o-mini-transcribe")
MAX_SECONDS = int(os.getenv("VOICE_MAX_SECONDS", "900"))        # hard stop per call (15 min)
HOLD_CREDITS = int(os.getenv("VOICE_HOLD_CREDITS", "2000"))      # rolling hold; re-reserved as it's used


class VoiceError(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status, self.detail = status, detail


@dataclass
class Call:
    call_id: str
    ctx: tools.ToolContext
    privileged: bool
    started: float = field(default_factory=time.time)
    hold: Optional[str] = None
    hold_credits: int = 0
    spent: int = 0                      # credits quoted against the current hold
    usages: List[Dict[str, Any]] = field(default_factory=list)
    pending_tool_output: bool = False
    task: Optional[asyncio.Task] = None
    ended: bool = False


CALLS: Dict[str, Call] = {}


def _key() -> str:
    key = os.getenv("OPENAI_API_KEY", "")
    if not key:
        raise VoiceError(503, "Voice is not configured.")
    return key


async def _reserve(user_id: str) -> tuple[str, int]:
    """Hold up to HOLD_CREDITS (or what's left); raises chat_billing.InsufficientCredits at zero."""
    try:
        return await chat_billing.reserve(user_id, HOLD_CREDITS, f"voice:{uuid.uuid4()}"), HOLD_CREDITS
    except chat_billing.InsufficientCredits as e:
        available = int(e.body.get("available") or 0)
        if available < 1:
            raise
        return await chat_billing.reserve(user_id, available, f"voice:{uuid.uuid4()}"), available


async def _quote(usage: Dict[str, Any]) -> int:
    try:
        r = await chat_billing._post("/billing/credits/quote", usage)
        return int(r.json().get("credits", 0)) if r.status_code == 200 else 0
    except Exception:
        return 0


async def connect(*, sdp: str, ctx: tools.ToolContext, privileged: bool, history: List[Dict[str, str]],
                  memory_scope: str = "all", tz: Optional[str] = None) -> Dict[str, Any]:
    key = _key()
    hold, hold_credits = None, 0
    if not privileged:
        try:
            hold, hold_credits = await _reserve(ctx.user_id)
        except chat_billing.InsufficientCredits:
            raise VoiceError(402, "Not enough credits for a voice conversation. Top up to continue.")
        except chat_billing.BillingUnavailable:
            raise VoiceError(503, "Billing is temporarily unavailable. Please try again shortly.")

    memories = await tools.recall(ctx, "who the user is, their name, work, preferences, plans and recent topics",
                                  limit=10, scope=memory_scope)
    instructions = prompt.build_instructions(memories, tz=tz, voice=True, autonomy=ctx.autonomy)
    if history:
        convo = "\n".join(f"{'You' if m['role'] == 'assistant' else 'User'}: {m['content'][:400]}" for m in history[-12:])
        instructions += f"\n\nTHIS CONVERSATION SO FAR (continue it, don't restart):\n{convo}"
    session = {
        "type": "realtime", "model": MODEL, "instructions": instructions, "tools": tools.realtime_tools(),
        "audio": {"input": {"transcription": {"model": TRANSCRIBE_MODEL}, "turn_detection": {"type": "semantic_vad"}},
                  "output": {"voice": VOICE}},
    }
    async with httpx.AsyncClient(timeout=30) as c:
        r = await c.post(f"{OPENAI}/realtime/calls", headers={"Authorization": f"Bearer {key}"},
                         files={"sdp": (None, sdp), "session": (None, json.dumps(session))})
    if r.status_code >= 300:
        if hold:
            await chat_billing.release(hold)
        logger.error("realtime call failed %s: %s", r.status_code, r.text[:300])
        raise VoiceError(502, "Couldn't start the voice session. Please try again.")
    call_id = (r.headers.get("location") or "").rstrip("/").split("/")[-1]
    if not call_id:
        if hold:
            await chat_billing.release(hold)
        raise VoiceError(502, "Voice session started without an id.")
    call = Call(call_id=call_id, ctx=ctx, privileged=privileged, hold=hold, hold_credits=hold_credits)
    CALLS[call_id] = call
    call.task = asyncio.create_task(_sideband(call, key))
    return {"sdp": r.text, "call_id": call_id, "model": MODEL, "max_seconds": MAX_SECONDS}


async def hangup(call_id: str, user_id: str) -> bool:
    call = CALLS.get(call_id)
    if not call or call.ctx.user_id != user_id:
        return False
    await _hangup(call)
    return True


async def _hangup(call: Call) -> None:
    try:
        async with httpx.AsyncClient(timeout=10) as c:
            await c.post(f"{OPENAI}/realtime/calls/{call.call_id}/hangup", headers={"Authorization": f"Bearer {_key()}"})
    except Exception as e:
        logger.warning("hangup %s failed: %s", call.call_id, e)


async def _save(call: Call, role: str, text: str) -> None:
    text = (text or "").strip()
    if not text or not call.ctx.chat_id:
        return
    try:
        async with async_session_factory() as s:
            s.add(ResonantChatMessage(chat_id=uuid.UUID(call.ctx.chat_id), role=role, content=text,
                                      ai_provider="voice" if role == "assistant" else None,
                                      meta_data={"voice": True, "call_id": call.call_id}))
            await s.commit()
    except Exception as e:
        logger.warning("voice transcript save failed: %s", e)
    await tools.ingest(call.ctx, text, role=role)


async def _charge(call: Call, ws, usage: Dict[str, Any]) -> None:
    """Record usage; when the hold is nearly used, settle it and take a new one (or end the call)."""
    if call.privileged:
        return
    call.usages.append(usage)
    call.spent += await _quote(usage)
    if call.spent < call.hold_credits * 0.9:
        return
    try:
        await chat_billing.settle(call.hold, call.usages)
        call.usages, call.spent, call.hold = [], 0, None
        call.hold, call.hold_credits = await _reserve(call.ctx.user_id)
    except chat_billing.InsufficientCredits:
        await ws.send(json.dumps({"type": "response.create", "response": {
            "instructions": "Tell the user in one short sentence that their credits have run out, so the call ends now, "
                            "and they can top up on the billing page."}}))
        await asyncio.sleep(6)
        await _hangup(call)
    except Exception as e:
        logger.error("voice billing roll-over failed for %s: %s", call.call_id, e)


async def _sideband(call: Call, key: str) -> None:
    url = f"wss://api.openai.com/v1/realtime?call_id={call.call_id}"
    try:
        async with websockets.connect(url, additional_headers={"Authorization": f"Bearer {key}"}, max_size=None) as ws:
            deadline = call.started + MAX_SECONDS
            while True:
                timeout = deadline - time.time()
                if timeout <= 0:
                    await _hangup(call)
                    break
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=timeout)
                except asyncio.TimeoutError:
                    await _hangup(call)
                    break
                ev = json.loads(raw)
                t = ev.get("type", "")
                if t == "conversation.item.input_audio_transcription.completed":
                    text = ev.get("transcript") or ""
                    call.ctx.last_user_text = text
                    asyncio.create_task(_save(call, "user", text))
                    if ev.get("usage"):
                        u = ev["usage"]
                        await _charge(call, ws, {"kind": "llm", "provider": "openai", "model": TRANSCRIBE_MODEL,
                                                 "prompt_tokens": int(u.get("input_tokens", 0) or 0),
                                                 "completion_tokens": int(u.get("output_tokens", 0) or 0)})
                elif t == "conversation.item.done" and (ev.get("item") or {}).get("role") == "user":
                    typed = " ".join(c.get("text", "") for c in (ev["item"].get("content") or [])
                                     if c.get("type") == "input_text").strip()
                    if typed:  # typed into the chat during a call (speech arrives as a transcription event)
                        call.ctx.last_user_text = typed
                        asyncio.create_task(_save(call, "user", typed))
                elif t in ("response.output_audio_transcript.done", "response.audio_transcript.done"):
                    asyncio.create_task(_save(call, "assistant", ev.get("transcript") or ""))
                elif t == "response.function_call_arguments.done":
                    try:
                        args = json.loads(ev.get("arguments") or "{}")
                    except json.JSONDecodeError:
                        args = {}
                    output = await tools.execute(ev.get("name", ""), args, call.ctx)
                    await ws.send(json.dumps({"type": "conversation.item.create", "item": {
                        "type": "function_call_output", "call_id": ev.get("call_id"), "output": output}}))
                    call.pending_tool_output = True
                elif t == "response.done":
                    usage = (ev.get("response") or {}).get("usage")
                    if usage:
                        await _charge(call, ws, {"kind": "realtime", "model": MODEL, "usage": usage})
                    if call.pending_tool_output:
                        call.pending_tool_output = False
                        await ws.send(json.dumps({"type": "response.create"}))
                elif t == "error":
                    logger.warning("realtime error on %s: %s", call.call_id, ev.get("error"))
    except websockets.ConnectionClosed:
        pass
    except Exception as e:
        logger.error("voice sideband %s crashed: %s", call.call_id, e)
        await _hangup(call)
    finally:
        call.ended = True
        CALLS.pop(call.call_id, None)
        if call.hold:
            try:
                if call.usages:
                    await chat_billing.settle(call.hold, call.usages)
                else:
                    await chat_billing.release(call.hold)
            except Exception as e:
                logger.error("voice final settle failed for %s: %s", call.call_id, e)
        logger.info("voice call %s ended after %ds, %d tool actions", call.call_id, int(time.time() - call.started),
                    len(call.ctx.actions))
