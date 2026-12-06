"""Text chat: one model, one prompt, RG memory, and a tool loop. Streams tokens as they arrive."""
from __future__ import annotations

import json
import logging
from typing import Any, AsyncIterator, Dict, List, Optional

from rg_llm.models import LLMRequest, StreamEventType

from ..domain.provider.facade import _ALIASES, _llm_client
from . import prompt, tools

logger = logging.getLogger(__name__)
MAX_ROUNDS = 6


def collapse_repeat(text: str) -> str:
    """gpt-5.4-mini sometimes emits its whole answer twice in one stream (seen at any temperature).
    If the text is one block repeated back to back, keep it once."""
    t = text.strip()
    if len(t) < 80:
        return t
    head = t[:60]
    p = t.find(head, 1)
    while p != -1:
        if t[:p].strip() == t[p:].strip():
            return t[:p].strip()
        p = t.find(head, p + 1)
    return t


async def run(
    message: str,
    history: List[Dict[str, str]],
    ctx: tools.ToolContext,
    *,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    user_keys: Optional[Dict[str, str]] = None,
    memory_scope: str = "all",
    tz: Optional[str] = None,
    images: Optional[List[Dict[str, Any]]] = None,
) -> AsyncIterator[Dict[str, Any]]:
    """Yields {"type": "chunk", "content"} | {"type": "tool", "name", "status"} | {"type": "done", "content", "provider", "model"}
    | {"type": "error", "error"}."""
    memories = await tools.recall(ctx, message, scope=memory_scope)
    system = prompt.build_instructions(memories, tz=tz, autonomy=ctx.autonomy)
    user_content: Any = message
    if images:
        user_content = [{"type": "text", "text": message}] + [
            {"type": "image_url", "image_url": {"url": f"data:{im.get('type') or 'image/png'};base64,{im.get('data')}"}}
            for im in images if im.get("data")]
    messages: List[Dict[str, Any]] = [{"role": "system", "content": system}, *history, {"role": "user", "content": user_content}]
    norm = _ALIASES.get((provider or "").lower(), (provider or "").lower()) or None
    keys = {k: v for k, v in (user_keys or {}).items() if not k.startswith("__")} or None

    # The user's own local model (Ollama / LM Studio) through the gateway's tunnel to their browser. Local models
    # get the same prompt, memory and history, but no tools.
    if norm in ("local", "codellama", "ollama"):
        from ..domain.provider.facade import _stream_local
        out = ""
        try:
            async for ev in _stream_local(messages, model or "", ctx.user_id):
                if ev.get("type") == "chunk" and ev.get("content"):
                    out += ev["content"]
                    yield {"type": "chunk", "content": ev["content"]}
        except Exception as e:
            yield {"type": "error", "error": f"Local model unavailable: {str(e)[:200]}"}
            return
        yield {"type": "done", "content": collapse_repeat(out), "provider": "local", "model": model or "local"}
        return

    text, final_text, used_provider, used_model = "", "", "", ""
    for _round in range(MAX_ROUNDS):
        req = LLMRequest(messages=messages, provider=norm, model=model or "", temperature=0.6, max_tokens=4096,
                         tools=tools.chat_tools(), tool_choice="auto", stream=True, user_id=ctx.user_id)
        calls, round_text = [], ""
        try:
            async for ev in _llm_client.stream(req, user_keys=keys):
                if ev.event == StreamEventType.CHUNK and ev.content:
                    round_text += ev.content
                    yield {"type": "chunk", "content": ev.content}
                elif ev.event == StreamEventType.TOOL_CALLS:
                    calls = ev.tool_calls
                elif ev.event == StreamEventType.PROVIDER:
                    used_provider = ev.provider or used_provider
                elif ev.event == StreamEventType.DONE:
                    used_provider = ev.provider or used_provider
                    used_model = ev.model or used_model
                elif ev.event == StreamEventType.ERROR:
                    raise RuntimeError(ev.error or "model error")
        except Exception as e:
            logger.error("assistant model call failed: %s", e)
            yield {"type": "error", "error": "The AI model is unavailable right now. Please try again in a moment."}
            return
        text += round_text
        if not calls:
            final_text = round_text
            break
        messages.append({"role": "assistant", "content": round_text or None, "tool_calls": [
            {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments or "{}"}} for c in calls]})
        for c in calls:
            try:
                args = json.loads(c.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            yield {"type": "tool", "name": c.name, "status": "running"}
            n_ui = len(ctx.ui_actions)
            result = await tools.execute(c.name, args, ctx)
            for action in ctx.ui_actions[n_ui:]:
                yield {"type": "ui", "action": action}
            yield {"type": "tool", "name": c.name, "status": "failed" if result.startswith(("FAILED", "NOT DONE")) else "done"}
            messages.append({"role": "tool", "tool_call_id": c.id, "content": result})
        if round_text:
            text += "\n\n"
            yield {"type": "chunk", "content": "\n\n"}
    else:
        text += "\n\n(I stopped after several tool steps; tell me if you want me to continue.)"
    # Text written before a tool call is usually a draft the model rewrites after the result: keep only the
    # final answer (the UI replaces the streamed text with this on "done").
    yield {"type": "done", "content": collapse_repeat(final_text or text), "provider": used_provider, "model": used_model}
