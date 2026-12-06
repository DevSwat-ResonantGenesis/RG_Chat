"""Tools the model calls itself (text and voice), executed server-side as the verified user.

Every call runs with the caller's identity from the gateway (x-user-id), never from model arguments.
Changing actions (create/update/delete/run/stop/schedule an agent) need confirmed=true AND a user
confirmation as the latest user message; otherwise they return NOT DONE and nothing happens.
"""
from __future__ import annotations

import json
import logging
import os
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import httpx

logger = logging.getLogger(__name__)

MEMORY_URL = os.getenv("MEMORY_SERVICE_URL", "http://memory_service:8000")
AGENTS_URL = os.getenv("AGENT_ENGINE_URL", "http://agent_engine_service:8000")
DEFAULT_AGENT_PROVIDER = os.getenv("ASSISTANT_AGENT_PROVIDER", "openai")
DEFAULT_AGENT_MODEL = os.getenv("ASSISTANT_AGENT_MODEL", "gpt-5.4-mini")
MAX_RESULT_CHARS = 6000

# A user message that confirms the action just proposed ("yes", "yes, do it", "go ahead and delete it").
_CONFIRM = re.compile(
    r"^\W*(y|ya|yah|yea|yeah|yeh|yep|yup|yes+|ies|yees|jes|ok|okay|okey|k|sure|alright|all right|confirm(ed)?|affirmative|"
    r"do it|go|go ahead|go for it|please do|please|run it|build it|create it|make it|delete it|remove it|start it|stop it|"
    r"schedule it|send it|type it|let'?s do it|let'?s go|sounds good|absolutely|definitely|correct|that'?s right|right|"
    r"si|sí|da|ja|oui|так|да|uh[- ]?huh|mm[- ]?hmm)\b", re.I)
_NEGATION = re.compile(r"\b(no|not|don'?t|do not|stop|cancel|wait|never|nope)\b", re.I)

# Shell commands that only read: run without asking (each part of a pipeline must be read-only, no redirection).
_READ_ONLY = {"ls", "pwd", "ps", "df", "du", "whoami", "uname", "cat", "head", "tail", "grep", "egrep", "rg", "wc", "which",
              "where", "echo", "date", "uptime", "hostname", "id", "pgrep", "sw_vers", "system_profiler", "top", "env",
              "printenv", "file", "stat", "tree", "sort", "uniq", "cut", "awk", "sed", "less", "more", "type", "lsof",
              "ifconfig", "ip", "netstat", "free", "vm_stat", "defaults", "mdfind", "find", "git", "brew", "python3",
              "node", "npm", "pip", "pip3", "claude"}
_GIT_READ = {"status", "log", "diff", "show", "branch", "remote", "rev-parse", "describe", "tag", "config"}
_TOOL_READ = {"brew": {"list", "info", "search", "--version"}, "npm": {"ls", "list", "view", "-v", "--version"},
              "pip": {"list", "show", "--version"}, "pip3": {"list", "show", "--version"}, "python3": {"--version", "-V"},
              "node": {"--version", "-v"}, "claude": {"--version", "-v"}, "defaults": {"read"}}


def is_read_only_command(cmd: str) -> bool:
    if not cmd or re.search(r"[<>`]|\$\(|\bsudo\b|\brm\b|\bmv\b|\bchmod\b|\bkill", cmd):
        return False
    for part in re.split(r"\|\||&&|;|\|", cmd):
        words = part.strip().split()
        if not words:
            continue
        head = words[0].split("/")[-1]
        if head not in _READ_ONLY:
            return False
        if head == "git" and (len(words) < 2 or words[1] not in _GIT_READ):
            return False
        if head in _TOOL_READ and (len(words) < 2 or words[1] not in _TOOL_READ[head]):
            return False
        if head == "find" and re.search(r"-(delete|exec|ok|fprint)", part):
            return False
        if head == "sed" and re.search(r"\s-i", part):
            return False
    return True


@dataclass
class ToolContext:
    user_id: str
    org_id: str
    chat_id: Optional[str] = None
    role: str = "user"
    last_user_text: str = ""            # the user's latest message (text) or utterance (voice)
    tavily_key: Optional[str] = None    # BYOK search key, if the user has one
    actions: List[Dict[str, Any]] = field(default_factory=list)  # what changed, for the UI / audit
    ui_actions: List[Dict[str, Any]] = field(default_factory=list)  # screen actions for the browser (open_ui)
    media: List[Dict[str, Any]] = field(default_factory=list)       # what media tools made (for the regenerate card)
    source: str = "user"   # "claude-code" when relayed by a Claude Code session (rg_ask)
    autonomy: Dict[str, bool] = field(default_factory=dict)  # the user's "do this without asking" permissions

    def headers(self) -> Dict[str, str]:
        return {"x-user-id": self.user_id, "x-org-id": self.org_id, "x-user-role": self.role,
                "Content-Type": "application/json"}


# Autonomy: what the user lets the assistant do without asking. Deleting always asks.
AUTONOMY_KEYS = ["agents", "computer", "browser", "platform", "claude_code_requests"]
ALWAYS_ASK = {"delete_agent"}


def _autonomy_category(name: str, args: Dict[str, Any]) -> Optional[str]:
    if name in ("create_agent", "update_agent", "run_agent", "stop_agent_run", "schedule_agent"):
        return "agents"
    if name in ("computer_run", "computer_claude_code", "computer_terminal"):
        return "computer"
    if name == "computer_browser":
        return "browser"
    if name == "call_platform":
        return None if str(args.get("method", "")).upper() == "DELETE" else "platform"
    return None


def allowed_without_asking(name: str, args: Dict[str, Any], ctx: "ToolContext") -> bool:
    if name in ALWAYS_ASK:
        return False
    cat = _autonomy_category(name, args)
    if not cat or not ctx.autonomy.get(cat):
        return False
    if ctx.source == "claude-code" and not ctx.autonomy.get("claude_code_requests"):
        return False
    return True


async def load_autonomy(user_id: str) -> Dict[str, bool]:
    try:
        from ..db import async_session_factory
        from ..models import AssistantSettings
        async with async_session_factory() as s:
            row = await s.get(AssistantSettings, uuid.UUID(user_id))
            return {k: bool(v) for k, v in (row.autonomy or {}).items() if k in AUTONOMY_KEYS} if row else {}
    except Exception:
        return {}


def is_confirmation(text: str) -> bool:
    """The user's latest message confirms the proposed action: an affirmative opener (speech-to-text spellings
    such as "Ies." included) and no negation."""
    t = (text or "").strip()
    return bool(_CONFIRM.match(t)) and not _NEGATION.search(t.split(",")[0])


# ── specs ───────────────────────────────────────────────────────────────────────────────────────

def _obj(props: Dict[str, Any], required: Optional[List[str]] = None) -> Dict[str, Any]:
    return {"type": "object", "properties": props, "required": required or []}


_CONFIRMED = {"type": "boolean", "description": "true only after the user explicitly said yes to this exact action"}
_SCHEDULE = {"type": "object", "description": "When it runs: cron (5 fields, UTC, e.g. '0 8 * * 1' = Mondays 08:00) "
             "or interval_seconds", "properties": {"cron": {"type": "string"}, "interval_seconds": {"type": "integer"}}}

SPECS: List[Dict[str, Any]] = [
    {"name": "web_search", "description": "Search the web for current information (news, prices, weather, releases, facts that change).",
     "parameters": _obj({"query": {"type": "string"}, "news": {"type": "boolean", "description": "true for recent news"}}, ["query"])},
    {"name": "read_url", "description": "Fetch and read a web page (full text) when a search snippet isn't enough.",
     "parameters": _obj({"url": {"type": "string"}}, ["url"])},
    {"name": "memory_search", "description": "Search this user's long-term memory (all earlier conversations) for something specific.",
     "parameters": _obj({"query": {"type": "string"}}, ["query"])},
    {"name": "remember", "description": "Save a fact the user explicitly asked you to remember.",
     "parameters": _obj({"fact": {"type": "string"}}, ["fact"])},
    {"name": "list_agents", "description": "List the user's agents (id, name, status, schedule).", "parameters": _obj({})},
    {"name": "agent_details", "description": "One agent's configuration, schedules and recent runs.",
     "parameters": _obj({"agent_id": {"type": "string"}}, ["agent_id"])},
    {"name": "agent_tool_catalog", "description": "Tools an agent can be given (names and what they do). Check before create_agent.",
     "parameters": _obj({"search": {"type": "string", "description": "optional filter, e.g. 'email' or 'search'"}})},
    {"name": "create_agent", "description": "Create a new agent (after the user confirmed the plan). Optionally schedule it in the same call.",
     "parameters": _obj({"name": {"type": "string"}, "goal": {"type": "string", "description": "what ONE run does (no recurrence words)"},
                         "instructions": {"type": "string", "description": "optional extra system instructions for the agent"},
                         "tools": {"type": "array", "items": {"type": "string"}, "description": "agent tool ids from agent_tool_catalog "
                                   "(e.g. web_search, fetch_url, memory_write), not your own chat tools"},
                         "schedule": _SCHEDULE, "confirmed": _CONFIRMED}, ["name", "goal", "tools", "confirmed"])},
    {"name": "update_agent", "description": "Change an agent's name, goal, instructions, tools or status (active/paused).",
     "parameters": _obj({"agent_id": {"type": "string"}, "name": {"type": "string"}, "goal": {"type": "string"},
                         "instructions": {"type": "string"}, "tools": {"type": "array", "items": {"type": "string"}},
                         "status": {"type": "string", "enum": ["active", "paused"]}, "confirmed": _CONFIRMED},
                        ["agent_id", "confirmed"])},
    {"name": "delete_agent", "description": "Delete an agent permanently.",
     "parameters": _obj({"agent_id": {"type": "string"}, "confirmed": _CONFIRMED}, ["agent_id", "confirmed"])},
    {"name": "run_agent", "description": "Start one run of an agent now (uses credits).",
     "parameters": _obj({"agent_id": {"type": "string"}, "goal": {"type": "string", "description": "optional goal for this run; default = the agent's goal"},
                         "confirmed": _CONFIRMED}, ["agent_id", "confirmed"])},
    {"name": "stop_agent_run", "description": "Stop a running agent run.",
     "parameters": _obj({"run_id": {"type": "string"}, "confirmed": _CONFIRMED}, ["run_id", "confirmed"])},
    {"name": "schedule_agent", "description": "Add a schedule to an existing agent.",
     "parameters": _obj({"agent_id": {"type": "string"}, "schedule": _SCHEDULE, "goal": {"type": "string"},
                         "confirmed": _CONFIRMED}, ["agent_id", "schedule", "confirmed"])},
    {"name": "agent_runs", "description": "Recent runs of an agent with status and result summary.",
     "parameters": _obj({"agent_id": {"type": "string"}}, ["agent_id"])},
]
# Media models users can pick (prices from RG_Billing pricing.yaml; "openai" = the platform's OpenAI image model).
MEDIA_MODELS: Dict[str, List[Dict[str, str]]] = {
    "image": [{"id": "openai", "label": "OpenAI Image (default)"},
              {"id": "fal-ai/flux/schnell", "label": "Flux Schnell (fast, cheapest)"},
              {"id": "fal-ai/flux/dev", "label": "Flux Dev"},
              {"id": "fal-ai/flux-pro/v1.1", "label": "Flux Pro 1.1"},
              {"id": "fal-ai/recraft/v3/text-to-image", "label": "Recraft v3"},
              {"id": "fal-ai/ideogram/v3", "label": "Ideogram v3"}],
    "video": [{"id": "fal-ai/kling-video/v3/standard/text-to-video", "label": "Kling v3 (default)"},
              {"id": "fal-ai/minimax/hailuo-02/standard/text-to-video", "label": "Hailuo-02 (cheapest)"},
              {"id": "fal-ai/veo3/fast", "label": "Veo 3 Fast"},
              {"id": "fal-ai/kling-video/v2.1/master/text-to-video", "label": "Kling 2.1 Master (premium)"}],
    "music": [{"id": "fal-ai/minimax-music/v2.6", "label": "MiniMax Music"}],
    "speech": [{"id": "tts-1", "label": "Standard voice"}, {"id": "tts-1-hd", "label": "HD voice"}],
}
MEDIA_KIND = {"create_image": "image", "create_video": "video", "create_music": "music", "create_speech": "speech"}

SPECS += [
    {"name": "create_image", "description": "Generate an image from a description (uses credits). Default model unless the user names one.",
     "parameters": _obj({"prompt": {"type": "string"}, "model": {"type": "string", "enum": [m["id"] for m in MEDIA_MODELS["image"]]}},
                        ["prompt"])},
    {"name": "create_video", "description": "Generate a short video from a description (uses credits; takes a minute or two). "
     "If it returns a video_id that is still processing, call again with video_id to check.",
     "parameters": _obj({"prompt": {"type": "string"}, "aspect_ratio": {"type": "string", "enum": ["landscape", "portrait", "square"]},
                         "model": {"type": "string", "enum": [m["id"] for m in MEDIA_MODELS["video"]]},
                         "video_id": {"type": "string"}}, ["prompt"])},
    {"name": "create_music", "description": "Generate a short music track from a description (uses credits).",
     "parameters": _obj({"prompt": {"type": "string"}}, ["prompt"])},
    {"name": "create_speech", "description": "Turn text into spoken audio (uses credits).",
     "parameters": _obj({"text": {"type": "string"}, "voice": {"type": "string", "enum": ["alloy", "echo", "fable", "onyx", "nova", "shimmer"]}},
                        ["text"])},
]
MEDIA_TOOLS = {"create_image": "generate_image", "create_video": "generate_video", "create_music": "generate_music",
               "create_speech": "generate_audio"}

GATEWAY_URL = os.getenv("GATEWAY_URL", "http://gateway:8000")
SPECS += [
    {"name": "computer_status", "description": "Check whether the user's computer is connected through the Resonant app, and what it can do.",
     "parameters": _obj({})},
    {"name": "computer_run", "description": "Run a shell command on the user's computer (Resonant app). Say the exact command first and "
     "wait for their yes (confirmed=true). Prefer read-only commands; never destructive ones without spelling out the effect.",
     "parameters": _obj({"command": {"type": "string"}, "cwd": {"type": "string"}, "confirmed": _CONFIRMED}, ["command", "confirmed"])},
    {"name": "computer_claude_code", "description": "Give a coding task to Claude Code on the user's computer (runs `claude -p` in a folder "
     "and returns its answer). Confirm the task and folder first (confirmed=true).",
     "parameters": _obj({"prompt": {"type": "string"}, "cwd": {"type": "string"},
                         "session_id": {"type": "string", "description": "resume this Claude Code session (from computer_claude_sessions)"},
                         "continue_latest": {"type": "boolean", "description": "continue the most recent session in cwd"},
                         "confirmed": _CONFIRMED}, ["prompt", "confirmed"])},
    {"name": "computer_claude_sessions", "description": "List recent Claude Code sessions on the user's computer (id, folder, "
     "last used, first message) so one can be resumed with computer_claude_code(session_id=...).",
     "parameters": _obj({"limit": {"type": "integer"}})},
    {"name": "computer_browser", "description": "Drive the browser on the user's computer: open a page, read it, screenshot it, "
     "click (selector/text/label), type a value, or fill a password from the computer's local vault by its name (the value "
     "never reaches you). click / type / fill_secret need the user's yes first (confirmed=true).",
     "parameters": _obj({"action": {"type": "string", "enum": ["open", "read", "screenshot", "click", "type", "fill_secret"]},
                         "url": {"type": "string"}, "selector": {"type": "string"}, "text": {"type": "string"},
                         "label": {"type": "string"}, "value": {"type": "string"}, "secret": {"type": "string"},
                         "submit": {"type": "boolean"}, "confirmed": _CONFIRMED}, ["action"])},
    {"name": "computer_claude_read", "description": "Read the latest messages of a Claude Code session on the user's computer "
     "(e.g. after typing into it with computer_terminal), to see its reply.",
     "parameters": _obj({"session_id": {"type": "string"}, "last": {"type": "integer"}}, ["session_id"])},
    {"name": "computer_open", "description": "Open a website in the user's normal browser, or open an app (e.g. 'ChatGPT', "
     "'Safari', 'Visual Studio Code') on their computer.",
     "parameters": _obj({"url": {"type": "string"}, "app": {"type": "string"}})},
    {"name": "computer_terminal", "description": "The user's Terminal (macOS). action=open: open a new Terminal window running a "
     "command in a folder (e.g. `claude --resume <session_id>` to open that Claude Code session interactively). action=type: type "
     "text into the front Terminal/iTerm window and press Enter (reaches whatever runs there, e.g. an open Claude Code "
     "session); type needs the user's yes first (confirmed=true).",
     "parameters": _obj({"action": {"type": "string", "enum": ["open", "type"]}, "command": {"type": "string"},
                         "cwd": {"type": "string"}, "text": {"type": "string"}, "enter": {"type": "boolean"},
                         "confirmed": _CONFIRMED}, ["action"])},
    {"name": "computer_vault_names", "description": "Names of the secrets stored in the user's local vault (values are never shown).",
     "parameters": _obj({})},
    {"name": "computer_screenshot", "description": "Take a screenshot of the user's computer screen when they ask to see it.",
     "parameters": _obj({})},
    {"name": "computer_local_models", "description": "List the local AI models (Ollama / LM Studio) on the user's computer.",
     "parameters": _obj({})},
]
COMPUTER_ACTIONS = {"computer_claude_read": "claude.read", "computer_open": "desktop.open", "computer_vault_names": "vault.names", "computer_claude_sessions": "claude.sessions", "computer_status": "system.info", "computer_run": "shell.run", "computer_claude_code": "claude.run",
                    "computer_screenshot": "screen.capture", "computer_local_models": "llm.models"}

UI_PANELS = ["agents", "agent", "memory", "terminal", "code", "preview", "visualizer", "state_physics"]
UI_PAGES = {
    "agents": "/agents", "agent_templates": "/agent-templates", "run_history": "/execution-history",
    "integrations": "/integrations", "billing": "/billing", "usage": "/usage", "settings": "/settings",
    "api_keys": "/settings/api-keys", "profile": "/profile", "teams": "/teams", "marketplace": "/marketplace",
    "workflow_designer": "/workflow-designer", "ide": "/ide", "code_visualizer": "/code-visualizer",
    "memory": "/resonant-memory", "dashboard": "/dashboard", "help": "/help", "chat_settings": "/settings/resonant-chat",
}
SPECS += [
    {"name": "open_ui", "description": "Open something on the user's screen. Prefer a split-view panel (opens next to the chat and "
     "keeps a voice call going): panel=agents|agent|memory|terminal|code|preview|visualizer|state_physics (agent needs agent_id). "
     "Use page=<name> only when they ask to go to a page: " + ", ".join(UI_PAGES) + ".",
     "parameters": _obj({"panel": {"type": "string", "enum": UI_PANELS}, "page": {"type": "string", "enum": list(UI_PAGES)},
                         "agent_id": {"type": "string"}, "close": {"type": "boolean", "description": "close the split view"}})},
    {"name": "platform_api", "description": "Find platform API endpoints you can call for the user with call_platform (agents, runs, "
     "schedules, teams, webhooks, memory, notifications, profile, settings, credits/usage). Search by keywords.",
     "parameters": _obj({"search": {"type": "string"}, "service": {"type": "string", "description": "optional: agents|memory|"
                         "notifications|user|chat|billing|auth"}}, ["search"])},
    {"name": "call_platform", "description": "Call a platform endpoint found with platform_api, as the user (their permissions). "
     "GET runs immediately; POST/PUT/PATCH/DELETE change things and need the user's explicit yes first (confirmed=true).",
     "parameters": _obj({"service": {"type": "string"}, "method": {"type": "string", "enum": ["GET", "POST", "PUT", "PATCH", "DELETE"]},
                         "path": {"type": "string", "description": "the path with parameters filled in, e.g. /agents/123/sessions"},
                         "query": {"type": "object"}, "body": {"type": "object"}, "confirmed": _CONFIRMED},
                        ["service", "method", "path"])},
]
NEEDS_CONFIRMATION = {"create_agent", "update_agent", "delete_agent", "run_agent", "stop_agent_run", "schedule_agent",
                      "computer_run", "computer_claude_code"}


def chat_tools() -> List[Dict[str, Any]]:
    """OpenAI chat-completions format (the unified client converts for Anthropic/Gemini)."""
    return [{"type": "function", "function": s} for s in SPECS]


def realtime_tools() -> List[Dict[str, Any]]:
    """OpenAI Realtime session format."""
    return [{"type": "function", **s} for s in SPECS]


# ── memory helpers (also used to build the prompt) ──────────────────────────────────────────────

async def recall(ctx: ToolContext, query: str, limit: int = 8, scope: str = "all") -> List[str]:
    """Dated memory lines for the prompt. scope: all (every conversation) | chat (this one) | off."""
    if scope == "off" or not query.strip():
        return []
    body = {"query": query[:2000], "user_id": ctx.user_id, "org_id": ctx.org_id, "limit": limit,
            "as_of": datetime.now(timezone.utc).isoformat()}
    if scope == "chat" and ctx.chat_id:
        body["session_id"] = ctx.chat_id
    try:
        async with httpx.AsyncClient(timeout=20) as c:
            r = await c.post(f"{MEMORY_URL}/memory/hash-sphere/extract", json=body)
        mems = r.json().get("memories", []) if r.status_code == 200 else []
    except Exception as e:
        logger.warning("memory recall failed: %s", e)
        return []
    return [f"- [{(m.get('timestamp') or '')[:10]}] {(m.get('content') or '')[:800]}" for m in mems if m.get("content")]


async def ingest(ctx: ToolContext, content: str, role: str, source: str = "resonant-chat") -> None:
    if not content.strip():
        return
    try:
        async with httpx.AsyncClient(timeout=30) as c:
            await c.post(f"{MEMORY_URL}/memory/ingest", json={
                "user_id": ctx.user_id, "org_id": ctx.org_id, "chat_id": ctx.chat_id, "source": source,
                "content": content[:8000], "metadata": {"role": role}})
    except Exception as e:
        logger.warning("memory ingest failed: %s", e)


# ── executors ───────────────────────────────────────────────────────────────────────────────────

def _clip(obj: Any) -> str:
    s = obj if isinstance(obj, str) else json.dumps(obj, default=str)
    return s if len(s) <= MAX_RESULT_CHARS else s[:MAX_RESULT_CHARS] + "…(truncated)"


async def _agents(ctx: ToolContext, method: str, path: str, body: Optional[Dict[str, Any]] = None) -> Any:
    async with httpx.AsyncClient(timeout=60) as c:
        r = await c.request(method, f"{AGENTS_URL}/agents{path}", headers=ctx.headers(), json=body)
    try:
        data = r.json()
    except Exception:
        data = {"text": r.text[:500]}
    if r.status_code >= 400:
        detail = data.get("detail") or data.get("error") or data if isinstance(data, dict) else data
        raise ToolError(f"agent service returned {r.status_code}: {str(detail)[:300]}")
    return data


class ToolError(Exception):
    pass


_TOOL_ALIASES = {"read_url": "fetch_url", "memory_search": "memory_read", "remember": "memory_write",
                 "search": "web_search", "browse": "fetch_url", "email": "send_email"}


async def _valid_agent_tools(ctx: ToolContext, names: Optional[List[str]]) -> Optional[List[str]]:
    """Map chat tool names to agent tool ids and reject names agents don't have (an agent with a bogus
    tool fails on its first run)."""
    if not names:
        return None
    catalog = {t.get("id") or t.get("name") for t in await _agents(ctx, "GET", "/available-tools")}
    mapped = list(dict.fromkeys(_TOOL_ALIASES.get(n, n) for n in names))
    unknown = [n for n in mapped if n not in catalog]
    if unknown:
        raise ToolError(f"unknown agent tools {unknown}; use names from agent_tool_catalog")
    return mapped


def _media_url(result: Any) -> Optional[str]:
    if isinstance(result, dict):
        for k in ("image_url", "video_url", "audio_url", "music_url", "url"):
            if isinstance(result.get(k), str) and result[k]:
                return result[k]
        for v in result.values():
            u = _media_url(v)
            if u:
                return u
    return None


async def _host_media(ctx: ToolContext, result: Any) -> Any:
    """Replace inline data: URLs (base64 images/audio) with a short owner-only link the model can show."""
    import base64
    if isinstance(result, dict):
        return {k: await _host_media(ctx, v) for k, v in result.items()}
    if isinstance(result, list):
        return [await _host_media(ctx, v) for v in result]
    if isinstance(result, str) and result.startswith("data:") and ";base64," in result[:80]:
        header, b64 = result.split(",", 1)
        mime = header[5:].split(";")[0] or "application/octet-stream"
        from ..db import async_session_factory
        from ..models import ChatMedia
        async with async_session_factory() as s:
            m = ChatMedia(user_id=uuid.UUID(ctx.user_id), mime=mime, data=base64.b64decode(b64))
            s.add(m)
            await s.commit()
            return f"/api/resonant-chat/media/{m.id}"
    return result


def _agent_brief(a: Dict[str, Any]) -> Dict[str, Any]:
    return {k: a.get(k) for k in ("id", "name", "status", "description", "model", "tools", "created_at") if a.get(k) is not None}


async def _schedule(ctx: ToolContext, agent_id: str, schedule: Dict[str, Any], goal: str, name: str) -> Dict[str, Any]:
    body: Dict[str, Any] = {"name": name[:80], "goal": goal}
    if schedule.get("cron"):
        body["cron_expression"] = schedule["cron"]
    elif schedule.get("interval_seconds"):
        body["interval_seconds"] = int(schedule["interval_seconds"])
    else:
        raise ToolError("schedule needs cron or interval_seconds")
    return await _agents(ctx, "POST", f"/{agent_id}/schedules", body)


async def execute(name: str, args: Dict[str, Any], ctx: ToolContext) -> str:
    """Run one tool; always returns text for the model (errors included), never raises."""
    try:
        mutating = (name in NEEDS_CONFIRMATION or (name == "call_platform" and str(args.get("method", "GET")).upper() != "GET")
                    or (name == "computer_browser" and args.get("action") in ("click", "type", "fill_secret"))
                    or (name == "computer_terminal" and args.get("action") == "type"))
        if name == "computer_run" and is_read_only_command(str(args.get("command") or "")):
            mutating = False  # reading (ps, ls, df, git status...) doesn't need a yes
        if mutating and allowed_without_asking(name, args, ctx):
            pass  # the user allowed this kind of change without asking (Settings > autonomy)
        elif mutating and not (args.get("confirmed") is True and is_confirmation(ctx.last_user_text)):
            if ctx.source == "claude-code":
                return ("NOT DONE: this request came from a Claude Code session, which can't approve actions. Say that the "
                        "user must approve it themselves in their Resonant Genesis chat.")
            return ("NOT DONE: this action needs the user's explicit confirmation. Tell them exactly what you will do "
                    "and ask them to confirm; call again with confirmed=true only after their next message says yes.")
        result = await _run(name, args, ctx)
        if mutating and not str(result).startswith(("FAILED", "NOT DONE")):
            ctx.actions.append({"tool": name, "args": {k: v for k, v in args.items() if k != "confirmed"}, "ok": True})
        return _clip(result)
    except ToolError as e:
        return f"FAILED: {e}"
    except Exception as e:
        logger.exception("tool %s failed", name)
        return f"FAILED: {type(e).__name__}: {str(e)[:200]}"


async def _run(name: str, a: Dict[str, Any], ctx: ToolContext) -> Any:
    if name == "web_search":
        from ..services.web_search import web_search as svc
        results = await svc.search(a["query"], max_results=6, search_type="news" if a.get("news") else "general",
                                   tavily_key=ctx.tavily_key)
        return [{"title": r.title, "url": r.url, "snippet": (r.snippet or "")[:500],
                 **({"date": r.published_date} if getattr(r, "published_date", None) else {})} for r in results] or "no results"
    if name == "read_url":
        async with httpx.AsyncClient(timeout=60) as c:
            r = await c.post(f"{AGENTS_URL}/agents/tools/execute", headers=ctx.headers(),
                             json={"tool_name": "fetch_url", "tool_input": {"url": a["url"]}, "user_id": ctx.user_id})
        return r.json() if r.status_code == 200 else f"could not read the page ({r.status_code})"
    if name == "memory_search":
        return await recall(ctx, a["query"], limit=10) or "nothing found in memory"
    if name == "remember":
        await ingest(ctx, a["fact"], role="user", source="user-note")
        return "saved to memory"
    if name == "list_agents":
        agents = await _agents(ctx, "GET", "/")
        return [_agent_brief(x) for x in agents] if agents else "the user has no agents yet"
    if name == "agent_details":
        aid = a["agent_id"]
        agent = await _agents(ctx, "GET", f"/{aid}")
        out: Dict[str, Any] = {"agent": {k: agent.get(k) for k in ("id", "name", "status", "description", "system_prompt",
                                                                    "model", "provider", "tools") if k in agent}}
        for key, path in (("schedules", f"/{aid}/schedules"), ("recent_runs", f"/{aid}/sessions")):
            try:
                v = await _agents(ctx, "GET", path)
                out[key] = v[:5] if isinstance(v, list) else v
            except ToolError:
                pass
        return out
    if name == "agent_tool_catalog":
        tools = await _agents(ctx, "GET", "/available-tools")
        q = (a.get("search") or "").lower()
        rows = [{"name": t.get("id") or t.get("name"), "what": (t.get("description") or "")[:120],
                 **({"needs": t["byok_provider"]} if t.get("byok_provider") else {})}
                for t in tools if not q or q in json.dumps(t).lower()]
        return rows[:80]
    if name == "create_agent":
        prompt = (a.get("instructions") or "").strip()
        agent_tools = await _valid_agent_tools(ctx, a.get("tools"))
        body = {"name": a["name"][:255], "description": a["goal"], "system_prompt": prompt or None,
                "provider": DEFAULT_AGENT_PROVIDER, "model": DEFAULT_AGENT_MODEL, "temperature": 0.5,
                "tool_mode": "manual" if agent_tools else "smart", "tools": agent_tools, "status": "active"}
        agent = await _agents(ctx, "POST", "/", body)
        out = {"created": _agent_brief(agent)}
        if a.get("schedule"):
            try:
                out["schedule"] = await _schedule(ctx, agent["id"], a["schedule"], a["goal"], a["name"])
            except ToolError as e:
                out["schedule_failed"] = str(e)
        return out
    if name == "update_agent":
        fields = {k: v for k, v in {"name": a.get("name"), "description": a.get("goal"), "system_prompt": a.get("instructions"),
                                     "tools": await _valid_agent_tools(ctx, a.get("tools")),
                                     "status": a.get("status")}.items() if v is not None}
        if not fields:
            raise ToolError("nothing to change")
        return {"updated": await _agents(ctx, "PATCH", f"/{a['agent_id']}", fields)}
    if name == "delete_agent":
        await _agents(ctx, "DELETE", f"/{a['agent_id']}")
        return {"deleted": a["agent_id"]}
    if name == "run_agent":
        goal = a.get("goal")
        if not goal:
            goal = (await _agents(ctx, "GET", f"/{a['agent_id']}")).get("description") or "Run your configured task."
        run = await _agents(ctx, "POST", f"/{a['agent_id']}/sessions", {"goal": goal})
        return {"started_run": {k: run.get(k) for k in ("id", "status", "current_goal")}}
    if name == "stop_agent_run":
        return {"stopped": await _agents(ctx, "POST", f"/sessions/{a['run_id']}/cancel")}
    if name == "schedule_agent":
        agent = await _agents(ctx, "GET", f"/{a['agent_id']}")
        return {"scheduled": await _schedule(ctx, a["agent_id"], a["schedule"], a.get("goal") or agent.get("description") or "",
                                             agent.get("name") or "schedule")}
    if name == "agent_runs":
        runs = await _agents(ctx, "GET", f"/{a['agent_id']}/sessions")
        return [{k: r.get(k) for k in ("id", "status", "current_goal", "created_at", "completed_at", "error_message") if r.get(k)}
                for r in (runs or [])[:10]] or "no runs yet"
    if name in MEDIA_TOOLS:
        tool_input = {k: v for k, v in a.items() if v not in (None, "") and not (k == "model" and v == "openai")}
        if name == "create_speech":
            tool_input.setdefault("model", "tts-1")
        async with httpx.AsyncClient(timeout=300) as c:
            r = await c.post(f"{AGENTS_URL}/agents/tools/execute", headers=ctx.headers(),
                             json={"tool_name": MEDIA_TOOLS[name], "tool_input": tool_input})
        data = r.json() if r.headers.get("content-type", "").startswith("application/json") else {"error": r.text[:300]}
        if r.status_code >= 400 or not data.get("success", True):
            raise ToolError(str(data.get("error") or data.get("detail") or data)[:400])
        raw = data.get("result", data)
        if isinstance(raw, dict) and raw.get("audio_base64") and not raw.get("audio_url"):  # TTS returns raw base64 mp3
            raw = {**{k: v for k, v in raw.items() if k != "audio_base64"},
                   "audio_url": f"data:audio/mpeg;base64,{raw['audio_base64']}"}
        hosted = await _host_media(ctx, raw)
        url = _media_url(hosted)
        if url:
            ctx.media.append({"kind": MEDIA_KIND[name], "prompt": a.get("prompt") or a.get("text") or "",
                              "model": a.get("model") or MEDIA_MODELS[MEDIA_KIND[name]][0]["id"], "url": url})
        return hosted
    if name in COMPUTER_ACTIONS or name in ("computer_browser", "computer_terminal"):
        device_action = (f"browser.{a.get('action')}" if name == "computer_browser" else
                         f"terminal.{a.get('action')}" if name == "computer_terminal" else COMPUTER_ACTIONS[name])
        params = {k: v for k, v in a.items() if k in ("command", "cwd", "prompt", "session_id", "continue_latest", "limit",
                                                     "url", "selector", "text", "label", "value", "secret", "submit",
                                                     "app", "enter", "last") and v is not None and v != ""}
        async with httpx.AsyncClient(timeout=1900) as c:
            r = await c.post(f"{GATEWAY_URL}/api/v1/devices/call",
                             headers={"x-internal-service-key": os.getenv("AUTH_INTERNAL_SERVICE_KEY") or os.getenv("INTERNAL_SERVICE_KEY", "")},
                             json={"user_id": ctx.user_id, "action": device_action, "params": params})
        data = r.json() if r.headers.get("content-type", "").startswith("application/json") else {"ok": False, "error": r.text[:200]}
        if not data.get("ok"):
            raise ToolError(data.get("error") or "the computer did not complete the request")
        if name in ("computer_screenshot", "computer_browser") and data.get("image_url"):
            data = await _host_media(ctx, data)
            if data.get("image_url"):
                ctx.media.append({"kind": "image", "prompt": "screenshot", "model": "screen", "url": data["image_url"]})
        return data
    if name == "open_ui":
        if a.get("close"):
            action: Dict[str, Any] = {"type": "close_split"}
        elif a.get("panel"):
            if a["panel"] not in UI_PANELS:
                raise ToolError(f"unknown panel; use one of {UI_PANELS}")
            if a["panel"] == "agent" and not a.get("agent_id"):
                raise ToolError("panel=agent needs agent_id")
            action = {"type": "panel", "panel": a["panel"], **({"agent_id": a["agent_id"]} if a.get("agent_id") else {})}
        elif a.get("page") in UI_PAGES:
            action = {"type": "page", "path": UI_PAGES[a["page"]]}
        else:
            raise ToolError("give panel or page")
        ctx.ui_actions.append(action)
        return {"opened_on_screen": action}
    if name == "platform_api":
        from . import platform
        return await platform.search(a.get("search", ""), a.get("service"))
    if name == "call_platform":
        from . import platform
        return await platform.call(ctx, a.get("service", ""), a.get("method", "GET"), a.get("path", ""),
                                   a.get("query") or {}, a.get("body"))
    raise ToolError(f"unknown tool {name}")
