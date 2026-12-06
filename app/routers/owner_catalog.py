"""Owner internal catalog: what the chat assistant actually is, from live code.

The old persona agents, teams and RARA types were removed (docs/CHAT_AB_2026-12-06.md); the assistant is one
model loop with the tools listed here. Response shape kept for the owner Agents Control page.
"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from ..assistant import tools, voice

router = APIRouter(prefix="/owner", tags=["owner-catalog"])


def _require_owner(request: Request) -> None:
    role = (request.headers.get("x-user-role") or "").lower()
    is_su = (request.headers.get("x-is-superuser") or "").lower() == "true"
    if not (is_su or role in ("owner", "platform_owner", "admin", "superuser")):
        raise HTTPException(status_code=403, detail="Owner access required")


@router.get("/internal-catalog")
async def get_internal_catalog(request: Request):
    _require_owner(request)
    infra = [
        {"name": "Resonant assistant (text)", "source": "app/assistant/loop.py",
         "description": "One model (switchable, BYOK), one system prompt, RG memory recall, model-called tools; streams tokens."},
        {"name": f"Live voice ({voice.MODEL})", "source": "app/assistant/voice.py",
         "description": "OpenAI Realtime over WebRTC with a server-side sideband: tools run as the user, usage metered to credits."},
    ] + [{"name": f"tool: {s['name']}", "source": "app/assistant/tools.py",
          "description": s["description"] + (" (asks for confirmation)" if s["name"] in tools.NEEDS_CONFIRMATION else "")}
         for s in tools.SPECS]
    return {"agents": [], "teams": [], "rara_types": [], "infrastructure": infra,
            "totals": {"agents": 0, "teams": 0, "rara_types": 0, "infrastructure": len(infra)}}
