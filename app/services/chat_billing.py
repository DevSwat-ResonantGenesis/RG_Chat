"""Charges each chat message its measured model cost.

A pure ASGI middleware holds credits before the endpoint runs (402 if the user cannot pay, 503 if
billing is down), activates an rg_llm usage meter for everything the request does (including
streamed responses and background engines), and settles the measured usage when the response
has been fully sent."""
from __future__ import annotations

import json
import logging
import os
import uuid
from typing import Any, Dict, Iterable, Optional

import httpx
from rg_llm import metering

logger = logging.getLogger(__name__)

CHAT_HOLD_CREDITS = int(os.getenv("CHAT_MESSAGE_HOLD_CREDITS", "500"))
# Below the full hold, hold whatever is left (settle charges the measured cost and tolerates a small
# overage), so a user with e.g. 300 credits can still chat. Refuse only below this floor.
CHAT_MIN_HOLD_CREDITS = int(os.getenv("CHAT_MESSAGE_MIN_HOLD_CREDITS", "1"))
BILLED_PATHS = {"/resonant-chat/message", "/resonant-chat/message/stream"}
PRIVILEGED_ROLES = {"platform_owner", "platform_dev", "system", "admin"}


class InsufficientCredits(Exception):
    def __init__(self, body: Dict[str, Any]):
        super().__init__("insufficient credits")
        self.body = body


class BillingUnavailable(Exception):
    pass


def _base() -> str:
    return os.getenv("BILLING_SERVICE_URL", "http://billing_service:8000").rstrip("/")


def _headers() -> Dict[str, str]:
    return {"X-Internal-Service-Key": os.getenv("BILLING_INTERNAL_KEY") or os.getenv("AUTH_INTERNAL_SERVICE_KEY") or ""}


async def _post(path: str, payload: Dict[str, Any]) -> httpx.Response:
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            return await client.post(f"{_base()}{path}", json=payload, headers=_headers())
    except httpx.HTTPError as e:
        raise BillingUnavailable(str(e)) from e


async def reserve(user_id: str, credits: int, reference_id: str) -> str:
    resp = await _post("/billing/credits/reserve", {
        "user_id": user_id, "credits": credits, "reference_type": "chat_message", "reference_id": reference_id,
    })
    if resp.status_code == 402:
        raise InsufficientCredits(resp.json())
    if resp.status_code != 200:
        raise BillingUnavailable(f"reserve failed ({resp.status_code})")
    return resp.json()["reservation_id"]


async def settle(reservation_id: str, usages: Iterable[Dict[str, Any]]) -> None:
    resp = await _post("/billing/credits/settle", {
        "reservation_id": reservation_id, "usages": list(usages), "description": "Chat message",
    })
    if resp.status_code != 200:
        logger.error("chat settle %s failed (%s): %s", reservation_id, resp.status_code, resp.text[:200])


async def release(reservation_id: str) -> None:
    try:
        await _post("/billing/credits/release", {"reservation_id": reservation_id})
    except BillingUnavailable:
        logger.error("chat release %s failed: billing unreachable (hold will expire)", reservation_id)


def _privileged(headers: Dict[str, str]) -> bool:
    truthy = lambda v: (v or "").strip().lower() in ("1", "true", "yes")  # noqa: E731
    return truthy(headers.get("x-is-superuser")) or truthy(headers.get("x-unlimited-credits")) \
        or (headers.get("x-user-role") or "") in PRIVILEGED_ROLES


async def _send_json(send, status: int, body: Dict[str, Any]) -> None:
    payload = json.dumps(body).encode()
    await send({"type": "http.response.start", "status": status,
                "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(payload)).encode())]})
    await send({"type": "http.response.body", "body": payload})


class ChatBillingMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("method") != "POST" or scope["path"].rstrip("/") not in BILLED_PATHS:
            return await self.app(scope, receive, send)
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
        user_id: Optional[str] = headers.get("x-user-id")
        if not user_id or _privileged(headers):
            return await self.app(scope, receive, send)
        try:
            try:
                hold = await reserve(user_id, CHAT_HOLD_CREDITS, f"chat:{uuid.uuid4()}")
            except InsufficientCredits as e:
                available = int(e.body.get("available") or 0)
                if available < CHAT_MIN_HOLD_CREDITS:
                    raise
                # Hold only half of what is left: the message may call the architect or an agent,
                # which place their own holds and must not find the balance already fully held.
                hold = await reserve(user_id, max(CHAT_MIN_HOLD_CREDITS, available // 2), f"chat:{uuid.uuid4()}")
        except InsufficientCredits as e:
            return await _send_json(send, 402, {
                "error": "insufficient_credits", "detail": "Not enough credits. Top up or change plan to continue.",
                "available": e.body.get("available"), "action_url": "/billing",
            })
        except BillingUnavailable:
            return await _send_json(send, 503, {"error": "billing_unavailable",
                                                "detail": "Billing is temporarily unavailable. Please try again shortly."})
        meter = metering.UsageMeter()
        token = metering.activate(meter)
        try:
            await self.app(scope, receive, send)
        finally:
            meter.closed = True
            metering.stop_meter(token)
            try:
                if meter.usages:
                    await settle(hold, meter.usages)
                else:
                    await release(hold)
            except BillingUnavailable:
                logger.error("chat billing %s: billing unreachable after response (hold will expire)", hold)
