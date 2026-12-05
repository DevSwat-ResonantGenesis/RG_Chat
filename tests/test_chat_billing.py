import asyncio
import json

import httpx
import pytest
import respx
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient
from rg_llm import metering

from app.services.chat_billing import ChatBillingMiddleware

BILLING = "http://billing_service:8000/billing/credits"
ran = []


def build_app():
    app = FastAPI()
    app.add_middleware(ChatBillingMiddleware)

    @app.post("/resonant-chat/message")
    async def message():
        ran.append("message")
        metering.record("openai", "gpt-5.4-mini", {"prompt_tokens": 100, "completion_tokens": 10}, "platform")
        metering.record("openai", "gpt-5.4-mini", {"prompt_tokens": 50, "completion_tokens": 5}, "platform")
        return {"ok": True}

    @app.post("/resonant-chat/message/stream")
    async def stream():
        async def gen():
            yield "data: one\n\n"
            metering.record("openai", "gpt-5.4-mini", {"prompt_tokens": 7, "completion_tokens": 3}, "platform")
            await asyncio.create_task(asyncio.sleep(0, result=metering.record_usage(
                {"kind": "image", "model": "gpt-image-2", "usage": {"output_tokens": 196}, "key_source": "platform"})))
            yield "data: two\n\n"
        return StreamingResponse(gen(), media_type="text/event-stream")

    @app.post("/resonant-chat/message/empty", include_in_schema=False)
    async def other():
        return {"ok": True}

    return app


USER = {"x-user-id": "11111111-1111-1111-1111-111111111111"}


@pytest.fixture
def client():
    ran.clear()
    with TestClient(build_app()) as c:
        yield c


@respx.mock
def test_charges_measured_usage_once(client):
    respx.post(f"{BILLING}/reserve").mock(return_value=httpx.Response(200, json={"reservation_id": "r1"}))
    settle = respx.post(f"{BILLING}/settle").mock(return_value=httpx.Response(200, json={"charged": 1}))
    assert client.post("/resonant-chat/message", headers=USER).json() == {"ok": True}
    body = json.loads(settle.calls.last.request.content)
    assert body["reservation_id"] == "r1" and [u["prompt_tokens"] for u in body["usages"]] == [100, 50]


@respx.mock
def test_streaming_is_charged_after_the_last_chunk(client):
    respx.post(f"{BILLING}/reserve").mock(return_value=httpx.Response(200, json={"reservation_id": "r2"}))
    settle = respx.post(f"{BILLING}/settle").mock(return_value=httpx.Response(200, json={"charged": 1}))
    resp = client.post("/resonant-chat/message/stream", headers=USER)
    assert resp.text == "data: one\n\ndata: two\n\n"
    kinds = [u["kind"] for u in json.loads(settle.calls.last.request.content)["usages"]]
    assert kinds == ["llm", "image"]


@respx.mock
def test_cannot_pay_or_billing_down_blocks_before_endpoint(client):
    respx.post(f"{BILLING}/reserve").mock(return_value=httpx.Response(402, json={"available": 3, "required": 500}))
    resp = client.post("/resonant-chat/message", headers=USER)
    assert resp.status_code == 402 and resp.json()["available"] == 3 and ran == []
    respx.post(f"{BILLING}/reserve").mock(side_effect=httpx.ConnectError("down"))
    assert client.post("/resonant-chat/message", headers=USER).status_code == 503 and ran == []


@respx.mock
def test_privileged_and_unbilled_paths_skip_billing_and_no_usage_releases(client):
    reserve = respx.post(f"{BILLING}/reserve").mock(return_value=httpx.Response(200, json={"reservation_id": "r3"}))
    release = respx.post(f"{BILLING}/release").mock(return_value=httpx.Response(200, json={}))
    client.post("/resonant-chat/message", headers={**USER, "x-is-superuser": "true"})
    client.post("/resonant-chat/message/empty", headers=USER)
    assert reserve.call_count == 0
    app = FastAPI()
    app.add_middleware(ChatBillingMiddleware)
    app.post("/resonant-chat/message")(lambda: {"ok": True})
    with TestClient(app) as c:
        c.post("/resonant-chat/message", headers=USER)
    assert reserve.call_count == 1 and release.call_count == 1
