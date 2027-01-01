"""Tests for IdentityListener request and response capture.

Exercises POST validation, scope lifecycle, SSE parsing, in-flight response
stream capture, abort recovery, and the non-blocking CDP handler contract.
Uses synthetic Network events — no real CDP/Chrome required.
"""
from __future__ import annotations

import asyncio
import base64
import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from chatgpt_web2api.identity_listener import (
    IdentityListener,
    extract_assistant_text_from_sse,
    hash_sent_text,
)


def _make_driver():
    d = MagicMock()
    d._cdp_event_handlers = {}
    d._cdp = AsyncMock(return_value={"result": {}})
    return d


def _make_send_event(
    *,
    uuid: str = "11111111-1111-4111-8111-111111111111",
    text: str = "hello",
    conversation_id: str | None = "conv-1",
    action: str = "next",
    role: str = "user",
    post_data: str | None = None,
    request_id: str = "req-1",
) -> dict:
    """Build a synthetic Network.requestWillBeSent event."""
    body = {
        "action": action,
        "messages": [{
            "id": uuid,
            "author": {"role": role},
            "content": {"content_type": "text", "parts": [text]},
        }],
    }
    if conversation_id is not None:
        body["conversation_id"] = conversation_id
    if post_data is None:
        post_data = json.dumps(body)
    return {
        "method": "Network.requestWillBeSent",
        "params": {
            "requestId": request_id,
            "request": {
                "url": "https://chatgpt.com/backend-api/f/conversation",
                "method": "POST",
                "postData": post_data,
            },
        },
    }


def _sample_sse_body() -> str:
    snapshot = {
        "v": {
            "conversation_id": "local-chatgpt:abc",
            "message": {
                "id": "assistant-1",
                "author": {"role": "assistant"},
                "recipient": "all",
                "content": {"content_type": "text", "parts": ["ChatGPT-Web2API "]},
            },
        }
    }
    patches = {
        "v": [{
            "p": "/message/content/parts/0",
            "o": "append",
            "v": "connection successful.",
        }]
    }
    return "\n".join([
        "data: " + json.dumps(snapshot),
        "data: " + json.dumps(patches),
        "data: [DONE]",
    ])


def test_extract_assistant_text_from_complete_sse_response():
    assert (
        extract_assistant_text_from_sse(_sample_sse_body())
        == "ChatGPT-Web2API connection successful."
    )


def test_extract_assistant_text_rejects_truncated_sse_response():
    body = _sample_sse_body().replace("data: [DONE]", "")
    assert extract_assistant_text_from_sse(body) is None


@pytest.mark.asyncio
async def test_exact_send_response_is_captured_from_cdp_stream():
    driver = _make_driver()
    body = _sample_sse_body()

    async def fake_cdp(method, params=None, timeout=15):
        if method == "Network.streamResourceContent":
            return {
                "result": {
                    "bufferedData": base64.b64encode(body.encode()).decode()
                }
            }
        if method == "Network.getResponseBody":
            return {"result": {"body": "", "base64Encoded": False}}
        return {"result": {}}

    driver._cdp = AsyncMock(side_effect=fake_cdp)
    listener = IdentityListener(driver)
    await listener.attach()
    text = "Reply with exactly: ChatGPT-Web2API connection successful."
    scope = listener.arm_capture_scope(
        expected_text_hash=hash_sent_text(text),
        conversation_id=None,
        target_id="owned-tab",
    )
    try:
        event = _make_send_event(
            text=text, conversation_id=None, request_id="w2a-request-1"
        )
        listener._on_request_will_be_sent(event)
        listener._on_response_received({
            "method": "Network.responseReceived",
            "params": {
                "requestId": "w2a-request-1",
                "response": {
                    "status": 200,
                    "mimeType": "text/event-stream",
                    "url": "https://chatgpt.com/backend-api/f/conversation",
                },
            },
        })
        listener._on_loading_finished({
            "method": "Network.loadingFinished",
            "params": {"requestId": "w2a-request-1"},
        })
        captured_uuid = await listener.wait_for_captured_uuid(timeout=1.0)
        assert captured_uuid == "11111111-1111-4111-8111-111111111111"
        # _process_send_post and the asynchronously scheduled
        # Network.streamResourceContent command both run outside the reader.
        for _ in range(20):
            if scope.response_text is not None or scope.response_error is not None:
                break
            await asyncio.sleep(0.01)
        assert scope.request_id == "w2a-request-1"
        assert scope.response_text == "ChatGPT-Web2API connection successful."
        assert scope.response_error is None
        assert any(
            call.args[0] == "Network.streamResourceContent"
            for call in driver._cdp.await_args_list
        )
    finally:
        scope.close()


@pytest.mark.asyncio
async def test_exact_send_response_is_recovered_after_loading_failed_abort():
    """A post-response client abort must not discard an already available SSE body."""
    driver = _make_driver()
    body = _sample_sse_body()

    async def fake_cdp(method, params=None, timeout=15):
        if method == "Network.streamResourceContent":
            return {
                "result": {
                    "bufferedData": base64.b64encode(body.encode()).decode()
                }
            }
        if method == "Network.getResponseBody":
            return {"result": {"body": "", "base64Encoded": False}}
        return {"result": {}}

    driver._cdp = AsyncMock(side_effect=fake_cdp)
    listener = IdentityListener(driver)
    await listener.attach()
    text = "Reply with exactly: ChatGPT-Web2API connection successful."
    scope = listener.arm_capture_scope(
        expected_text_hash=hash_sent_text(text),
        conversation_id=None,
        target_id="owned-tab",
    )
    try:
        event = _make_send_event(
            text=text, conversation_id=None, request_id="w2a-aborted-request"
        )
        listener._on_request_will_be_sent(event)
        captured_uuid = await listener.wait_for_captured_uuid(timeout=1.0)
        assert captured_uuid == "11111111-1111-4111-8111-111111111111"

        listener._on_response_received({
            "method": "Network.responseReceived",
            "params": {
                "requestId": "w2a-aborted-request",
                "response": {
                    "status": 200,
                    "mimeType": "text/event-stream",
                    "url": "https://chatgpt.com/backend-api/f/conversation",
                },
            },
        })
        listener._on_loading_failed({
            "method": "Network.loadingFailed",
            "params": {
                "requestId": "w2a-aborted-request",
                "errorText": "net::ERR_ABORTED",
                "canceled": True,
            },
        })

        for _ in range(20):
            if scope.response_text is not None or scope.response_error is not None:
                break
            await asyncio.sleep(0.01)

        assert scope.request_id == "w2a-aborted-request"
        assert scope.response_text == "ChatGPT-Web2API connection successful."
        assert scope.response_error is None
        stream_calls = [
            call for call in driver._cdp.await_args_list
            if call.args[0] == "Network.streamResourceContent"
        ]
        assert len(stream_calls) == 1
    finally:
        scope.close()


@pytest.mark.asyncio
async def test_loading_failed_before_prompt_validation_is_recovered_after_validation():
    """A fast abort event must be remembered until the POST identity is validated."""
    driver = _make_driver()
    body = _sample_sse_body()

    async def fake_cdp(method, params=None, timeout=15):
        if method == "Network.streamResourceContent":
            return {
                "result": {
                    "bufferedData": base64.b64encode(body.encode()).decode()
                }
            }
        if method == "Network.getResponseBody":
            return {"result": {"body": "", "base64Encoded": False}}
        return {"result": {}}

    driver._cdp = AsyncMock(side_effect=fake_cdp)
    listener = IdentityListener(driver)
    await listener.attach()
    text = "Reply with exactly: ChatGPT-Web2API connection successful."
    scope = listener.arm_capture_scope(
        expected_text_hash=hash_sent_text(text),
        conversation_id=None,
        target_id="owned-tab",
    )
    try:
        request_id = "w2a-fast-abort"
        listener._on_request_will_be_sent(_make_send_event(
            text=text, conversation_id=None, request_id=request_id
        ))
        listener._on_response_received({
            "method": "Network.responseReceived",
            "params": {
                "requestId": request_id,
                "response": {
                    "status": 200,
                    "mimeType": "text/event-stream",
                    "url": "https://chatgpt.com/backend-api/f/conversation",
                },
            },
        })
        listener._on_loading_failed({
            "method": "Network.loadingFailed",
            "params": {
                "requestId": request_id,
                "errorText": "net::ERR_ABORTED",
                "canceled": True,
            },
        })

        captured_uuid = await listener.wait_for_captured_uuid(timeout=1.0)
        assert captured_uuid == "11111111-1111-4111-8111-111111111111"
        for _ in range(20):
            if scope.response_text is not None or scope.response_error is not None:
                break
            await asyncio.sleep(0.01)

        assert request_id in scope.failed_request_ids
        assert scope.request_id == request_id
        assert scope.response_text == "ChatGPT-Web2API connection successful."
        assert scope.response_error is None
    finally:
        scope.close()


@pytest.mark.asyncio
async def test_exact_send_response_is_assembled_from_incremental_data_received_chunks():
    """Buffered and subsequent Network.dataReceived bytes form one complete SSE body."""
    driver = _make_driver()
    body = _sample_sse_body().encode("utf-8")
    split_at = len(body) // 2
    buffered = body[:split_at]
    streamed = body[split_at:]

    async def fake_cdp(method, params=None, timeout=15):
        if method == "Network.streamResourceContent":
            return {
                "result": {
                    "bufferedData": base64.b64encode(buffered).decode()
                }
            }
        return {"result": {}}

    driver._cdp = AsyncMock(side_effect=fake_cdp)
    listener = IdentityListener(driver)
    await listener.attach()
    text = "Reply with exactly: ChatGPT-Web2API connection successful."
    scope = listener.arm_capture_scope(
        expected_text_hash=hash_sent_text(text),
        conversation_id=None,
        target_id="owned-tab",
    )
    try:
        request_id = "w2a-incremental-stream"
        listener._on_request_will_be_sent(_make_send_event(
            text=text, conversation_id=None, request_id=request_id
        ))
        listener._on_response_received({
            "method": "Network.responseReceived",
            "params": {
                "requestId": request_id,
                "response": {
                    "status": 200,
                    "mimeType": "text/event-stream",
                    "url": "https://chatgpt.com/backend-api/f/conversation",
                },
            },
        })
        captured_uuid = await listener.wait_for_captured_uuid(timeout=1.0)
        assert captured_uuid == "11111111-1111-4111-8111-111111111111"

        for _ in range(20):
            if request_id in scope.response_stream_started:
                break
            await asyncio.sleep(0.01)
        assert request_id in scope.response_stream_started
        assert scope.response_text is None  # no [DONE] in the buffered half

        listener._on_data_received({
            "method": "Network.dataReceived",
            "params": {
                "requestId": request_id,
                "data": base64.b64encode(streamed).decode(),
                "dataLength": len(streamed),
                "encodedDataLength": len(streamed),
            },
        })

        assert scope.response_text == "ChatGPT-Web2API connection successful."
        assert scope.response_error is None
        assert not any(
            call.args[0] == "Network.getResponseBody"
            for call in driver._cdp.await_args_list
        )
    finally:
        scope.close()


@pytest.mark.asyncio
async def test_stream_capture_unavailable_falls_back_to_get_response_body():
    """Older CDP targets retain the completed-body fallback."""
    driver = _make_driver()
    body = _sample_sse_body()

    async def fake_cdp(method, params=None, timeout=15):
        if method == "Network.streamResourceContent":
            raise RuntimeError("Method not found")
        if method == "Network.getResponseBody":
            return {"result": {"body": body, "base64Encoded": False}}
        return {"result": {}}

    driver._cdp = AsyncMock(side_effect=fake_cdp)
    listener = IdentityListener(driver)
    await listener.attach()
    text = "Reply with exactly: ChatGPT-Web2API connection successful."
    scope = listener.arm_capture_scope(
        expected_text_hash=hash_sent_text(text),
        conversation_id=None,
        target_id="owned-tab",
    )
    try:
        request_id = "w2a-stream-method-unavailable"
        listener._on_request_will_be_sent(_make_send_event(
            text=text, conversation_id=None, request_id=request_id
        ))
        listener._on_response_received({
            "method": "Network.responseReceived",
            "params": {
                "requestId": request_id,
                "response": {
                    "status": 200,
                    "mimeType": "text/event-stream",
                    "url": "https://chatgpt.com/backend-api/f/conversation",
                },
            },
        })
        listener._on_loading_finished({
            "method": "Network.loadingFinished",
            "params": {"requestId": request_id},
        })
        captured_uuid = await listener.wait_for_captured_uuid(timeout=1.0)
        assert captured_uuid == "11111111-1111-4111-8111-111111111111"

        for _ in range(20):
            if scope.response_text is not None or scope.response_error is not None:
                break
            await asyncio.sleep(0.01)

        assert "Method not found" in scope.response_stream_errors[request_id]
        assert scope.response_text == "ChatGPT-Web2API connection successful."
        assert any(
            call.args[0] == "Network.getResponseBody"
            for call in driver._cdp.await_args_list
        )
    finally:
        scope.close()


@pytest.mark.asyncio
async def test_attach_registers_handler_and_enables_network():
    driver = _make_driver()
    listener = IdentityListener(driver)
    await listener.attach()
    assert "Network.requestWillBeSent" in driver._cdp_event_handlers
    assert "Network.responseReceived" in driver._cdp_event_handlers
    assert "Network.dataReceived" in driver._cdp_event_handlers
    assert "Network.loadingFinished" in driver._cdp_event_handlers
    assert "Network.loadingFailed" in driver._cdp_event_handlers
    assert driver._cdp.call_count == 1
    args, kwargs = driver._cdp.call_args
    assert args[0] == "Network.enable"
    assert kwargs.get("params") == {"maxPostDataSize": 4 * 1024 * 1024} or args[1] == {"maxPostDataSize": 4 * 1024 * 1024}
    assert listener.is_alive() is True


@pytest.mark.asyncio
async def test_successful_capture_resolves_uuid():
    driver = _make_driver()
    listener = IdentityListener(driver)
    await listener.attach()

    text = "Reply with exactly: MARKER-1"
    scope = listener.arm_capture_scope(
        expected_text_hash=hash_sent_text(text),
        conversation_id="conv-1",
        target_id="tgt-1",
    )
    try:
        # Fire the event directly through the handler.
        await listener._process_send_post(
            scope, _make_send_event(text=text, conversation_id="conv-1"),
            "https://chatgpt.com/backend-api/f/conversation",
        )
        uuid = await listener.wait_for_captured_uuid(timeout=1.0)
        assert uuid == "11111111-1111-4111-8111-111111111111"
        assert listener.capture_success_count == 1
    finally:
        scope.close()


@pytest.mark.asyncio
async def test_wrong_text_hash_does_not_resolve():
    """A POST whose text doesn't match our send is ignored (failure-mode D)."""
    driver = _make_driver()
    listener = IdentityListener(driver)
    await listener.attach()

    scope = listener.arm_capture_scope(
        expected_text_hash=hash_sent_text("our prompt"),
        conversation_id="conv-1",
        target_id="tgt-1",
    )
    try:
        # POST carries different text.
        await listener._process_send_post(
            scope, _make_send_event(text="different prompt", conversation_id="conv-1"),
            "https://chatgpt.com/backend-api/f/conversation",
        )
        # Should NOT resolve; scope stays open.
        uuid = await listener.wait_for_captured_uuid(timeout=0.2)
        assert uuid is None  # timeout
    finally:
        scope.close()


@pytest.mark.asyncio
async def test_wrong_conversation_id_does_not_resolve():
    """A POST for a different conversation is ignored."""
    driver = _make_driver()
    listener = IdentityListener(driver)
    await listener.attach()

    scope = listener.arm_capture_scope(
        expected_text_hash=hash_sent_text("hello"),
        conversation_id="conv-1",
        target_id="tgt-1",
    )
    try:
        await listener._process_send_post(
            scope, _make_send_event(text="hello", conversation_id="conv-OTHER"),
            "https://chatgpt.com/backend-api/f/conversation",
        )
        uuid = await listener.wait_for_captured_uuid(timeout=0.2)
        assert uuid is None
    finally:
        scope.close()


@pytest.mark.asyncio
async def test_non_next_action_ignored():
    """action != 'next' is not a user send (regenerate/edit/etc.)."""
    driver = _make_driver()
    listener = IdentityListener(driver)
    await listener.attach()

    scope = listener.arm_capture_scope(
        expected_text_hash=hash_sent_text("hello"),
        conversation_id="conv-1",
        target_id="tgt-1",
    )
    try:
        await listener._process_send_post(
            scope, _make_send_event(text="hello", conversation_id="conv-1", action="regenerate"),
            "https://chatgpt.com/backend-api/f/conversation",
        )
        uuid = await listener.wait_for_captured_uuid(timeout=0.2)
        assert uuid is None
    finally:
        scope.close()


@pytest.mark.asyncio
async def test_invalid_uuid_ignored():
    driver = _make_driver()
    listener = IdentityListener(driver)
    await listener.attach()

    scope = listener.arm_capture_scope(
        expected_text_hash=hash_sent_text("hello"),
        conversation_id="conv-1",
        target_id="tgt-1",
    )
    try:
        await listener._process_send_post(
            scope, _make_send_event(uuid="not-a-uuid", text="hello", conversation_id="conv-1"),
            "https://chatgpt.com/backend-api/f/conversation",
        )
        uuid = await listener.wait_for_captured_uuid(timeout=0.2)
        assert uuid is None
    finally:
        scope.close()


@pytest.mark.asyncio
async def test_scope_close_clears_active_state():
    """Closing a scope clears the listener's active ref (failure-mode E)."""
    driver = _make_driver()
    listener = IdentityListener(driver)
    await listener.attach()

    scope = listener.arm_capture_scope(
        expected_text_hash=hash_sent_text("hello"),
        conversation_id=None,
        target_id="tgt-1",
    )
    assert listener._active_scope is scope
    scope.close()
    assert listener._active_scope is None
    # Closing again is idempotent.
    scope.close()


@pytest.mark.asyncio
async def test_scope_close_unblocks_waiter():
    """If a scope is closed while wait_for_captured_uuid is awaiting, it returns None."""
    driver = _make_driver()
    listener = IdentityListener(driver)
    await listener.attach()

    scope = listener.arm_capture_scope(
        expected_text_hash=hash_sent_text("hello"),
        conversation_id=None,
        target_id="tgt-1",
    )

    async def closer():
        await asyncio.sleep(0.1)
        scope.close()

    closer_task = asyncio.create_task(closer())
    uuid = await listener.wait_for_captured_uuid(timeout=5.0)
    await closer_task
    assert uuid is None  # scope closed without capture


@pytest.mark.asyncio
async def test_handler_prefilter_rejects_non_post():
    """The synchronous prefilter rejects non-POST events without scheduling."""
    driver = _make_driver()
    listener = IdentityListener(driver)
    await listener.attach()
    scope = listener.arm_capture_scope(
        expected_text_hash=hash_sent_text("hello"),
        conversation_id=None,
        target_id="tgt-1",
    )
    try:
        # A GET request to the same endpoint — should be ignored by prefilter.
        listener._on_request_will_be_sent({
            "method": "Network.requestWillBeSent",
            "params": {"requestId": "r1", "request": {
                "url": "https://chatgpt.com/backend-api/f/conversation",
                "method": "GET",
            }},
        })
        # Give any (should-not-exist) task a tick.
        await asyncio.sleep(0.05)
        # No capture.
        assert scope.future is not None and not scope.future.done()
    finally:
        scope.close()


@pytest.mark.asyncio
async def test_handler_no_active_scope_is_noop():
    """Events with no armed scope are dropped silently."""
    driver = _make_driver()
    listener = IdentityListener(driver)
    await listener.attach()
    # No scope armed.
    listener._on_request_will_be_sent(_make_send_event(text="hello"))
    await asyncio.sleep(0.05)
    # No crash, no capture.


@pytest.mark.asyncio
async def test_reenable_if_stale_when_not_ready():
    driver = _make_driver()
    listener = IdentityListener(driver)
    listener._ready = False  # simulate stale
    ok = await listener.reenable_if_stale()
    assert ok is True
    assert listener.is_alive() is True
    assert listener.reenabled_count == 1


@pytest.mark.asyncio
async def test_reenable_if_stale_already_ready_is_noop():
    driver = _make_driver()
    listener = IdentityListener(driver)
    await listener.attach()
    calls_before = driver._cdp.call_count
    ok = await listener.reenable_if_stale()
    assert ok is True
    assert driver._cdp.call_count == calls_before  # no extra Network.enable


@pytest.mark.asyncio
async def test_postdata_missing_tries_getRequestPostData():
    """Failure-mode C: if postData absent, try Network.getRequestPostData once."""
    driver = _make_driver()
    # First call: Network.enable. Second: getRequestPostData returns a body.
    captured_uuid = "22222222-2222-4222-8222-222222222222"
    body = json.dumps({
        "action": "next",
        "messages": [{"id": captured_uuid, "author": {"role": "user"},
                      "content": {"content_type": "text", "parts": ["hello"]}}],
        "conversation_id": "conv-1",
    })
    driver._cdp = AsyncMock(side_effect=[
        {"result": {}},  # Network.enable
        {"result": {"postData": body}},  # getRequestPostData
    ])
    listener = IdentityListener(driver)
    await listener.attach()

    scope = listener.arm_capture_scope(
        expected_text_hash=hash_sent_text("hello"),
        conversation_id="conv-1",
        target_id="tgt-1",
    )
    try:
        # Event with NO postData field.
        event = {
            "method": "Network.requestWillBeSent",
            "params": {"requestId": "r1", "request": {
                "url": "https://chatgpt.com/backend-api/f/conversation",
                "method": "POST",
                # no postData
            }},
        }
        await listener._process_send_post(
            scope, event, "https://chatgpt.com/backend-api/f/conversation",
        )
        uuid = await listener.wait_for_captured_uuid(timeout=1.0)
        assert uuid == captured_uuid
        assert listener.postdata_missing_count == 1
    finally:
        scope.close()


@pytest.mark.asyncio
async def test_sequential_send_sequence_increments():
    driver = _make_driver()
    listener = IdentityListener(driver)
    await listener.attach()
    s1 = listener.arm_capture_scope(expected_text_hash="a", conversation_id=None, target_id="t")
    s2 = listener.arm_capture_scope(expected_text_hash="b", conversation_id=None, target_id="t")
    assert s2.send_sequence_id == s1.send_sequence_id + 1
    s1.close()
    s2.close()
