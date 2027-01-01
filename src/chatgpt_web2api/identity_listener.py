"""A2 identity listener — observes the client-generated message UUID from
ChatGPT's outgoing send POST and exposes it for turn correlation.

Investigation findings (Phase 1, peer-reviewed):
  - The send goes to ``POST /backend-api/f/conversation`` (note the ``/f/``
    prefix — fetch/stream).
  - The POST body's ``messages[0].id`` is a client-generated UUID that
    survives into the backend conversation mapping as the user node's
    ``message.id`` (exact match, verified 12/12).
  - ``Network.requestWillBeSent`` with ``maxPostDataSize=4MB`` carries the
    POST body in ``request.postData`` (100% capture, 12/12).
  - ``window.fetch`` runtime override does NOT work (the frontend captures
    the fetch reference at module load); CDP Network is the ONLY viable
    capture mechanism.

The listener is a target-lifecycle component owned by ``CDPDriver`` (not the
transport — the transport is wire-only). The driver attaches it on
``connect()``/``reconnect()`` and re-arms it on target drift. Per send, the
driver arms a capture scope before ``click_send`` and consumes the captured
UUID after the send fires (the UUID only exists in the POST that
``click_send`` generates).

Handler contract: handlers registered here are called synchronously from
``CDPTransport._reader_loop`` (the sole ``ws.recv()`` consumer). They
MUST be fast: they apply event/request-ID filters, append bounded response
chunks, or schedule CDP commands and POST-body parsing with
``loop.create_task``. The reader loop must never block on network commands,
JSON parsing, or response decoding.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import re
from dataclasses import dataclass

logger = logging.getLogger(__name__)


# CDP Network.enable parameter for capturing POST bodies. Stress test 2
# verified no truncation up to 2MB with this value.
_MAX_POST_DATA_SIZE = 4 * 1024 * 1024

# Bound per-request response capture memory for streaming SSE responses.
_MAX_RESPONSE_CAPTURE_BYTES = 32 * 1024 * 1024

# The send endpoint. Note the /f/ prefix (fetch/stream).
_SEND_ENDPOINT_SUFFIX = "/backend-api/f/conversation"

# UUID v4 shape (8-4-4-4-12 hex). Used to validate messages[0].id.
_UUID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.I
)


@dataclass
class CaptureResult:
    """The outcome of one capture scope."""

    uuid: str | None = None
    # Why capture failed/succeeded, for metrics/diagnostics.
    reason: str = ""
    # When multiple candidate POSTs matched, this records how we picked.
    candidate_count: int = 0
    request_id: str | None = None


class CaptureScope:
    """Per-send capture scope, armed before ``click_send`` and closed in
    ``finally`` on every terminal path.

    Closing the scope clears the armed state so a late POST from a failed
    send cannot contaminate the next send (failure-mode E). The scope holds
    a future that ``wait_for_captured_uuid`` awaits; the handler resolves it
    when a matching POST is observed or the scope is closed without a match.
    """

    def __init__(
        self,
        listener: IdentityListener,
        expected_text_hash: str,
        conversation_id: str | None,
        target_id: str | None,
        send_sequence_id: int,
    ) -> None:
        self._listener = listener
        self.expected_text_hash = expected_text_hash
        self.conversation_id = conversation_id
        self.target_id = target_id
        self.send_sequence_id = send_sequence_id
        self._future: asyncio.Future[CaptureResult] | None = None
        self._closed = False
        # Network request/response correlation for the exact send POST.
        self.candidate_request_ids: set[str] = set()
        self.response_metadata: dict[str, dict] = {}
        self.finished_request_ids: set[str] = set()
        # A client-side AbortController can terminate a consumed SSE fetch
        # with net::ERR_ABORTED after the response has arrived. Keep this
        # state so body retrieval can be attempted after prompt validation.
        self.failed_request_ids: set[str] = set()
        self.body_fetch_started: set[str] = set()
        # Response bytes are captured while the request is still active via
        # Network.streamResourceContent / Network.dataReceived. Keep buffers
        # per candidate until its POST body is matched to this send.
        self.response_stream_requested: set[str] = set()
        self.response_stream_started: set[str] = set()
        self.response_stream_buffers: dict[str, bytearray] = {}
        self.response_stream_chunk_counts: dict[str, int] = {}
        self.response_stream_errors: dict[str, str] = {}
        self.request_id: str | None = None
        self.response_text: str | None = None
        self.response_error: str | None = None

    def _arm(self) -> None:
        """Resolve the wait future when a result lands or the scope closes."""
        self._future = asyncio.get_event_loop().create_future()

    @property
    def future(self) -> asyncio.Future[CaptureResult] | None:
        return self._future

    def close(self) -> None:
        """Clear armed state. Safe to call multiple times (idempotent)."""
        if self._closed:
            return
        self._closed = True
        # If wait_for_captured_uuid is still awaiting, unblock it with no UUID.
        if self._future is not None and not self._future.done():
            self._future.set_result(CaptureResult(reason="scope_closed"))
        self._listener._clear_active_scope(self)

    def _resolve(self, result: CaptureResult) -> None:
        """Called by the listener when a matching POST is observed."""
        if self._future is not None and not self._future.done():
            self._future.set_result(result)


def extract_assistant_text_from_sse(body: str) -> str | None:
    """Extract completed assistant text from ChatGPT v1 SSE response.

    The /backend-api/f/conversation endpoint emits data: JSON records.
    Initial snapshots carry v.message; subsequent records carry patches
    such as /message/content/parts/0. The final [DONE] marker is required
    so a truncated network body is never mistaken for a complete answer.
    """
    text = ""
    recipient = "all"
    saw_done = False

    def set_snapshot(value: str) -> None:
        nonlocal text
        if not value:
            return
        # Full snapshots can follow delta patches. Prefer the longer version
        # when one is a prefix of the other; otherwise treat it as a replace.
        if not text or value.startswith(text) or text.startswith(value):
            if len(value) >= len(text):
                text = value
        else:
            text = value

    def apply_patch(patch: dict) -> None:
        nonlocal text
        path = patch.get("p") or ""
        value = patch.get("v")
        if path == "/message/content/parts" and isinstance(value, list):
            set_snapshot("".join(part for part in value if isinstance(part, str)))
        elif path == "/message/content" and isinstance(value, dict):
            parts = value.get("parts") or []
            set_snapshot("".join(part for part in parts if isinstance(part, str)))
        elif path.startswith("/message/content/parts/") and isinstance(value, str):
            if patch.get("o") == "replace":
                text = value
            else:
                text += value

    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            saw_done = True
            break
        if not data:
            continue
        try:
            event = json.loads(data)
        except (json.JSONDecodeError, TypeError):
            continue
        if not isinstance(event, dict):
            continue

        value = event.get("v")
        if isinstance(value, dict):
            message = value.get("message") or {}
            author = message.get("author") or {}
            if author.get("role") == "assistant":
                recipient = message.get("recipient") or "all"
                content = message.get("content") or {}
                if recipient == "all" and content.get("content_type") == "text":
                    parts = content.get("parts") or []
                    set_snapshot("".join(part for part in parts if isinstance(part, str)))
        elif isinstance(value, list) and recipient == "all":
            for patch in value:
                if isinstance(patch, dict):
                    apply_patch(patch)
        elif "p" in event and recipient == "all":
            apply_patch(event)

    if saw_done and text.strip():
        return text
    return None



class IdentityListener:
    """Persistent per-target CDP Network listener for client-message-ID capture.

    Owned by ``CDPDriver`` (Layer 2). The driver attaches it on connect/reconnect
    and arms a per-send capture scope before each ``click_send``.

    The listener registers handlers for ``Network.requestWillBeSent``,
    ``Network.responseReceived``, ``Network.dataReceived``,
    ``Network.loadingFinished``, and ``Network.loadingFailed`` on the
    driver's ``_cdp_event_handlers`` table. Handlers remain non-blocking;
    request parsing and stream-enabling commands are scheduled outside the
    CDP reader, while bounded byte chunks are appended synchronously.
    """

    def __init__(self, driver) -> None:
        self._driver = driver
        self._ready = False
        self._active_scope: CaptureScope | None = None
        self._send_sequence = 0
        # Metrics counters (emitted via structured logs; full metric plumbing
        # comes with the observability pass).
        self.capture_success_count = 0
        self.capture_missed_count = 0
        self.capture_ambiguous_count = 0
        self.fallback_reasons: dict[str, int] = {}
        self.postdata_missing_count = 0
        self.reenabled_count = 0
        self.reconnect_count = 0

    # ── Lifecycle ──────────────────────────────────────────────

    async def attach(self) -> None:
        """Register the event handler and enable the Network domain.

        Called by the driver on connect/reconnect. Idempotent: safe to call
        when already attached (re-registers the handler, re-enables Network).
        """
        d = self._driver
        # Register request and response handlers on the driver's dispatch table.
        d._cdp_event_handlers["Network.requestWillBeSent"] = self._on_request_will_be_sent
        d._cdp_event_handlers["Network.responseReceived"] = self._on_response_received
        d._cdp_event_handlers["Network.dataReceived"] = self._on_data_received
        d._cdp_event_handlers["Network.loadingFinished"] = self._on_loading_finished
        d._cdp_event_handlers["Network.loadingFailed"] = self._on_loading_failed
        # Enable the Network domain with POST-body capture.
        try:
            await d._cdp(
                "Network.enable",
                {"maxPostDataSize": _MAX_POST_DATA_SIZE},
                timeout=10,
            )
            self._ready = True
            self.reconnect_count += 1
            logger.info("identity_listener_ready (send_seq=%d)", self._send_sequence)
        except Exception as e:
            self._ready = False
            logger.warning("identity_listener_attach_failed: %s", e)

    def detach(self) -> None:
        """Unregister the handler (e.g., on close or before a fresh attach)."""
        d = self._driver
        d._cdp_event_handlers.pop("Network.requestWillBeSent", None)
        d._cdp_event_handlers.pop("Network.responseReceived", None)
        d._cdp_event_handlers.pop("Network.dataReceived", None)
        d._cdp_event_handlers.pop("Network.loadingFinished", None)
        d._cdp_event_handlers.pop("Network.loadingFailed", None)
        self._ready = False

    def is_alive(self) -> bool:
        """Health check: is the listener ready to capture?

        This is a liveness signal, not a guarantee that the next POST will be
        captured. The driver calls this before each send and calls
        ``reenable_if_stale`` if False.
        """
        return self._ready

    async def reenable_if_stale(self) -> bool:
        """Idempotently re-enable the Network domain if the listener is stale.

        Returns True if the listener is ready after this call. Used as a
        pre-send health check inside the MutationLock.
        """
        if self._ready:
            return True
        try:
            await self._driver._cdp(
                "Network.enable",
                {"maxPostDataSize": _MAX_POST_DATA_SIZE},
                timeout=10,
            )
            self._ready = True
            self.reenabled_count += 1
            logger.info("identity_listener_reenabled")
            return True
        except Exception as e:
            self._ready = False
            logger.warning("identity_listener_reenable_failed: %s", e)
            return False

    # ── Per-send capture ───────────────────────────────────────

    def arm_capture_scope(
        self,
        *,
        expected_text_hash: str,
        conversation_id: str | None,
        target_id: str | None,
    ) -> CaptureScope:
        """Arm a fresh capture scope before ``click_send``.

        The driver calls this inside the MutationLock, after
        ``reenable_if_stale``. The returned scope MUST be closed in ``finally``
        on every terminal path (success, timeout, exception, cancellation).
        """
        self._send_sequence += 1
        scope = CaptureScope(
            listener=self,
            expected_text_hash=expected_text_hash,
            conversation_id=conversation_id,
            target_id=target_id,
            send_sequence_id=self._send_sequence,
        )
        scope._arm()
        # Replace any stale active scope (shouldn't happen if close() is used
        # correctly, but defensive).
        if self._active_scope is not None and not self._active_scope._closed:
            logger.warning(
                "identity_listener: arming new scope while previous is active "
                "(seq=%d); closing stale", self._active_scope.send_sequence_id
            )
            self._active_scope.close()
        self._active_scope = scope
        return scope

    async def wait_for_captured_uuid(self, timeout: float = 5.0) -> str | None:
        """Wait for the armed scope to capture a UUID, or timeout.

        Returns the captured UUID, or None if the scope closed without a
        capture (timeout, scope closed by finally, or no matching POST).
        """
        scope = self._active_scope
        if scope is None or scope.future is None:
            return None
        try:
            result = await asyncio.wait_for(scope.future, timeout=timeout)
            return result.uuid
        except TimeoutError:
            self.capture_missed_count += 1
            self._record_fallback_reason("capture_timeout")
            logger.info(
                "identity_capture_missed: timeout after %.1fs (seq=%d)",
                timeout, scope.send_sequence_id,
            )
            return None

    def _clear_active_scope(self, scope: CaptureScope) -> None:
        """Internal: called by CaptureScope.close() to clear the active ref."""
        if self._active_scope is scope:
            self._active_scope = None

    def _record_fallback_reason(self, reason: str) -> None:
        self.fallback_reasons[reason] = self.fallback_reasons.get(reason, 0) + 1

    # ── Event handler (non-blocking) ────────────────────────────

    def _on_request_will_be_sent(self, msg: dict) -> None:
        """``Network.requestWillBeSent`` handler.

        Called SYNCHRONOUSLY from the reader loop. MUST be fast. Does only
        a URL/method prefilter; if promising, schedules the heavy parse via
        ``create_task`` so the reader loop is never blocked.
        """
        scope = self._active_scope
        if scope is None or scope._closed:
            return  # no capture armed
        try:
            params = msg.get("params") or {}
            req = params.get("request") or {}
            url = req.get("url") or ""
            method = req.get("method") or ""
            # Fast prefilter: only POST to the send endpoint.
            if method != "POST" or not url.rstrip("/").endswith(_SEND_ENDPOINT_SUFFIX):
                return
            # Record the candidate request synchronously so response events
            # can be correlated even if POST-body parsing is still running.
            request_id = params.get("requestId")
            if request_id:
                scope.candidate_request_ids.add(request_id)
            # Promising — schedule the heavy parse off the reader loop.
            loop = asyncio.get_event_loop()
            loop.create_task(self._process_send_post(scope, msg, url))
        except Exception:
            # Never let handler errors escape into the reader loop.
            logger.exception("identity_listener: handler error in prefilter")

    async def _process_send_post(self, scope: CaptureScope, msg: dict, url: str) -> None:
        """Heavy parse + validation, scheduled off the reader loop.

        Validates the POST belongs to this send (failure-mode B), extracts
        the UUID, and resolves the scope's future.
        """
        try:
            params = msg.get("params") or {}
            req = params.get("request") or {}
            request_id = params.get("requestId")
            post_data = req.get("postData")

            if not post_data:
                # Failure-mode C: postData absent → try getRequestPostData once.
                self.postdata_missing_count += 1
                post_data = await self._fetch_post_data(request_id)
                if not post_data:
                    self._record_fallback_reason("postdata_missing")
                    return  # leave scope open; a later POST may match

            # Parse + validate.
            try:
                parsed = json.loads(post_data)
            except (json.JSONDecodeError, TypeError) as e:
                self._record_fallback_reason("postdata_unparseable")
                logger.debug("identity_capture: post_data not JSON: %s", e)
                return

            # Failure-mode B: validate the POST belongs to this send.
            action = parsed.get("action")
            if action != "next":
                return  # not a user send (could be a regenerate/edit/etc.)
            messages = parsed.get("messages") or []
            if not messages:
                return
            m0 = messages[0]
            author = (m0.get("author") or {}).get("role")
            if author != "user":
                return
            uuid = m0.get("id")
            if not uuid or not _UUID_RE.match(str(uuid)):
                self._record_fallback_reason("uuid_invalid")
                return
            # conversation_id match if known.
            body_conv_id = parsed.get("conversation_id")
            if scope.conversation_id and body_conv_id and body_conv_id != scope.conversation_id:
                # Different conversation — not our send.
                return
            # text-hash match if available (failure-mode D: multiple POSTs).
            parts = (m0.get("content") or {}).get("parts") or []
            body_text = "\n".join(str(p) for p in parts if isinstance(p, str))
            if body_text:
                body_hash = hashlib.sha256(body_text.encode("utf-8")).hexdigest()
                if body_hash != scope.expected_text_hash:
                    # Text doesn't match — could be a different send (retry,
                    # regenerate). Don't resolve; leave scope open.
                    logger.debug(
                        "identity_capture: text hash mismatch (expected %s, got %s) — "
                        "not our send, leaving scope open",
                        scope.expected_text_hash[:12], body_hash[:12],
                    )
                    return

            # Bind the response stream to this exact send before waking the
            # driver. The response may already have finished while the POST
            # body was being parsed, so check the recorded event state too.
            scope.request_id = request_id
            self.capture_success_count += 1
            scope._resolve(CaptureResult(
                uuid=uuid,
                reason="matched",
                candidate_count=1,
                request_id=request_id,
            ))
            if request_id:
                self._try_finalize_response_stream(scope, request_id)
                if (
                    request_id in scope.finished_request_ids
                    or request_id in scope.failed_request_ids
                ) and (
                    request_id not in scope.response_stream_requested
                    or request_id in scope.response_stream_errors
                ):
                    # If in-flight streaming was unavailable, retain the
                    # bounded post-completion body retrieval as a fallback.
                    self._schedule_response_body_capture(scope, request_id)
            logger.info(
                "identity_capture_success: uuid=%s seq=%d",
                uuid, scope.send_sequence_id,
            )
        except Exception:
            logger.exception("identity_listener: error processing send POST")

    def _on_response_received(self, msg: dict) -> None:
        """Record response metadata for a candidate send request."""
        scope = self._active_scope
        if scope is None or scope._closed:
            return
        params = msg.get("params") or {}
        request_id = params.get("requestId")
        if not request_id or request_id not in scope.candidate_request_ids:
            return
        response = params.get("response") or {}
        scope.response_metadata[request_id] = {
            "status": response.get("status"),
            "mime_type": response.get("mimeType"),
            "url": response.get("url"),
        }
        mime_type = str(response.get("mimeType") or "").lower()
        status = response.get("status")
        if "text/event-stream" in mime_type and (
            status is None or 200 <= int(status) < 300
        ):
            # Start capturing while response bytes are arriving. getResponseBody
            # can be empty after ChatGPT aborts a consumed streaming fetch.
            self._schedule_response_stream_capture(scope, request_id)

    def _on_data_received(self, msg: dict) -> None:
        """Collect CDP-streamed response bytes without blocking the reader."""
        scope = self._active_scope
        if scope is None or scope._closed:
            return
        params = msg.get("params") or {}
        request_id = params.get("requestId")
        if not request_id or request_id not in scope.response_stream_requested:
            return
        encoded = params.get("data")
        if not isinstance(encoded, str) or not encoded:
            return
        try:
            chunk = base64.b64decode(encoded)
        except (ValueError, TypeError) as exc:
            scope.response_stream_errors[request_id] = f"invalid dataReceived payload: {exc}"
            logger.warning(
                "identity_stream_chunk_decode_failed: request_id=%s error=%s",
                request_id, exc,
            )
            return
        self._append_response_stream_bytes(scope, request_id, chunk)
        if scope.request_id == request_id:
            self._try_finalize_response_stream(scope, request_id)

    def _schedule_response_stream_capture(
        self, scope: CaptureScope, request_id: str
    ) -> None:
        """Enable CDP streaming once for a candidate text/event-stream response."""
        if request_id in scope.response_stream_requested:
            return
        scope.response_stream_requested.add(request_id)
        scope.response_stream_buffers.setdefault(request_id, bytearray())
        loop = asyncio.get_event_loop()
        loop.create_task(self._start_response_stream_capture(scope, request_id))

    async def _start_response_stream_capture(
        self, scope: CaptureScope, request_id: str
    ) -> None:
        """Enable streaming and append bytes buffered before it was enabled."""
        try:
            response = await self._driver._cdp(
                "Network.streamResourceContent",
                {"requestId": request_id},
                timeout=10,
            )
            result = response.get("result") or {}
            buffered = result.get("bufferedData") or ""
            if buffered:
                if not isinstance(buffered, str):
                    raise TypeError("bufferedData was not a base64 string")
                self._append_response_stream_bytes(
                    scope, request_id, base64.b64decode(buffered)
                )
            scope.response_stream_started.add(request_id)
            byte_count = len(scope.response_stream_buffers.get(request_id, b""))
            logger.info(
                "identity_stream_capture_started: request_id=%s buffered_bytes=%d",
                request_id, byte_count,
            )
            if scope.request_id == request_id:
                self._try_finalize_response_stream(scope, request_id)
            # The request may have ended while the stream-enabling command was
            # in flight. Use the legacy retrieval only if streamed bytes did
            # not produce a complete answer.
            if (
                scope.request_id == request_id
                and scope.response_text is None
                and (
                    request_id in scope.finished_request_ids
                    or request_id in scope.failed_request_ids
                )
            ):
                self._schedule_response_body_capture(scope, request_id)
        except Exception as exc:
            scope.response_stream_errors[request_id] = str(exc)[:300]
            logger.warning(
                "identity_stream_capture_enable_failed: request_id=%s error=%s",
                request_id, scope.response_stream_errors[request_id],
            )
            if (
                scope.request_id == request_id
                and (
                    request_id in scope.finished_request_ids
                    or request_id in scope.failed_request_ids
                )
            ):
                self._schedule_response_body_capture(scope, request_id)

    def _append_response_stream_bytes(
        self, scope: CaptureScope, request_id: str, chunk: bytes
    ) -> None:
        """Append one streamed chunk, enforcing a per-response memory bound."""
        if not chunk or request_id in scope.response_stream_errors:
            return
        buffer = scope.response_stream_buffers.setdefault(request_id, bytearray())
        if len(buffer) + len(chunk) > _MAX_RESPONSE_CAPTURE_BYTES:
            scope.response_stream_errors[request_id] = (
                f"response exceeded {_MAX_RESPONSE_CAPTURE_BYTES} byte capture limit"
            )
            buffer.clear()
            logger.warning(
                "identity_stream_capture_limit_exceeded: request_id=%s limit_bytes=%d",
                request_id, _MAX_RESPONSE_CAPTURE_BYTES,
            )
            return
        buffer.extend(chunk)
        scope.response_stream_chunk_counts[request_id] = (
            scope.response_stream_chunk_counts.get(request_id, 0) + 1
        )

    def _try_finalize_response_stream(
        self, scope: CaptureScope, request_id: str
    ) -> bool:
        """Parse a streamed SSE body only after its terminal [DONE] record."""
        if scope.request_id != request_id or scope.response_text is not None:
            return scope.response_text is not None and scope.request_id == request_id
        buffer = scope.response_stream_buffers.get(request_id)
        if not buffer or b"[DONE]" not in buffer[-64:]:
            return False
        body = bytes(buffer).decode("utf-8", errors="replace")
        if not any(line.strip() == "data: [DONE]" for line in body.splitlines()):
            return False
        answer = extract_assistant_text_from_sse(body)
        if not answer:
            return False
        scope.response_text = answer
        logger.info(
            "identity_stream_capture_success: request_id=%s source=Network.streamResourceContent "
            "body_chars=%d answer_chars=%d",
            request_id, len(body), len(answer),
        )
        return True

    def _on_loading_finished(self, msg: dict) -> None:
        """Finish the captured stream or fall back to post-completion retrieval."""
        scope = self._active_scope
        if scope is None or scope._closed:
            return
        params = msg.get("params") or {}
        request_id = params.get("requestId")
        if not request_id or request_id not in scope.candidate_request_ids:
            return
        scope.finished_request_ids.add(request_id)
        if scope.request_id == request_id:
            if self._try_finalize_response_stream(scope, request_id):
                return
            if (
                request_id not in scope.response_stream_requested
                or request_id in scope.response_stream_errors
            ):
                self._schedule_response_body_capture(scope, request_id)

    def _on_loading_failed(self, msg: dict) -> None:
        """Record a failed request and opportunistically finalize captured SSE.

        Some clients abort their fetch after consuming the stream. In that
        case Chromium can emit loadingFailed(net::ERR_ABORTED) after an HTTP
        200 response. Prefer bytes already collected through
        Network.streamResourceContent; use getResponseBody only as a fallback.
        The prompt hash and message UUID must be validated, and the parser still
        requires the terminal [DONE] record.
        """
        scope = self._active_scope
        if scope is None or scope._closed:
            return
        params = msg.get("params") or {}
        request_id = params.get("requestId")
        if not request_id or request_id not in scope.candidate_request_ids:
            return

        scope.failed_request_ids.add(request_id)
        error = str(params.get("errorText") or "network loading failed")[:300]
        metadata = scope.response_metadata.get(request_id) or {}
        if scope.request_id == request_id:
            logger.warning(
                "identity_stream_capture_transport_ended: request_id=%s "
                "error=%s status=%s mime_type=%s canceled=%s blocked_reason=%s "
                "stream_started=%s captured_bytes=%d captured_chunks=%d",
                request_id,
                error,
                metadata.get("status"),
                metadata.get("mime_type"),
                params.get("canceled"),
                params.get("blockedReason"),
                request_id in scope.response_stream_started,
                len(scope.response_stream_buffers.get(request_id, b"")),
                scope.response_stream_chunk_counts.get(request_id, 0),
            )
            if self._try_finalize_response_stream(scope, request_id):
                return
            if (
                request_id not in scope.response_stream_requested
                or request_id in scope.response_stream_errors
            ):
                self._schedule_response_body_capture(scope, request_id)

    def _schedule_response_body_capture(
        self, scope: CaptureScope, request_id: str
    ) -> None:
        """Schedule one Network.getResponseBody call for the captured send."""
        if request_id in scope.body_fetch_started:
            return
        scope.body_fetch_started.add(request_id)
        loop = asyncio.get_event_loop()
        loop.create_task(self._capture_response_body(scope, request_id))

    async def _capture_response_body(
        self, scope: CaptureScope, request_id: str
    ) -> None:
        """Read and parse the completed SSE body for the exact captured send."""
        try:
            metadata = scope.response_metadata.get(request_id) or {}
            status = metadata.get("status")
            if status is not None and not 200 <= int(status) < 300:
                scope.response_error = f"HTTP {status}"
                logger.warning("identity_stream_capture_failed: request_id=%s status=%s",
                               request_id, status)
                return
            response = await self._driver._cdp("Network.getResponseBody",
                                               {"requestId": request_id}, timeout=20)
            result = response.get("result") or {}
            body = result.get("body")
            if not isinstance(body, str) or not body:
                scope.response_error = "empty response body"
                logger.warning("identity_stream_capture_failed: request_id=%s empty body",
                               request_id)
                return
            if result.get("base64Encoded"):
                body = base64.b64decode(body).decode("utf-8", errors="replace")
            answer = extract_assistant_text_from_sse(body)
            if not answer:
                scope.response_error = "completed SSE body contained no terminal assistant text"
                logger.warning("identity_stream_capture_no_answer: request_id=%s body_chars=%d mime_type=%s",
                               request_id, len(body), metadata.get("mime_type"))
                return
            scope.response_text = answer
            logger.info("identity_stream_capture_success: request_id=%s body_chars=%d answer_chars=%d mime_type=%s",
                        request_id, len(body), len(answer), metadata.get("mime_type"))
        except Exception as e:
            scope.response_error = str(e)[:300]
            logger.warning("identity_stream_capture_failed: request_id=%s error=%s",
                           request_id, scope.response_error)

    async def _fetch_post_data(self, request_id: str | None) -> str | None:
        """Failure-mode C: try Network.getRequestPostData if postData absent."""
        if not request_id:
            return None
        try:
            result = await self._driver._cdp(
                "Network.getRequestPostData",
                {"requestId": request_id},
                timeout=10,
            )
            return (result.get("result") or {}).get("postData")
        except Exception as e:
            logger.debug("identity_capture: getRequestPostData failed: %s", e)
            return None


def hash_sent_text(text: str) -> str:
    """Stable SHA-256 hash of the sent prompt, for capture validation.

    The hash is computed over the *raw* sent text (before any normalization)
    because the POST body carries the raw text. Used by the capture scope to
    validate a POST belongs to this send (failure-mode D).
    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
