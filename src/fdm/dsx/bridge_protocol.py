"""Bounded framed stdio transport; transport closure never proves device stop.

The caller owns process creation and explicit cleanup. This module never starts,
restarts, terminates or reconnects a process, and never sends recovery commands.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import re
import struct
from threading import Condition, Event, Lock, Thread
import time
from typing import BinaryIO


SCHEMA = "fdm.dsx.bridge/1"
MAGIC = b"DSX1"
MAX_JSON_BYTES = 65_536
MAX_PAYLOAD_BYTES = 268_435_456
OPERATIONS = frozenset(("hello", "move", "capture", "stop", "shutdown"))
_KEYS = frozenset(("schema", "kind", "operation", "request_id", "generation", "body", "payload_sha256"))
_PREFIX = struct.Struct("<4sII")


class ProtocolError(ValueError):
    """Malformed framing, JSON or envelope; no resynchronization is attempted."""


class BridgeTransportError(RuntimeError):
    """The transport cannot establish this operation's result."""


class BridgeBusyError(BridgeTransportError):
    """Another request still owns the reader/writer pair; nothing was sent."""


@dataclass(frozen=True)
class Packet:
    kind: str
    operation: str
    request_id: str
    generation: str
    body: dict
    payload: bytes = b""


def _validate_strings(value):
    # JSON escape syntax can represent an isolated UTF-16 surrogate even when
    # the original wire bytes are valid UTF-8. It is not a Unicode scalar and
    # cannot later be encoded into UTF-8 frame/session metadata.
    if isinstance(value, str):
        if any(0xD800 <= ord(character) <= 0xDFFF for character in value):
            raise ProtocolError("Unpaired Unicode surrogate")
    elif isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ProtocolError("JSON object keys must be strings")
            _validate_strings(key)
            _validate_strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _validate_strings(item)


def _validate_envelope(value):
    if not isinstance(value, dict) or set(value) != _KEYS:
        raise ProtocolError("Invalid envelope keys")
    if value["schema"] != SCHEMA:
        raise ProtocolError("Unsupported protocol schema")
    if value["kind"] not in ("request", "reply", "error"):
        raise ProtocolError("Invalid packet kind")
    if not isinstance(value["operation"], str) or value["operation"] not in OPERATIONS:
        raise ProtocolError("Invalid operation")
    if (not isinstance(value["request_id"], str) or not value["request_id"].strip()
            or len(value["request_id"]) > 128):
        raise ProtocolError("Invalid request identity")
    generation = value["generation"]
    if not isinstance(generation, str) or len(generation) > 128:
        raise ProtocolError("Invalid generation identity")
    if value["kind"] == "request" and value["operation"] == "hello":
        if generation != "":
            raise ProtocolError("Hello request must not claim a generation")
    elif not generation.strip():
        raise ProtocolError("Missing generation identity")
    if not isinstance(value["body"], dict):
        raise ProtocolError("Body must be an object")
    digest = value["payload_sha256"]
    if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        raise ProtocolError("Invalid payload digest")
    try:
        _validate_strings(value)
    except RecursionError as exc:
        raise ProtocolError("JSON nesting exceeds parser limit") from exc


def encode_packet(packet: Packet) -> bytes:
    if not isinstance(packet, Packet) or not isinstance(packet.payload, bytes):
        raise ProtocolError("Packet must carry immutable binary bytes")
    if len(packet.payload) > MAX_PAYLOAD_BYTES:
        raise ProtocolError("Payload exceeds limit")
    envelope = {"schema": SCHEMA, "kind": packet.kind, "operation": packet.operation,
                "request_id": packet.request_id, "generation": packet.generation, "body": packet.body,
                "payload_sha256": hashlib.sha256(packet.payload).hexdigest()}
    _validate_envelope(envelope)
    try:
        header = json.dumps(envelope, ensure_ascii=False, allow_nan=False,
                            separators=(",", ":")).encode("utf-8")
    except (ValueError, TypeError, UnicodeError, RecursionError) as exc:
        raise ProtocolError("Body is not finite UTF-8 JSON data") from exc
    if not 1 <= len(header) <= MAX_JSON_BYTES:
        raise ProtocolError("JSON header exceeds limit")
    return _PREFIX.pack(MAGIC, len(header), len(packet.payload)) + header + packet.payload


def _read_exact(stream: BinaryIO, size: int, *, allow_eof: bool = False) -> bytes:
    chunks = bytearray()
    while len(chunks) < size:
        part = stream.read(size - len(chunks))
        if not isinstance(part, bytes):
            raise ProtocolError("Binary stream returned non-bytes data")
        if not part:
            if allow_eof and not chunks:
                raise EOFError("Bridge stream ended")
            raise ProtocolError("Truncated packet")
        if len(part) > size - len(chunks):
            raise ProtocolError("Stream exceeded requested read length")
        chunks.extend(part)
    return bytes(chunks)


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ProtocolError("Duplicate JSON key")
        result[key] = value
    return result


def _invalid_constant(_value):
    raise ProtocolError("Nonfinite JSON number")


def _finite_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise ProtocolError("Nonfinite JSON number")
    return number


def read_packet(stream: BinaryIO) -> Packet:
    prefix = _read_exact(stream, _PREFIX.size, allow_eof=True)
    magic, json_size, payload_size = _PREFIX.unpack(prefix)
    if magic != MAGIC:
        raise ProtocolError("Invalid packet magic; stdout may contain non-protocol output")
    if not 1 <= json_size <= MAX_JSON_BYTES or payload_size > MAX_PAYLOAD_BYTES:
        raise ProtocolError("Packet length exceeds limit")
    header = _read_exact(stream, json_size)
    try:
        # UTF-8, not utf-8-sig: BOM is deliberately invalid.
        envelope = json.loads(header.decode("utf-8"), object_pairs_hook=_unique_pairs,
                              parse_constant=_invalid_constant, parse_float=_finite_float)
    except ProtocolError:
        raise
    except (ValueError, TypeError, UnicodeError, RecursionError) as exc:
        raise ProtocolError("Invalid UTF-8 JSON header") from exc
    _validate_envelope(envelope)
    payload = _read_exact(stream, payload_size)
    if hashlib.sha256(payload).hexdigest() != envelope["payload_sha256"]:
        raise ProtocolError("Payload digest mismatch")
    return Packet(envelope["kind"], envelope["operation"], envelope["request_id"],
                  envelope["generation"], envelope["body"], payload)


@dataclass
class _Pending:
    operation: str
    request_id: str
    generation: str
    deadline: float
    cancel: Event | None
    reply: Packet | None = None
    write_finished: bool = False


class BridgeTransport:
    """One in-flight request across both read and write ownership.

    A bounded wait includes blocked write/flush, not just reply reading. An I/O
    call already in progress may finish after quarantine; no subsequent write or
    flush is started. Streams/process lifetime remain the caller's responsibility.
    """

    def __init__(self, reader: BinaryIO, writer: BinaryIO):
        self._reader, self._writer = reader, writer
        self._condition = Condition()
        self._request_lock = Lock()
        self._state = "awaiting_hello"
        self._generation: str | None = None
        self._failure: str | None = None
        self._pending: _Pending | None = None
        self._seen_ids: set[str] = set()
        self._shutdown_reply_seen = False
        self._eof_received = False
        self._reader_thread = Thread(target=self._receive, name="dsx-bridge-reader", daemon=True)
        self._reader_thread.start()

    @property
    def generation(self):
        with self._condition:
            return self._generation

    @property
    def state(self):
        with self._condition:
            return self._state

    @property
    def failure_reason(self):
        with self._condition:
            return self._failure

    def _quarantine_locked(self, reason: str):
        if self._failure is None:
            self._failure = reason
        self._state = "quarantined"
        self._condition.notify_all()

    def quarantine(self, reason: str):
        """Latch adapter-level validation failure; never writes a recovery command."""
        with self._condition:
            self._quarantine_locked(str(reason) or "Adapter rejected bridge evidence")

    def _receive(self):
        while True:
            try:
                packet = read_packet(self._reader)
            except EOFError:
                with self._condition:
                    if self._failure is None and self._shutdown_reply_seen:
                        self._eof_received = True
                        if self._pending is None or self._pending.write_finished:
                            self._state = "closed"
                        self._condition.notify_all()
                    else:
                        self._quarantine_locked("Unexpected bridge EOF")
                return
            except Exception as exc:
                with self._condition:
                    self._quarantine_locked("Bridge packet read failed: " + type(exc).__name__)
                return
            with self._condition:
                if self._failure is not None:
                    return  # A late packet cannot recover or satisfy a new request.
                pending = self._pending
                if pending is None or pending.reply is not None:
                    self._quarantine_locked("Unsolicited or duplicate bridge packet")
                    return
                if (packet.kind not in ("reply", "error") or packet.operation != pending.operation
                        or packet.request_id != pending.request_id
                        or (pending.operation != "hello" and packet.generation != pending.generation)):
                    self._quarantine_locked("Bridge reply identity mismatch")
                    return
                if packet.kind == "error":
                    self._quarantine_locked("Bridge reported unknown operation state")
                    return
                if pending.operation == "hello":
                    if self._generation is not None:
                        self._quarantine_locked("Repeated hello reply")
                        return
                    self._generation = packet.generation
                pending.reply = packet
                if pending.operation == "shutdown":
                    self._shutdown_reply_seen = True
                self._condition.notify_all()

    def _may_write_locked(self, pending):
        if self._failure is not None:
            return False
        if time.monotonic() >= pending.deadline:
            self._quarantine_locked("Bridge request timed out")
            return False
        if pending.cancel is not None and pending.cancel.is_set():
            self._quarantine_locked("Bridge request cancelled while unresolved")
            return False
        return True

    def _send(self, data: bytes, pending: _Pending):
        try:
            offset = 0
            while offset < len(data):
                with self._condition:
                    if not self._may_write_locked(pending):
                        return
                written = self._writer.write(memoryview(data)[offset:])
                if type(written) is not int or not 0 < written <= len(data) - offset:
                    raise ProtocolError("Binary stream did not make bounded write progress")
                offset += written
            with self._condition:
                if not self._may_write_locked(pending):
                    return
            self._writer.flush()
            with self._condition:
                pending.write_finished = True
                if self._failure is None and self._shutdown_reply_seen and self._eof_received:
                    self._state = "closed"
                self._condition.notify_all()
        except Exception as exc:
            with self._condition:
                self._quarantine_locked("Bridge packet write failed: " + type(exc).__name__)

    def request(self, operation: str, request_id: str, body: dict, *, timeout_s: float,
                cancel: Event | None = None) -> Packet:
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("Request timeout must be finite and positive")
        if not self._request_lock.acquire(blocking=False):
            raise BridgeBusyError("Another bridge request still owns the transport")
        try:
            with self._condition:
                if self._failure is not None or self._state in ("closed", "shutdown_acknowledged"):
                    raise BridgeTransportError(self._failure or "Bridge transport is closed")
                if cancel is not None and cancel.is_set():
                    raise BridgeTransportError("Request cancelled before send")
                if (self._generation is None) != (operation == "hello"):
                    raise BridgeTransportError("Hello must occur exactly once before other commands")
                if request_id in self._seen_ids:
                    raise BridgeTransportError("Request identity has already been used")
                generation = "" if operation == "hello" else self._generation
                # Validate and snapshot caller JSON before it enters the writer.
                data = encode_packet(Packet("request", operation, request_id, generation, body))
                pending = _Pending(operation, request_id, generation, time.monotonic() + timeout_s, cancel)
                self._pending = pending
                self._seen_ids.add(request_id)
                self._state = "pending"
                Thread(target=self._send, args=(data, pending), name="dsx-bridge-writer", daemon=True).start()
                while True:
                    if self._failure is not None:
                        raise BridgeTransportError(self._failure)
                    if not self._may_write_locked(pending):
                        raise BridgeTransportError(self._failure)
                    if pending.reply is not None and pending.write_finished:
                        self._pending = None
                        if self._state != "closed":
                            self._state = "shutdown_acknowledged" if operation == "shutdown" else "ready"
                        return pending.reply
                    self._condition.wait(timeout=min(0.02, max(0.001, pending.deadline - time.monotonic())))
        finally:
            self._request_lock.release()

    def wait_closed(self, timeout_s: float) -> bool:
        """Wait only for expected EOF after shutdown; never closes or kills anything."""
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or not math.isfinite(timeout_s) or timeout_s < 0:
            raise ValueError("Close timeout must be finite and nonnegative")
        deadline = time.monotonic() + timeout_s
        with self._condition:
            while self._state not in ("closed", "quarantined"):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._condition.wait(min(remaining, 0.05))
            return self._state == "closed"
