"""Framing and pipe ownership failures; never starts a vendor or device process."""
from contextlib import contextmanager
from dataclasses import replace
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
from threading import Event, Thread
import time

import pytest

from fdm.dsx.bridge_protocol import (BridgeBusyError, BridgeTransport, BridgeTransportError,
    MAX_JSON_BYTES, MAX_PAYLOAD_BYTES, Packet, ProtocolError, encode_packet, read_packet)


GENERATION = "synthetic-generation-1"


def reply(request, *, body=None, payload=b"", **changes):
    return replace(Packet("reply", request.operation, request.request_id, GENERATION,
                          {} if body is None else body, payload), **changes)


def wait_until(predicate, timeout=1):
    deadline = time.monotonic()+timeout
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError("Condition did not become true")
        time.sleep(.002)


class CountingWriter:
    def __init__(self, inner):
        self.inner = inner
        self.calls = self.flushes = self.bytes_written = 0

    def write(self, data):
        self.calls += 1
        value = self.inner.write(data)
        self.bytes_written += value
        return value

    def flush(self):
        self.flushes += 1
        self.inner.flush()


@contextmanager
def pipes(writer_wrapper=CountingWriter):
    from_server, server_output = os.pipe()
    from_client, client_output = os.pipe()
    cr, cw = os.fdopen(from_server, "rb", buffering=0), os.fdopen(client_output, "wb", buffering=0)
    sr, sw = os.fdopen(from_client, "rb", buffering=0), os.fdopen(server_output, "wb", buffering=0)
    writer = writer_wrapper(cw)
    transport = BridgeTransport(cr, writer)
    try:
        yield transport, sr, sw, writer
    finally:
        # Closing our owned test pipes releases any daemon read, without issuing
        # protocol commands or treating pipe closure as a hardware fact.
        sw.close(); cw.close(); cr.close(); sr.close()


def peer(function):
    errors = []
    def run():
        try:
            function()
        except BaseException as exc:
            errors.append(exc)
    thread = Thread(target=run, daemon=True)
    thread.start()
    return thread, errors


def assert_peer(result):
    thread, errors = result
    thread.join(1)
    assert not thread.is_alive()
    assert not errors, errors


def serve_hello(sr, sw):
    request = read_packet(sr)
    assert request.operation == "hello" and request.generation == ""
    sw.write(encode_packet(reply(request)))


class ChunkReader(io.BytesIO):
    def __init__(self, data, size):
        super().__init__(data); self.size = size
    def read(self, size=-1):
        return super().read(min(size, self.size))


@pytest.mark.parametrize("chunk", [1, 2, 7, 13, 9999])
def test_fragmented_packets_and_coalesced_packets_round_trip(chunk):
    first = Packet("reply", "capture", "capture-1", GENERATION, {"中文": [1, True, None]}, bytes(range(256)))
    second = Packet("request", "stop", "stop-1", GENERATION, {})
    stream = ChunkReader(encode_packet(first)+encode_packet(second), chunk)
    assert read_packet(stream) == first
    assert read_packet(stream) == second
    with pytest.raises(EOFError):
        read_packet(stream)


@pytest.mark.parametrize("magic,jlen,plen", [(b"log!", 4, 0), (b"DSX1", 0, 0),
    (b"DSX1", MAX_JSON_BYTES+1, 0), (b"DSX1", 2, MAX_PAYLOAD_BYTES+1)])
def test_lengths_rejected_before_payload_allocation_or_read(magic, jlen, plen):
    stream = io.BytesIO(struct.pack("<4sII", magic, jlen, plen)+b"must remain unread")
    with pytest.raises(ProtocolError):
        read_packet(stream)
    assert stream.tell() == 12


@pytest.mark.parametrize("cut", [1, 4, 11, 12, 20, -1])
def test_truncated_prefix_json_or_payload_is_never_clean_eof(cut):
    packet = encode_packet(Packet("reply", "capture", "frame", GENERATION, {}, b"pixels"))
    with pytest.raises(ProtocolError):
        read_packet(io.BytesIO(packet[:cut]))


def raw_json(header, payload=b""):
    return struct.pack("<4sII", b"DSX1", len(header), len(payload))+header+payload


@pytest.mark.parametrize("body", ['{"x":1,"x":2}', '{"nested":{"x":1,"x":2}}',
                                  '{"x":NaN}', '{"x":Infinity}', '{"x":1e999}'])
def test_duplicate_keys_and_nonfinite_numbers_rejected_at_all_depths(body):
    header = (f'{{"schema":"fdm.dsx.bridge/1","kind":"reply","operation":"move",'
              f'"request_id":"id","generation":"g","body":{body},'
              f'"payload_sha256":"{hashlib.sha256(b"").hexdigest()}"}}').encode()
    with pytest.raises(ProtocolError):
        read_packet(io.BytesIO(raw_json(header)))


@pytest.mark.parametrize("header", [b"\xef\xbb\xbf{}", b"\xff", b"[]", b"{", b"{}"])
def test_invalid_utf8_bom_and_non_object_envelopes_rejected(header):
    with pytest.raises(ProtocolError):
        read_packet(io.BytesIO(raw_json(header)))


@pytest.mark.parametrize("change", [dict(extra=True), dict(schema="future"), dict(kind="event"),
    dict(operation="raw-native-command"), dict(request_id=True), dict(generation=None),
    dict(body=[]), dict(payload_sha256="G"*64)])
def test_envelope_types_and_keys_are_exact(change):
    original = encode_packet(Packet("reply", "move", "id", GENERATION, {}))
    value = json.loads(original[12:]); value.update(change)
    with pytest.raises(ProtocolError):
        read_packet(io.BytesIO(raw_json(json.dumps(value).encode())))


def test_payload_hash_binds_exact_bytes_and_encode_rejects_invalid_data():
    original = encode_packet(Packet("reply", "capture", "id", GENERATION, {}, b"pixels"))
    with pytest.raises(ProtocolError, match="digest"):
        read_packet(io.BytesIO(original[:-1]+b"X"))
    for packet in [Packet("request", "hello", "id", "wrong", {}),
                   Packet("request", "move", "id", "", {}),
                   Packet("request", "hello", "id", "", {"v": float("nan")}),
                   Packet("request", "hello", "id", "", {"v": "x"*MAX_JSON_BYTES}),
                   Packet("request", "hello", "id", "", {}, bytearray(b"x"))]:
        with pytest.raises(ProtocolError):
            encode_packet(packet)


@pytest.mark.parametrize("body", ['{"value":"\\ud800"}', '{"value":"\\udfff"}',
                                  '{"\\ud800":"key"}', '{"nested":[{"value":"\\ud800"}]}'])
def test_escaped_lone_surrogates_cannot_enter_metadata(body):
    original = encode_packet(Packet("reply", "move", "id", GENERATION, {}))
    header = original[12:].decode().replace('"body":{}', '"body":'+body)
    with pytest.raises(ProtocolError, match="surrogate"):
        read_packet(io.BytesIO(raw_json(header.encode())))


def test_escaped_surrogate_pair_and_non_bmp_chinese_remain_valid():
    packet = Packet("reply", "move", "id", GENERATION, {"中文": "图像😀"})
    assert read_packet(io.BytesIO(encode_packet(packet))) == packet
    envelope = json.loads(encode_packet(packet)[12:])
    header = json.dumps(envelope, ensure_ascii=True).encode()
    assert read_packet(io.BytesIO(raw_json(header))) == packet


def test_pipe_round_trip_binary_capture_and_expected_shutdown():
    with pipes() as (transport, sr, sw, writer):
        def serve():
            serve_hello(sr, sw)
            request = read_packet(sr)
            assert request.operation == "capture" and request.generation == GENERATION
            response = encode_packet(reply(request, body={"shape": [2, 2]}, payload=b"\x00\x01\x02\xff"))
            for pos in range(0, len(response), 3):
                sw.write(response[pos:pos+3])
            request = read_packet(sr)
            assert request.operation == "shutdown"
            sw.write(encode_packet(reply(request, body={"simulation_process_shutdown": True, "hardware_released": False})))
            sw.close()
        server = peer(serve)
        transport.request("hello", "hello", {}, timeout_s=1)
        assert transport.generation == GENERATION
        frame = transport.request("capture", "capture", {"width": 2, "height": 2}, timeout_s=1)
        assert frame.payload == b"\x00\x01\x02\xff" and frame.body["shape"] == [2, 2]
        transport.request("shutdown", "shutdown", {}, timeout_s=1)
        assert transport.wait_closed(1) and transport.state == "closed"
        count = writer.calls
        with pytest.raises(BridgeTransportError):
            transport.request("stop", "stop", {}, timeout_s=1)
        assert writer.calls == count
        assert_peer(server)


@pytest.mark.parametrize("changes", [dict(request_id="old"), dict(generation="old"),
                                      dict(operation="capture"), dict(kind="request"), dict(kind="error")])
def test_wrong_reply_quarantines_without_followup_write(changes):
    with pipes() as (transport, sr, sw, writer):
        def serve():
            serve_hello(sr, sw)
            request = read_packet(sr)
            sw.write(encode_packet(reply(request, **changes)))
        server = peer(serve)
        transport.request("hello", "hello", {}, timeout_s=1)
        with pytest.raises(BridgeTransportError):
            transport.request("move", "move", {}, timeout_s=1)
        assert transport.state == "quarantined"
        count = writer.calls
        with pytest.raises(BridgeTransportError):
            transport.request("stop", "stop", {}, timeout_s=1)
        assert writer.calls == count
        assert_peer(server)


def test_timeout_then_late_reply_never_recovers_or_resends():
    release = Event()
    with pipes() as (transport, sr, sw, writer):
        def serve():
            request = read_packet(sr)
            release.wait(1)
            sw.write(encode_packet(reply(request)))
        server = peer(serve)
        start = time.monotonic()
        with pytest.raises(BridgeTransportError, match="timed out"):
            transport.request("hello", "hello", {}, timeout_s=.05)
        assert time.monotonic()-start < .5
        assert transport.state == "quarantined"
        count = writer.calls
        release.set(); assert_peer(server)
        with pytest.raises(BridgeTransportError):
            transport.request("hello", "new", {}, timeout_s=1)
        assert writer.calls == count


@pytest.mark.parametrize("suffix", [b"x", b"DSX", "duplicate"])
def test_shutdown_reply_does_not_hide_trailing_or_duplicate_packet(suffix):
    with pipes() as (transport, sr, sw, writer):
        def serve():
            serve_hello(sr, sw)
            request = read_packet(sr)
            data = encode_packet(reply(request))
            sw.write(data + (data if suffix == "duplicate" else suffix)); sw.close()
        server = peer(serve)
        transport.request("hello", "hello", {}, timeout_s=1)
        try:
            transport.request("shutdown", "shutdown", {}, timeout_s=1)
        except BridgeTransportError:
            pass
        assert not transport.wait_closed(1)
        assert transport.state == "quarantined"
        assert_peer(server)


def test_unsolicited_packet_before_request_is_quarantined():
    with pipes() as (transport, sr, sw, writer):
        sw.write(encode_packet(Packet("reply", "hello", "not-requested", GENERATION, {})))
        wait_until(lambda: transport.state == "quarantined")
        with pytest.raises(BridgeTransportError):
            transport.request("hello", "hello", {}, timeout_s=1)
        assert writer.calls == 0


class BlockedWriter(CountingWriter):
    def __init__(self, inner):
        super().__init__(inner)
        self.entered, self.release = Event(), Event()
    def write(self, data):
        self.calls += 1; self.entered.set(); self.release.wait(1)
        self.inner.write(data[:1])
        return 1


def test_timeout_includes_blocked_write_and_prevents_later_partial_write_or_flush():
    with pipes(BlockedWriter) as (transport, sr, sw, writer):
        start = time.monotonic()
        try:
            with pytest.raises(BridgeTransportError, match="timed out"):
                transport.request("hello", "hello", {}, timeout_s=.05)
            assert writer.entered.is_set() and time.monotonic()-start < .5
            assert transport.state == "quarantined"
        finally:
            writer.release.set()
        wait_until(lambda: writer.inner is not None)
        time.sleep(.02)
        assert writer.calls == 1 and writer.flushes == 0


class BlockedFlushWriter(CountingWriter):
    def __init__(self, inner):
        super().__init__(inner)
        self.entered, self.release = Event(), Event()
    def flush(self):
        self.flushes += 1; self.entered.set(); self.release.wait(1)


def test_early_reply_does_not_release_slot_while_flush_is_blocked():
    with pipes(BlockedFlushWriter) as (transport, sr, sw, writer):
        result = []; errors = []
        server = peer(lambda: serve_hello(sr, sw))
        def request():
            try:
                result.append(transport.request("hello", "hello", {}, timeout_s=1))
            except Exception as exc:
                errors.append(exc)
        client = Thread(target=request); client.start()
        assert writer.entered.wait(1)
        assert_peer(server)
        assert transport.state == "pending" and not result
        with pytest.raises(BridgeBusyError):
            transport.request("move", "move", {}, timeout_s=1)
        assert writer.calls == 1
        writer.release.set(); client.join(1)
        assert len(result) == 1 and not errors and transport.state == "ready"


def test_expected_shutdown_eof_does_not_close_pending_writer_ownership():
    with pipes(BlockedFlushWriter) as (transport, sr, sw, writer):
        writer.release.set()
        def serve():
            serve_hello(sr, sw)
            sw.write(encode_packet(reply(read_packet(sr))))
            sw.close()
        server = peer(serve)
        transport.request("hello", "hello", {}, timeout_s=1)
        writer.release.clear(); writer.entered.clear()
        result = []
        client = peer(lambda: result.append(transport.request("shutdown", "shutdown", {}, timeout_s=1)))
        assert writer.entered.wait(1)
        assert_peer(server)
        assert not transport.wait_closed(.02) and not result
        writer.release.set()
        assert_peer(client)
        assert len(result) == 1 and transport.wait_closed(1)


def test_cancel_while_waiting_quarantines_but_pre_cancel_sends_nothing():
    with pipes() as (transport, sr, sw, writer):
        cancel = Event(); cancel.set()
        with pytest.raises(BridgeTransportError, match="before send"):
            transport.request("hello", "hello", {}, timeout_s=1, cancel=cancel)
        assert writer.calls == 0 and transport.state == "awaiting_hello"
        cancel.clear()
        server = peer(lambda: (read_packet(sr), cancel.set()))
        with pytest.raises(BridgeTransportError, match="cancelled"):
            transport.request("hello", "hello", {}, timeout_s=1, cancel=cancel)
        assert transport.state == "quarantined" and writer.calls == 1
        assert_peer(server)


def test_hello_once_duplicate_ids_and_adapter_quarantine_before_writes():
    with pipes() as (transport, sr, sw, writer):
        with pytest.raises(BridgeTransportError):
            transport.request("move", "move", {}, timeout_s=1)
        assert writer.calls == 0
        server = peer(lambda: serve_hello(sr, sw))
        transport.request("hello", "hello", {}, timeout_s=1)
        for operation, identity in [("hello", "again"), ("move", "hello")]:
            with pytest.raises(BridgeTransportError):
                transport.request(operation, identity, {}, timeout_s=1)
        assert writer.calls == 1
        transport.quarantine("Adapter rejected profile identity")
        with pytest.raises(BridgeTransportError):
            transport.request("stop", "stop", {}, timeout_s=1)
        assert writer.calls == 1 and transport.state == "quarantined"
        assert_peer(server)


def test_unexpected_eof_is_unknown_even_without_active_request():
    with pipes() as (transport, sr, sw, writer):
        sw.close()
        wait_until(lambda: transport.state == "quarantined")
        assert not transport.wait_closed(.01)
        with pytest.raises(BridgeTransportError):
            transport.request("hello", "hello", {}, timeout_s=1)
        assert writer.calls == 0


def test_real_child_process_stdio_binary_frame_and_shutdown():
    code = '''
import sys
from fdm.dsx.bridge_protocol import Packet, read_packet, encode_packet
while True:
    request = read_packet(sys.stdin.buffer)
    payload = bytes(range(256))*32 if request.operation == "capture" else b""
    response = Packet("reply", request.operation, request.request_id, "child-generation", {}, payload)
    data = encode_packet(response)
    for offset in range(0, len(data), 17):
        sys.stdout.buffer.write(data[offset:offset+17])
        sys.stdout.buffer.flush()
    if request.operation == "shutdown":
        break
'''
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1]/"src")
    process = subprocess.Popen([sys.executable, "-u", "-c", code], stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0, env=env)
    try:
        transport = BridgeTransport(process.stdout, process.stdin)
        transport.request("hello", "hello", {}, timeout_s=2)
        frame = transport.request("capture", "capture", {}, timeout_s=2)
        assert frame.payload == bytes(range(256))*32
        transport.request("shutdown", "shutdown", {}, timeout_s=2)
        assert transport.wait_closed(2)
        assert process.wait(timeout=2) == 0 and process.stderr.read() == b""
    finally:
        # This test owns an explicitly fake Python child; production transport
        # has no terminate or kill path and cannot infer hardware state from it.
        if process.poll() is None:
            process.terminate(); process.wait(timeout=2)
        process.stdin.close(); process.stdout.close(); process.stderr.close()
