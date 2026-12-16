"""One private stdio connection per Windows device process. No shell, no auto-retry."""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import uuid
from pathlib import Path
from queue import Empty, Queue
from threading import Lock, Thread

import numpy as np


class HostFault(RuntimeError):
    """Transport loss, timeout or protocol mismatch. No mechanical state implied."""


class HostRejected(RuntimeError):
    """A request-bound rejection from the host."""


def host_path():
    base = (
        Path(sys.executable).parent
        if getattr(sys, "frozen", False)
        else Path(__file__).resolve().parents[3] / "native" / "dsx_direct"
    )
    return base / "DsxDirectHost.exe"


def _read(stream, count):
    value = bytearray(count)
    view = memoryview(value)
    while view:
        n = stream.readinto(view)
        if not n:
            raise EOFError("设备进程通信已断开")
        view = view[n:]
    return value


def read_packet(stream):
    size, length = struct.unpack("<II", _read(stream, 8))
    if not 0 < size <= 65536 or length > 64 * 1024 * 1024:
        raise HostFault("设备回复长度异常")
    meta = json.loads(_read(stream, size).decode("utf-8"))
    if (
        not isinstance(meta, dict)
        or meta.get("protocol") != 1
        or type(meta.get("ok")) is not bool
        or not isinstance(meta.get("id"), str)
    ):
        raise HostFault("设备回复格式异常")
    if length:
        w, h = meta.get("width"), meta.get("height")
        if (
            meta.get("operation") != "frame"
            or not meta["ok"]
            or meta.get("format") not in ("RGB24", "BGR24")
            or not all(type(v) is int and 1 <= v <= 16384 for v in (w, h))
            or w * h * 3 != length
            or not isinstance(meta.get("frame_id"), str)
            or not meta["frame_id"]
        ):
            raise HostFault("图像布局、身份或大小异常")
        rgb = np.frombuffer(_read(stream, length), dtype=np.uint8).reshape(h, w, 3)
        meta["pixels"] = rgb if meta["format"] == "RGB24" else rgb[:, :, ::-1].copy()
    elif meta["ok"] and meta.get("operation") == "frame":
        raise HostFault("相机未返回像素")
    return meta


class Host:
    def __init__(self, log):
        if os.name != "nt":
            raise RuntimeError("实机控制需要 Windows x64 设备电脑，可选择模拟演练")
        path = host_path()
        if not path.is_file():
            raise RuntimeError("找不到 DsxDirectHost.exe，请使用完整便携目录")
        self._log = log
        self._lock, self._tx, self._ordinary = Lock(), Lock(), Lock()
        self._pending = {}
        self._fault = None
        self._p = subprocess.Popen(
            [str(path), "--stdio"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        self._reader = Thread(target=self._receive, name="dsx-direct-host", daemon=True)
        self._reader.start()
        try:
            self._log("host", {"pid": self._p.pid, "path": str(path)})
        except OSError:
            self.finish()
            raise

    def _fail(self, why):
        with self._lock:
            self._fault = why
            for _, queue in self._pending.values():
                queue.put(HostFault(why))
            self._pending.clear()

    def _receive(self):
        try:
            while True:
                response = read_packet(self._p.stdout)
                with self._lock:
                    key = response["id"]
                    if key not in self._pending or self._pending[key][0] != response.get("operation"):
                        raise HostFault("回复与在途请求不对应")
                    if response.get("trace") is not True:
                        self._pending.pop(key)[1].put(response)
                        continue
                self._log("host_step", response)
        except Exception as exc:  # noqa: BLE001 - report failures at the process boundary
            self._fail(str(exc))

    def call(self, op, timeout=30, **params):
        normal = op != "stop"
        if normal and not self._ordinary.acquire(blocking=False):
            raise HostRejected("设备正忙，请等待当前操作完成")
        try:
            return self._request(op, timeout, params)
        finally:
            if normal:
                self._ordinary.release()

    def _request(self, op, timeout, params):
        rid = uuid.uuid4().hex
        data = {"id": rid, "operation": op, "protocol": 1, **params}
        wire = (json.dumps(data, allow_nan=False) + "\n").encode("ascii")
        if len(wire) > 8192:
            raise ValueError("请求过长")
        self._log("request", data)
        queue = Queue()
        with self._tx:
            with self._lock:
                if self._fault and op != "stop":
                    raise HostFault(self._fault)
                self._pending[rid] = (op, queue)
            try:
                self._p.stdin.write(wire)
                self._p.stdin.flush()
            except (OSError, ValueError) as exc:
                self._fail(str(exc))
                raise HostFault(str(exc)) from exc
        try:
            response = queue.get(timeout=timeout)
        except Empty:
            self._fail(f"{op} 等待超时，设备状态未知")
            raise HostFault(self._fault) from None
        if isinstance(response, HostFault):
            raise response
        try:
            summary = {k: v for k, v in response.items() if k != "pixels"}
            if isinstance(summary.get("optics"), dict):
                summary["optics"] = {k:v for k,v in summary["optics"].items() if k not in ("registry","catalog")}
            self._log("reply", summary)
        except OSError as exc:
            raise HostFault("设备回复无法记入日志，已暂停操作") from exc
        if not response["ok"]:
            error = HostFault if response.get("uncertain") else HostRejected
            raise error(response.get("message") or "设备拒绝操作")
        return response

    def finish(self):
        # Only after an offline probe or a confirmed release. Never kill the process.
        self._p.stdin.close()
        try:
            code = self._p.wait(timeout=6)
        except subprocess.TimeoutExpired as exc:
            raise HostFault("设备进程未退出，禁止重复接管") from exc
        self._reader.join(1)
        self._p.stdout.close()
        if code:
            raise HostFault(f"设备进程退出码 {code}")
