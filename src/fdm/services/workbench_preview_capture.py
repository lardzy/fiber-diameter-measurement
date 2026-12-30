"""Local, single-request connections for on-demand workbench screenshots.

The GUI produces one opaque native RGB32 image. Qt sends bounded chunks when the
socket drains. A final status line confirms the page/source is still current.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from PySide6.QtCore import QLockFile, QObject, QStandardPaths, QTimer
from PySide6.QtGui import QImage
from PySide6.QtNetwork import QLocalServer, QLocalSocket

from fdm.application_launch import single_instance_server_name
from fdm.settings import application_root, settings_directory

MAX_PIXEL_BYTES = 128 * 1024 * 1024
_CHUNK = 256 * 1024
_REQUEST = b"FDM-PREVIEW/1\n"
_COMPLETE = b"OK\n"
_CANCELLED = "截图期间页面或图源发生变化，请重新截图。"
_TIMEOUT_MS = 15_000


def preview_server_name():
    identity = single_instance_server_name(app_data_directory=settings_directory(),
                                           executable_path=application_root() / "fdm")
    return identity + "-preview"


def _send_header(socket, fields):
    socket.write(json.dumps(fields, ensure_ascii=False, allow_nan=False).encode("utf-8") + b"\n")


class _Sender(QObject):
    def __init__(self, socket, capture, owner):
        super().__init__(owner)
        self.socket = socket
        socket.setParent(self)
        self.capture = capture
        self.offset = 0
        self.image = None
        self.current = None
        self.finished = False
        socket.setReadBufferSize(256)
        socket.readyRead.connect(self.receive)
        socket.bytesWritten.connect(self.send_chunk)
        socket.disconnected.connect(self.deleteLater)
        QTimer.singleShot(_TIMEOUT_MS, self, socket.abort)

    def receive(self):
        socket = self.socket
        if not socket.canReadLine() and socket.bytesAvailable() < 256:
            return
        if self.finished or self.image is not None or bytes(socket.readLine(256)) != _REQUEST:
            socket.abort()
            return
        try:
            image, current = self.capture()
            if (image.isNull() or image.format() != QImage.Format.Format_RGB32
                    or image.sizeInBytes() > MAX_PIXEL_BYTES):
                raise ValueError("当前图像无法传输。")
        except Exception as exc:
            self.finished = True
            _send_header(socket, {"error": str(exc)})
            socket.disconnectFromServer()
            return
        self.image = image
        self.current = current
        _send_header(socket, {"width": image.width(), "height": image.height(),
                              "dpr": image.devicePixelRatio()})
        self.send_chunk()

    def send_chunk(self, *_):
        if self.finished or self.image is None or self.socket.bytesToWrite() > _CHUNK:
            return
        size = self.image.sizeInBytes()
        if self.offset < size:
            end = min(self.offset + _CHUNK, size)
            written = self.socket.write(bytes(self.image.constBits()[self.offset:end]))
            if written <= 0:
                self.socket.abort()
                return
            self.offset += written
        else:
            self.finished = True
            self.socket.write(_COMPLETE if self.current() else b"CANCEL\n")
            self.socket.disconnectFromServer()


class WorkbenchPreviewServer(QObject):
    def __init__(self, capture, parent=None, *, name=None):
        super().__init__(parent)
        self.capture = capture
        self.name = name or preview_server_name()
        temp = Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.TempLocation))
        self.lock = QLockFile(str(temp / (self.name + ".lock")))
        self.server = QLocalServer(self)
        self.server.setSocketOptions(QLocalServer.SocketOption.UserAccessOption)
        self.server.newConnection.connect(self._accept)

    def start(self):
        if not self.lock.tryLock(0):
            return False
        QLocalServer.removeServer(self.name)
        if self.server.listen(self.name):
            return True
        self.lock.unlock()
        return False

    def close(self):
        self.server.close()
        if self.lock.isLocked():
            self.lock.unlock()

    def _accept(self):
        while self.server.hasPendingConnections():
            socket = self.server.nextPendingConnection()
            if len(self.findChildren(_Sender)) >= 4:
                _send_header(socket, {"error": "本软件截图请求已满，请稍后重试。"})
                socket.disconnected.connect(socket.deleteLater)
                socket.disconnectFromServer()
                continue
            sender = _Sender(socket, self.capture, self)
            if socket.bytesAvailable():
                sender.receive()


class _Receiver(QObject):
    def __init__(self, success, error, parent, name):
        super().__init__(parent)
        self.success = success
        self.error = error
        self.name = name
        self.socket = QLocalSocket(self)
        self.socket.setReadBufferSize(_CHUNK * 2)
        self.socket.connected.connect(self._request)
        self.socket.readyRead.connect(self._receive)
        self.socket.disconnected.connect(self._closed)
        self.socket.errorOccurred.connect(self._socket_error)
        self.image = None
        self.offset = 0
        self.finished = False
        QTimer.singleShot(0, self, self._connect)
        QTimer.singleShot(_TIMEOUT_MS, self, lambda: self._finish(error="本软件截图请求超时。"))

    def _connect(self):
        self.socket.connectToServer(self.name)

    def _request(self):
        self.socket.write(_REQUEST)

    def _closed(self):
        self._receive()
        self._finish(error="本软件截图连接已中断。")

    def _socket_error(self, error):
        if error == QLocalSocket.LocalSocketError.PeerClosedError:
            self._closed()
        else:
            self._finish(error="无法连接本软件的采集与试验，请确认主程序已启动。")

    def _finish(self, *, error=None):
        if self.finished:
            return
        self.finished = True
        self.socket.abort()
        self.deleteLater()
        if error is None:
            self.success(self.image)
        else:
            self.error(error)

    def _receive(self):
        if self.finished:
            return
        socket = self.socket
        if self.image is None:
            if not socket.canReadLine():
                if socket.bytesAvailable() > 4096:
                    self._finish(error="本软件截图响应过长。")
                return
            try:
                header = json.loads(bytes(socket.readLine(4096)))
                if "error" in header:
                    self._finish(error=str(header["error"]))
                    return
                width, height, dpr = header["width"], header["height"], float(header["dpr"])
                if (type(width) is not int or type(height) is not int or min(width, height) <= 0
                        or width * height * 4 > MAX_PIXEL_BYTES or not math.isfinite(dpr) or dpr <= 0):
                    raise ValueError
                self.image = QImage(width, height, QImage.Format.Format_RGB32)
                if self.image.isNull():
                    raise ValueError
                self.image.setDevicePixelRatio(dpr)
            except (ValueError, TypeError, KeyError, OverflowError):
                self._finish(error="无法识别本软件返回的截图格式。")
                return
        remaining = self.image.sizeInBytes() - self.offset
        if remaining and socket.bytesAvailable():
            chunk = bytes(socket.read(min(remaining, socket.bytesAvailable())))
            end = self.offset + len(chunk)
            self.image.bits()[self.offset:end] = chunk
            self.offset = end
        if self.offset == self.image.sizeInBytes():
            if socket.canReadLine():
                self._finish(error=None if bytes(socket.readLine(32)) == _COMPLETE else _CANCELLED)
            elif socket.bytesAvailable() >= 32:
                self._finish(error="本软件截图响应无效。")


def request_workbench_preview(on_success, on_error, *, parent=None, name=None):
    return _Receiver(on_success, on_error, parent, name or preview_server_name())
