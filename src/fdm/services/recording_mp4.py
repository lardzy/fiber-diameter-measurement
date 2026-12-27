"""One MP4 file. All PyAV objects belong exclusively to the encoding thread."""
from __future__ import annotations

import os
import sys
from datetime import datetime
from fractions import Fraction
from pathlib import Path

import numpy as np
from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QImage, QPainter

SAMPLE_RATE = 48_000
AUDIO_TIME_BASE = Fraction(1, SAMPLE_RATE)


def create_output(directory: Path, stem: str):
    # Open only once, with OS-level exclusion. Keep a playable suffix even on a crash.
    for number in range(100_000):
        path = directory / (stem + (f"_{number:03}" if number else "") + ".mp4")
        try:
            return path, path.open("xb", buffering=0)
        except FileExistsError:
            continue
    raise OSError("录像目录中同名文件过多，请更换目录。")


def recording_name() -> str:
    return datetime.now().strftime("录像_%Y%m%d_%H%M%S")


def _codecs():
    if sys.platform == "darwin":
        yield "h264_videotoolbox", {"realtime": "1", "allow_sw": "0"}
    elif sys.platform == "win32":
        yield "h264_nvenc", {"preset": "p3", "tune": "ll"}
        yield "h264_qsv", {"preset": "faster"}
        yield "h264_amf", {"usage": "lowlatency"}
        yield "h264_mf", {"hw_encoding": "1"}
    yield "libx264", {"preset": "veryfast", "tune": "zerolatency"}


def _video_stream(container, codec, options, size, fps, quality):
    stream = container.add_stream(codec, rate=fps)
    stream.width, stream.height = size
    stream.pix_fmt = "nv12" if codec in ("h264_qsv", "h264_mf") else "yuv420p"
    stream.time_base = Fraction(1, fps)
    context = stream.codec_context
    context.time_base = stream.time_base
    context.gop_size = fps
    context.max_b_frames = 0
    if codec == "libx264":
        options = dict(options, crf={"standard": "24", "high": "19", "best": "15"}[quality])
        context.thread_count = 4
    else:
        bpp = {"standard": 0.115, "high": 0.21, "best": 0.34}[quality]
        stream.bit_rate = max(500_000, int(size[0] * size[1] * fps * bpp))
    stream.options = options
    return stream


def fit_image(image: QImage, size: tuple[int, int]) -> QImage:
    w, h = size
    if image.width() == w and image.height() == h:
        return image
    padded = QImage(w, h, QImage.Format.Format_RGB32)
    if padded.isNull():
        raise MemoryError("录像画面过大")
    padded.fill(Qt.GlobalColor.black)
    # 4:2:0 requires even dimensions. Do not rescale the original merely to add one pixel.
    if 0 <= w - image.width() <= 1 and 0 <= h - image.height() <= 1:
        target = image.rect()
    else:
        fitted = image.size().scaled(w, h, Qt.AspectRatioMode.KeepAspectRatio)
        target = QRect((w - fitted.width()) // 2, (h - fitted.height()) // 2, fitted.width(), fitted.height())
    with QPainter(padded) as painter:
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawImage(target, image, image.rect())
    return padded


def _convert(image, size, pixel_format):
    import av
    image = fit_image(image, size)
    if image.format() not in (QImage.Format.Format_RGB32, QImage.Format.Format_ARGB32,
                               QImage.Format.Format_ARGB32_Premultiplied):
        image = image.convertToFormat(QImage.Format.Format_RGB32)
    data = np.ndarray((size[1], size[0], 4), dtype=np.uint8, buffer=image.constBits(),
                      strides=(image.bytesPerLine(), 4, 1))
    frame = av.VideoFrame.from_numpy_buffer(data, format="bgra")
    return frame.reformat(format=pixel_format)


class AudioMixer:
    """Synchronous inputs on the same sample grid. Use FFmpeg's normalized amix."""
    def __init__(self, channels):
        import av
        self.graph = av.filter.Graph()
        self.sources = [self.graph.add_abuffer(sample_rate=SAMPLE_RATE, format="fltp", layout="stereo",
                                              time_base=AUDIO_TIME_BASE, name=f"source{i}")
                        for i in range(channels)]
        mix = self.graph.add("amix", inputs=str(channels), normalize="1")
        self.output = self.graph.add("abuffersink")
        for i, source in enumerate(self.sources):
            source.link_to(mix, 0, i)
        mix.link_to(self.output)
        self.graph.configure()

    def mix(self, samples, pts):
        import av
        for source, data in zip(self.sources, samples, strict=True):
            frame = av.AudioFrame.from_ndarray(np.ascontiguousarray(data.T), format="fltp", layout="stereo")
            frame.sample_rate = SAMPLE_RATE
            frame.time_base = AUDIO_TIME_BASE
            frame.pts = pts
            source.push(frame)
        return self.output.pull()


class Movie:
    """Fragment at keyframes. FFmpeg writes the ordinary MP4 index on normal close."""
    def __init__(self, directory, stem, image, fps, quality, sound):
        import av
        self.fps = fps
        self.size = tuple((n + 1) & ~1 for n in (image.width(), image.height()))
        self.audio = None
        self._cached = None
        self._cached_key = None
        self._key_second = -1
        self._synced_size = 0
        self.path, self.file = create_output(directory, stem)
        try:
            for codec, options in _codecs():
                if codec not in av.codecs_available:
                    continue
                self.container = av.open(self.file, "w", format="mp4", container_options={
                    "movflags": "+hybrid_fragmented+frag_keyframe", "flush_packets": "1",
                })
                try:
                    self.video = _video_stream(self.container, codec, options, self.size, fps, quality)
                    if sound:
                        self.audio = self.container.add_stream("aac", rate=SAMPLE_RATE)
                        self.audio.layout = "stereo"
                        self.audio.bit_rate = 160_000
                    self.container.start_encoding()
                    self.write_video(image, 0)
                    self.codec = codec
                    break
                except (av.FFmpegError, ValueError) as exc:
                    try:
                        self.container.close()
                    except av.FFmpegError:
                        pass
                    if codec == "libx264" or isinstance(exc, OSError) and exc.errno in (5, 13, 28):
                        raise
                    # No recording has started yet. Retry the first frame in the same new file.
                    self.file.seek(0)
                    self.file.truncate()
                    self._cached_key = None
            else:
                raise RuntimeError("没有可用的 H.264 编码器，请检查安装包。")
        except Exception:
            self.file.close()
            if self.path.exists() and not self.path.stat().st_size:
                self.path.unlink(missing_ok=True)
            raise

    def write_video(self, image, tick):
        from av.video.frame import PictureType

        key = image.cacheKey()
        if self._cached_key != key:
            self._cached = _convert(image, self.size, self.video.pix_fmt)
            self._cached_key = key
        frame = self._cached
        # Under load the writer skips ticks. A frame-count GOP alone can then
        # leave minutes of video in the first, still unplayable fragment.
        second = tick // self.fps
        frame.pict_type = PictureType.I if second > self._key_second else PictureType.NONE
        self._key_second = second
        frame.pts, frame.time_base = tick, Fraction(1, self.fps)
        self.container.mux(self.video.encode(frame))

    def write_audio(self, frame):
        self.container.mux(self.audio.encode(frame))

    def checkpoint(self):
        """Flush new fragments from the OS cache without blocking the GUI."""
        size = self.file.tell()
        if size > self._synced_size:
            os.fsync(self.file.fileno())
            self._synced_size = size
        return size

    def close(self):
        import av
        try:
            try:
                self.container.mux(self.video.encode(None))
                if self.audio is not None:
                    self.container.mux(self.audio.encode(None))
            finally:
                self.container.close()
            os.fsync(self.file.fileno())
        finally:
            self.file.close()
        with av.open(str(self.path)) as check:
            if (not check.streams.video or not check.duration
                    or self.audio is not None and not check.streams.audio):
                raise OSError("录像未能完整保存")
