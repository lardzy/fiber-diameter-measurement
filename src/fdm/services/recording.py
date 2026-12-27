"""Bounded, wall-clock recording shared by all acquisition pages."""
from __future__ import annotations

import json
import shutil
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from PySide6.QtGui import QImage

from fdm.atomic_io import atomic_write_json
from fdm.services.recording_mp4 import SAMPLE_RATE, AudioMixer, Movie, recording_name

MODES = ("canvas", "camera", "marked")
RATES = (0, 15, 25, 30, 60)
QUALITIES = ("standard", "high", "best")
OVERLAYS = ("scale", "confirmed", "candidates", "pending", "draft")
DEFAULT_START = "Ctrl+Shift+R"
DEFAULT_PAUSE = "Ctrl+Shift+P"


def automatic_rate(camera_fps):
    """Select a standard rate before opening a file, with a stable 30 fps fallback."""
    if not camera_fps or camera_fps <= 0:
        return 30
    return min(RATES[1:], key=lambda rate: abs(rate - camera_fps))


@dataclass
class Preferences:
    directory: str = ""
    mode: str = "canvas"
    quality: str = "high"
    fps: int = 30
    pointer: bool = False
    highlight: bool = False
    microphone: bool = False
    system_audio: bool = False
    overlays: list[str] = field(default_factory=lambda: ["scale", "confirmed"])
    start_shortcut: str = DEFAULT_START
    pause_shortcut: str = DEFAULT_PAUSE

    @classmethod
    def load(cls, path):
        result = cls()
        try:
            data = json.loads(path.read_text(encoding="utf8"))
        except (OSError, ValueError):
            return result
        if not isinstance(data, dict):
            return result
        choices = {"mode": MODES, "quality": QUALITIES, "fps": RATES}
        for name, default in asdict(result).items():
            value = data.get(name)
            if type(value) is not type(default):
                continue
            if name in choices and value not in choices[name]:
                continue
            if name == "overlays":
                value = [key for key in OVERLAYS if key in value]
            if name == "directory" and ("\0" in value or not Path(value).is_absolute()):
                continue
            setattr(result, name, value)
        return result

    def save(self, path):
        atomic_write_json(path, asdict(self))

    @property
    def sources(self):
        return tuple(key for key, enabled in (("microphone", self.microphone), ("system", self.system_audio))
                     if enabled)


class Timeline:
    """Monotonic timestamps with manual pauses and silent loading gaps removed."""
    def __init__(self, now, sound):
        self.origin = now
        self.elapsed = 0.0
        self.paused = self.waiting = False
        self.sound = sound

    @property
    def running(self):
        return not (self.paused or self.waiting and not self.sound)

    def position(self, now):
        return self.elapsed + (max(0.0, now - self.origin) if self.running else 0.0)

    def update(self, now, *, paused=None, waiting=None):
        was_running = self.running
        position = self.position(now)
        if paused is not None:
            self.paused = paused
        if waiting is not None:
            self.waiting = waiting
        if was_running != self.running:
            self.elapsed, self.origin = position, now


class AudioQueue:
    """Keep only recent audio. Align device blocks to sample indices and fill actual gaps."""
    def __init__(self):
        self.chunks = deque()
        self.end = 0

    def add(self, start, samples):
        # Avoid introducing holes or clicks on small callback arrival-time jitter.
        if self.chunks and abs(self.end - start) <= SAMPLE_RATE // 200:
            start = self.end
        self.end = start + len(samples)
        self.chunks.append((start, samples))
        overflow = False
        while self.chunks and self.end - self.chunks[0][0] > SAMPLE_RATE * 4:
            self.chunks.popleft()
            overflow = True
        return overflow

    def read(self, position, length):
        block = np.zeros((length, 2), np.float32)
        stop = position + length
        while self.chunks:
            start, data = self.chunks[0]
            if start >= stop:
                break
            left, right = max(start, position), min(stop, start + len(data))
            if right > left:
                block[left-position:right-position] = data[left-start:right-start]
            if start + len(data) > stop:
                break
            self.chunks.popleft()
        return block


def _part_limit(path):
    import psutil
    directory = path.resolve()
    mounts = {Path(p.mountpoint): p.fstype.lower() for p in psutil.disk_partitions(all=True)}
    fs = next((mounts[p] for p in (directory, *directory.parents) if p in mounts), "")
    if fs in ("fat", "fat32", "msdos", "vfat"):
        return (4 << 30) - (96 << 20)
    return None


class Recording:
    """Keep the latest image and a bounded history only while the codec starts."""
    def __init__(self, settings: Preferences, first: QImage, *, raw_source=None, generation=None):
        self.directory = Path(settings.directory)
        self.stem = recording_name()
        self.fps = settings.fps or 30
        self.quality = settings.quality
        self._audio = {name: AudioQueue() for name in settings.sources}
        self._peaks = dict.fromkeys(self._audio, 0.)
        self._raw_source = raw_source
        self._generation = generation
        self._image = QImage(first)
        self._startup = {0: self._image}
        self._condition = threading.Condition()
        self._clock = Timeline(time.monotonic(), bool(self._audio))
        self._end = None
        self._thread = threading.Thread(target=self._run, name="fdm-mp4-writer")
        self.finished = threading.Event()
        self.paths = []
        self.error = ""
        self.warning = ""
        self.codec = ""
        self.skipped = 0
        self._audio_cursor = 0

    def start(self):
        self._thread.start()

    def stop(self):
        with self._condition:
            if self._end is None:
                self._end = self._clock.position(time.monotonic())
                self._condition.notify()

    def wait(self, timeout=None):
        self._thread.join(timeout)
        return self.finished.is_set()

    @property
    def elapsed(self):
        with self._condition:
            return self._end if self._end is not None else self._clock.position(time.monotonic())

    def pause(self, value):
        with self._condition:
            self._clock.update(time.monotonic(), paused=value)
            self._condition.notify()

    def present(self, image: QImage | None, *, generation=None):
        with self._condition:
            now = time.monotonic()
            self._clock.update(now, waiting=image is None)
            if image is not None:
                self._image = QImage(image)
                self._generation = generation
                if self._startup is not None and self._clock.running:
                    tick = round(self._clock.position(now) * self.fps)
                    if 1 <= tick <= 5 and image.sizeInBytes() <= 5 << 20:
                        self._startup[tick] = self._image
            self._condition.notify()

    def audio(self, source, samples, timestamp):
        with self._condition:
            clock = self._clock
            if not clock.running or self._end is not None or source not in self._audio:
                return
            # Do not leak microphone data from before Start or within a manual pause.
            drop = max(0, round((clock.origin - timestamp) * SAMPLE_RATE))
            if drop >= len(samples):
                return
            start = round((clock.elapsed + timestamp - clock.origin) * SAMPLE_RATE) + drop
            self._peaks[source] = max(self._peaks[source], float(np.max(np.abs(samples[drop:]))))
            if self._audio[source].add(start, samples[drop:]):
                self.warning = "写入速度不足，部分声音未能保存。"

    def take_peaks(self):
        """Peak sample amplitudes since the last GUI meter update."""
        with self._condition:
            peaks = self._peaks
            self._peaks = dict.fromkeys(peaks, 0.)
            return peaks

    def _write_audio(self, movie, until, part_start):
        stop = round(until * SAMPLE_RATE)
        while self._audio_cursor < stop:
            count = min(1024, stop - self._audio_cursor)
            with self._condition:
                inputs = [q.read(self._audio_cursor, count) for q in self._audio.values()]
            frame = self._mixer.mix(inputs, self._audio_cursor - part_start)
            movie.write_audio(frame)
            self._audio_cursor += count

    def _open(self, image):
        movie = Movie(self.directory, self.stem, image, self.fps, self.quality, bool(self._audio))
        self.codec = movie.codec
        self.paths.append(movie.path)
        return movie

    def _run(self):
        try:
            self._encode()
        except Exception as exc:  # noqa: BLE001 - report any codec or I/O failure to the GUI
            self.error = f"录像保存失败，{exc}"
        finally:
            self.stop()
            self.finished.set()

    def _encode(self):
        limit = _part_limit(self.directory)
        reserve = 64 << 20
        if shutil.disk_usage(self.directory).free < reserve:
            raise OSError("磁盘空间不足，请更换录像目录。")
        if self._audio:
            self._mixer = AudioMixer(len(self._audio))
        movie = self._open(self._startup[0])
        part_tick = tick = audio_start = 0
        next_check = self.fps
        try:
            # The first hardware session can take several video intervals to
            # open. Retain the exact initial frame plus at most 25 MiB of
            # early samples. Never accumulate a queue during normal capture.
            with self._condition:
                startup, self._startup = self._startup, None
            image = startup[0]
            for tick in range(1, min(5, int(self.elapsed * self.fps) - 1) + 1):
                image = startup.get(tick, image)
                movie.write_video(image, tick)
            del startup
            while True:
                with self._condition:
                    now = time.monotonic()
                    elapsed = self._clock.position(now) if self._end is None else self._end
                    target = int(elapsed * self.fps)
                    if target <= tick:
                        if self._end is not None:
                            break
                        timeout = (tick + 1) / self.fps - elapsed if self._clock.running else None
                        self._condition.wait(timeout)
                        continue
                    self.skipped += max(0, target - tick - 1)
                    tick = target
                    image = self._image
                    raw = self._raw_source if self._clock.running and not self._clock.waiting and self._end is None else None
                    generation = self._generation
                if raw is not None:
                    snapshot = raw()
                    if snapshot is not None and snapshot.generation == generation:
                        image = snapshot.image
                movie.write_video(image, tick - part_tick)
                if self._audio:
                    # Allow time for the capture devices to return their latest block.
                    self._write_audio(movie, elapsed - 0.15, audio_start)
                if tick >= next_check:
                    next_check = tick + self.fps
                    size = movie.checkpoint()
                    free = shutil.disk_usage(self.directory).free
                    rate = size * self.fps / max(1, tick - part_tick)
                    if free <= max(reserve, rate * 4):
                        self.warning = "磁盘空间不足，已提前结束录像。"
                        self.stop()
                        break
                    if free < reserve + rate * 60:
                        self.warning = f"磁盘空间即将用完，预计还可录 {int((free-reserve)/rate)} 秒。"
                    if limit and size >= limit and self._end is None:
                        if self._audio:
                            self._write_audio(movie, tick / self.fps, audio_start)
                            audio_start = self._audio_cursor
                            self._mixer = AudioMixer(len(self._audio))
                        full = movie
                        movie = None
                        full.close()
                        movie = self._open(image)
                        part_tick = tick
                        self.warning = "文件系统限制，已自动续录到下一个文件。"
            if self._audio:
                self._write_audio(movie, max(self._end, (part_tick + 1) / self.fps), audio_start)
        finally:
            if movie is not None:
                movie.close()
