"""Real FFmpeg encodes using synthetic pixels and audio, no devices or permissions."""
import io
import json
import subprocess
import sys
from threading import Event
from time import monotonic, sleep
from types import SimpleNamespace

import av
import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage

from fdm.services import recording, recording_mp4
from fdm.services.recording import AudioQueue, Preferences, Recording, Timeline
from fdm.services.recording_mp4 import AudioMixer, Movie, fit_image


def image(w=320, h=240, color=Qt.GlobalColor.red):
    result = QImage(w, h, QImage.Format.Format_RGB32)
    result.fill(color)
    return result


def test_preferences_are_local_and_invalid_values_are_ignored(tmp_path):
    path = tmp_path / "recording.json"
    default = Preferences.load(path)
    assert default.mode == "canvas" and default.quality == "high" and default.fps == 30
    assert default.overlays == ["scale", "confirmed"] and not default.pointer
    assert not default.sources and not default.directory
    selected = Preferences(str(tmp_path), "marked", "best", 25, True, True, True, False, ["draft", "pending"])
    selected.save(path)
    assert set(Preferences.load(path).overlays) == {"pending", "draft"}
    assert Preferences.load(path).sources == ("microphone",)
    path.write_text(json.dumps({"directory": ".", "mode": "wrong", "fps": False, "microphone": 1}))
    assert Preferences.load(path) == default


@pytest.mark.parametrize("camera,expected", [(None, 30), (0, 30), (12, 15), (24.9, 25), (29.97, 30), (59.94, 60)])
def test_automatic_rate(camera, expected):
    assert recording.automatic_rate(camera) == expected


def test_sparse_frames_flush_by_elapsed_time(tmp_path, monkeypatch):
    monkeypatch.setattr(recording_mp4, "_codecs", lambda: [("libx264", {"tune": "zerolatency"})])
    still = image()
    movie = Movie(tmp_path, "sparse", still, 30, "high", False)
    try:
        # Simulate overload. Thirteen frames span four seconds, well below a
        # single frame-count GOP. The file must already be playable on disk.
        for tick in range(10, 121, 10):
            movie.write_video(still, tick)
        data = movie.path.read_bytes()
        assert data.count(b"moof") >= 2
        with av.open(io.BytesIO(data)) as source:
            frames = list(source.decode(video=0))
            assert frames[-1].time >= 2.
    finally:
        movie.close()


@pytest.mark.parametrize("sound,expected", [(False, 20), (True, 25)])
def test_clock_excludes_manual_pauses_even_inside_a_gap(sound, expected):
    clock = Timeline(100., sound)
    clock.update(110, waiting=True)
    clock.update(112, paused=True)
    clock.update(118, paused=False)
    clock.update(121, waiting=False)
    assert clock.position(131) == expected
    clock.update(131, paused=True)
    clock.update(132, waiting=True)
    clock.update(135, waiting=False)
    assert clock.position(150) == expected


@pytest.mark.parametrize("sound,expected", [(False, 22), (True, 29)])
def test_static_observations_keep_tail_and_skip_only_missing_sources(sound, expected):
    clock = Timeline(0., sound)
    clock.update(5, waiting=True)
    clock.update(8, waiting=False)
    clock.update(20, waiting=True)
    clock.update(24, waiting=False)
    assert clock.position(29) == expected


def test_audio_grid_and_dual_source_mix():
    queue = AudioQueue()
    queue.add(8, np.full((500, 2), .25, dtype=np.float32))
    assert not queue.read(0, 8).any()
    block = queue.read(8, 1024)
    assert np.allclose(block[:500], .25)
    assert not block[500:].any()
    mixed = AudioMixer(2).mix([block, np.full_like(block, .75)], 0)
    assert np.allclose(mixed.to_ndarray()[:, :500], .5)
    assert np.allclose(mixed.to_ndarray()[:, 500:], .375)


def test_even_padding_and_preserving_aspect():
    fitted = fit_image(image(101, 81), (102, 82))
    assert fitted.pixelColor(100, 80).red() == 255 and not fitted.pixelColor(101, 81).red()
    fitted = fit_image(image(400, 200), (100, 100))
    assert fitted.pixelColor(50, 25).red() == 255 and not fitted.pixelColor(50, 24).red()


@pytest.mark.parametrize("sound", (False, True))
def test_complete_file_and_interrupted_original(tmp_path, sound):
    # os._exit bypasses close(), destructor-based finalization and atexit handlers.
    program = """
import os, sys
from pathlib import Path

from PySide6.QtGui import QImage
from fdm.services.recording_mp4 import Movie, AudioMixer
import numpy as np
image = QImage(321, 241, QImage.Format.Format_RGB32)
image.fill(0xff237635)
sound = sys.argv[2] == "True"
movie = Movie(Path(sys.argv[1]), 'interrupted', image, 25, 'high', sound)
mix = AudioMixer(1)
samples = np.zeros((1920,2), np.float32)
for tick in range(96):
    if tick:
        movie.write_video(image, tick)
    if sound:
        movie.write_audio(mix.mix([samples], tick*1920))
os._exit(7)
"""
    child = subprocess.run([sys.executable, "-c", program, str(tmp_path), str(sound)], timeout=30, check=False)
    assert child.returncode == 7
    path = tmp_path / "interrupted.mp4"
    with av.open(str(path)) as source:
        assert source.streams.video[0].codec_context.name == "h264"
        assert bool(source.streams.audio) == sound
        assert len(list(source.decode(video=0))) >= 50
    if sound:
        with av.open(str(path)) as source:
            assert len(list(source.decode(audio=0))) > 40
    original = path.read_bytes()
    movie = Movie(tmp_path, "interrupted", image(321, 241), 25, "high", sound)
    mix = AudioMixer(1)
    for tick in range(55):
        if tick:
            movie.write_video(image(320, 180), tick)
        if sound:
            movie.write_audio(mix.mix([np.zeros((1920, 2), np.float32)], tick*1920))
    movie.close()
    assert movie.path.name == "interrupted_001.mp4" and path.read_bytes() == original
    with av.open(str(movie.path)) as source:
        stream = source.streams.video[0]
        assert (stream.width, stream.height) == (322, 242)
        assert abs(source.duration / av.time_base - 2.2) < .1
        assert len(list(source.decode(video=0))) == 55


def test_real_writer_two_audio_sources_pause_and_late_frames(tmp_path):
    recorder = Recording(Preferences(directory=str(tmp_path), microphone=True, system_audio=True), image())
    recorder.start()
    try:
        for j in range(40):
            timestamp = monotonic()
            if j == 13:
                recorder.present(None)
            if j == 27:
                recorder.present(image(200, 300, Qt.GlobalColor.blue))
            if j == 20:
                recorder.pause(True)
                now = recorder.elapsed
                sleep(.05)
                assert recorder.elapsed == now
                recorder.pause(False)
            for name, channel in (("microphone", 0), ("system", 1)):
                samples = np.zeros((480, 2), np.float32)
                samples[:, channel] = np.sin(np.arange(480) / 20) * .2
                recorder.audio(name, samples, timestamp)
            sleep(.01)
    finally:
        recorder.stop()
        assert recorder.wait(15) and not recorder.error
    with av.open(str(recorder.paths[0])) as source:
        assert abs(source.duration / av.time_base - recorder.elapsed) < .15
        assert source.streams.audio[0].codec_context.name == "aac"
        audio = np.concatenate([f.to_ndarray() for f in source.decode(audio=0)], axis=1)
        assert np.max(abs(audio), axis=1).min() > .04
    with av.open(str(recorder.paths[0])) as source:
        frames = list(source.decode(video=0))
        assert len(frames) > 1
        assert frames[0].to_ndarray(format="rgb24")[120, 160, 0] > 200
        assert frames[-1].to_ndarray(format="rgb24")[120, 160, 2] > 200


def test_start_failure_is_visible_and_does_not_overwrite_files(tmp_path, monkeypatch):
    monkeypatch.setattr(recording.shutil, "disk_usage", lambda _: SimpleNamespace(free=1))
    recorder = Recording(Preferences(directory=str(tmp_path)), image())
    recorder.start()
    assert recorder.wait(10) and "空间不足" in recorder.error
    assert not list(tmp_path.glob("*.mp4"))


def test_slow_encoder_start_preserves_initial_and_intermediate_frames(tmp_path, monkeypatch):
    now = [0.]
    monkeypatch.setattr(recording, "time", SimpleNamespace(monotonic=lambda: now[0]))
    entered, release = Event(), Event()

    def detect_limit(_):
        entered.set()
        assert release.wait(5)

    monkeypatch.setattr(recording, "_part_limit", detect_limit)
    recorder = Recording(Preferences(directory=str(tmp_path)), image())
    recorder.start()
    try:
        assert entered.wait(5)
        for tick, color in enumerate((Qt.GlobalColor.green, Qt.GlobalColor.blue, Qt.GlobalColor.white), 1):
            now[0] = tick / 30
            recorder.present(image(color=color))
    finally:
        recorder.stop()
        release.set()
        assert recorder.wait(10) and not recorder.error
    assert recorder.skipped == 0 and recorder._startup is None
    with av.open(str(recorder.paths[0])) as source:
        pixels = [f.to_ndarray(format="rgb24")[100, 100] for f in source.decode(video=0)]
    assert len(pixels) == 4 and np.min(pixels[-1]) > 220
    assert [int(p.argmax()) for p in pixels[:3]] == [0, 1, 2]


def test_file_limit_continues_to_playable_numbered_file(tmp_path, monkeypatch):
    monkeypatch.setattr(recording, "_part_limit", lambda _: 1)
    recorder = Recording(Preferences(directory=str(tmp_path), microphone=True), image())
    recorder.start()
    try:
        deadline = monotonic() + 8
        while len(recorder.paths) < 2 and not recorder.finished.is_set() and monotonic() < deadline:
            sleep(.01)
    finally:
        recorder.stop()
        assert recorder.wait(10) and not recorder.error
    assert len(recorder.paths) == 2 and recorder.paths[-1].stem.endswith("_001")
    for path in recorder.paths:
        with av.open(str(path)) as source:
            assert next(source.decode(video=0), None) is not None
        with av.open(str(path)) as source:
            assert next(source.decode(audio=0), None) is not None


def test_low_disk_space_closes_after_syncing_first_fragment(tmp_path, monkeypatch):
    free = iter([2 << 30, 20 << 20])
    monkeypatch.setattr(recording.shutil, "disk_usage", lambda _: SimpleNamespace(free=next(free)))
    flushed = []
    fsync = recording_mp4.os.fsync

    def sync(handle):
        fsync(handle)
        flushed.append(handle)

    monkeypatch.setattr(recording_mp4, "os", SimpleNamespace(fsync=sync))
    monkeypatch.setattr(recording_mp4, "_codecs", lambda: [("libx264", {"tune": "zerolatency"})])
    recorder = Recording(Preferences(directory=str(tmp_path)), image())
    recorder.start()
    try:
        assert recorder.wait(10)
    finally:
        recorder.stop()
    assert "磁盘空间不足" in recorder.warning and not recorder.error
    assert len(flushed) >= 2
    with av.open(str(recorder.paths[0])) as source:
        assert next(source.decode(video=0), None) is not None
