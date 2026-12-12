"""Process-wide memory allowances and geometry for local slide preloading."""
from __future__ import annotations

from collections.abc import Iterator
from math import ceil
from threading import Lock
from time import monotonic
from weakref import WeakSet

import psutil


_MIB = 1024**2
_IDLE_SECONDS = 15.0
_lock = Lock()
_leases: WeakSet[SlideCacheBudget] = WeakSet()


class SlideCacheBudget:
    """A ceiling, never a reservation. Only the render thread samples the OS."""

    def __init__(self, explicit_bytes: int | None = None) -> None:
        self.fixed = explicit_bytes is not None
        self.limit = max(1, int(explicit_bytes)) if self.fixed else 256 * _MIB
        self.pressure = False
        self.last_used = monotonic()
        self._next_sample = 0.0
        self._growth = 0
        self._reused = False
        if not self.fixed:
            with _lock:
                _leases.add(self)

    def close(self) -> None:
        with _lock:
            _leases.discard(self)

    def refresh(self, used: int, *, active: bool, reuse: bool = False) -> int:
        if self.fixed:
            return self.limit
        now = monotonic()
        idle = now - self.last_used > _IDLE_SECONDS
        if active:
            self.last_used = now
        self._reused |= reuse
        if now < self._next_sample and not (active and idle):
            return self.limit
        self._next_sample = now + 0.5
        try:
            memory = psutil.virtual_memory()
        except (psutil.Error, OSError):
            return self.limit
        total, available = memory.total, memory.available
        with _lock:
            count = max(1, len(_leases))
        # Leave room for analysis, uncached frames, the disk writer and other
        # applications. Never treat our own cached bytes as new free space.
        reserve = max(512 * _MIB, total // 10)
        self.pressure = available < reserve * (1.35 if self.pressure else 1)
        if self.pressure or now - self.last_used > _IDLE_SECONDS:
            self._growth = 0
            # Pausing to inspect a field should retain a small neighbourhood.
            # Under pressure progressively relinquish even that reserve.
            idle_share = total // (64 * count)
            self.limit = max(16 * _MIB, min(used // 2, idle_share) if self.pressure else idle_share)
        else:
            if self._reused and used >= self.limit * .8:
                self._growth = min(4, self._growth + 1)
            share = (total * (4 + self._growth)) // (32 * count)
            headroom = used + max(0, available - reserve) // (2 * count)
            self.limit = max(16 * _MIB, min(share, headroom))
        self._reused = False
        return self.limit


Rect = tuple[float, float, float, float]


def leading_regions(
    rect: Rect, output: tuple[int, int], slide: tuple[int, int], velocity: tuple[float, float],
) -> Iterator[tuple[Rect, tuple[int, int]]]:
    """Small strips for the next few pans while Z is changing, on the current pixel grid."""
    x, y, w, h = rect
    ow, oh = output
    sx, sy = w / ow, h / oh
    vx, vy = velocity

    def extent(v: float, pitch: float, length: int, space: float) -> int:
        if not v or space <= 0:
            return 0
        # Allow for a first tick without reliable velocity. Limit speculative
        # work to 1/6 of the view on either axis even at accelerated speeds.
        ahead = max(length / 24, abs(v) * .080 / pitch)
        return ceil(min(space / pitch, length / 6, ahead))

    mx = extent(vx, sx, ow, x if vx < 0 else slide[0] - x - w)
    my = extent(vy, sy, oh, y if vy < 0 else slide[1] - y - h)
    if mx:
        yield (x - mx*sx if vx < 0 else x + w, y, mx*sx, h), (mx, oh)
    if my:
        # Include the diagonal corner once, without resampling either strip.
        left = x - mx*sx if vx < 0 else x
        yield (left, y - my*sy if vy < 0 else y + h, (ow + mx)*sx, my*sy), (ow + mx, my)


def adjacent_regions(
    rect: Rect, output: tuple[int, int], field: tuple[int, int],
    slide: tuple[int, int], velocity: tuple[float, float], *, native: bool = False,
) -> Iterator[tuple[Rect, tuple[int, int]]]:
    """Four strips, then corners. Keep the same sampling grid as the viewport."""
    x, y, w, h = rect
    ow, oh = output
    vx, vy = velocity
    sx, sy = w / ow, h / oh
    dx = max(field[0], w / 4)
    dy = max(field[1], h / 4)

    def margin(space: float, base: float, ahead: float, pitch: float) -> int:
        extra = min(base, max(0.0, ahead * 0.18))
        return max(0, ceil(min(space, base + extra) / pitch))

    xs = {
        -1: margin(x, dx, -vx, sx),
        0: ow,
        1: margin(slide[0] - (x + w), dx, vx, sx),
    }
    ys = {
        -1: margin(y, dy, -vy, sy),
        0: oh,
        1: margin(slide[1] - (y + h), dy, vy, sy),
    }
    # Always keep the reverse direction and both transverse directions.
    for axis in (((1, 0), (-1, 0), (0, 1), (0, -1)),
                 ((1, 1), (-1, 1), (1, -1), (-1, -1))):
        for i, j in sorted(axis, key=lambda v: -v[0]*vx - v[1]*vy):
            width, height = xs[i], ys[j]
            if width and height:
                left = x - width*sx if i < 0 else x + i*w
                top = y - height*sy if j < 0 else y + j*h
                if native:
                    # The mounted field rounds its origin, while the visible
                    # camera can extend half a pixel farther on either side.
                    # Side strips must cover the fringe before corners load.
                    if not i:
                        pad = int(left >= sx)
                        width += pad + int(left + (width + 1)*sx <= slide[0])
                        left -= pad*sx
                    if not j:
                        pad = int(top >= sy)
                        height += pad + int(top + (height + 1)*sy <= slide[1])
                        top -= pad*sy
                yield (left, top, width*sx, height*sy), (width, height)
