from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import shutil
from threading import Condition, Lock, Thread, get_ident
from time import monotonic

from PySide6.QtCore import QRect, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QRegion

from fdm.services.digital_slide_cache import is_network_file_path
from fdm.services.slide_working_set import SlideCacheBudget, adjacent_regions, leading_regions
from fdm.services.digital_slide_store import (
    DigitalSlideManifest,
    DigitalSlideStore,
    DigitalSlideTileDescriptor,
    decode_display_tile,
)


_RENDER_CACHE_VERSION = 2
_MIN_CACHE_FREE_RESERVE_BYTES = 512 * 1024 * 1024
_DERIVED_CACHE_REGISTRY_LOCK = Lock()


class _DerivedCacheRootState:
    def __init__(self) -> None:
        self.lock = Lock()
        self.known_total_bytes: int | None = None


_DERIVED_CACHE_ROOT_STATES: dict[str, _DerivedCacheRootState] = {}


def _derived_cache_root_state(root: Path) -> _DerivedCacheRootState:
    key = str(root.resolve(strict=False))
    with _DERIVED_CACHE_REGISTRY_LOCK:
        state = _DERIVED_CACHE_ROOT_STATES.get(key)
        if state is None:
            state = _DerivedCacheRootState()
            _DERIVED_CACHE_ROOT_STATES[key] = state
        return state


@dataclass(frozen=True, slots=True)
class DigitalSlideRenderRequest:
    request_id: int
    purpose: str
    source_rect: tuple[float, float, float, float]
    output_size_px: tuple[int, int]
    focus_index: int
    device_pixel_ratio: float
    blend_width: int = 0
    velocity_px_per_second: tuple[float, float] = (0.0, 0.0)
    force_lod: int | None = None
    generation: int = 0
    quality: str = "final"
    preview_max_edge: int = 0
    priority: int = 0
    focus_direction: int = 0
    browse: bool = False
    focus_step: int = 1

    @property
    def uses_regions(self) -> bool:
        return self.purpose == "native" or (self.browse and self.purpose == "display")


@dataclass(frozen=True, slots=True)
class DigitalSlideRenderFrame:
    request_id: int
    purpose: str
    source_rect: tuple[float, float, float, float]
    output_size_px: tuple[int, int]
    focus_index: int
    device_pixel_ratio: float
    lod: int
    image: QImage
    elapsed_ms: float
    decoded_tiles: int
    cache_hits: int
    generation: int = 0
    quality: str = "final"
    pixel_exact: bool = False
    coverage_rects: tuple[tuple[float, float, float, float], ...] = ()
    complete: bool = True


@dataclass(frozen=True, slots=True)
class DigitalSlideRenderFailure:
    request_id: int
    purpose: str
    focus_index: int
    message: str
    generation: int | None = None


@dataclass(frozen=True, slots=True)
class DigitalSlideRendererStats:
    submitted: int
    completed: int
    cancelled: int
    stale_dropped: int
    decoded_tiles: int
    memory_hits: int
    disk_hits: int
    memory_bytes: int
    pending_requests: int
    descriptor_queries: int = 0
    scaled_decodes: int = 0
    preview_memory_hits: int = 0
    preview_disk_hits: int = 0
    preview_source_hits: int = 0
    progressive_frames: int = 0
    display_frame_hits: int = 0
    exact_frame_reuses: int = 0
    last_preview_ms: float = 0.0
    last_coarse_ms: float = 0.0
    last_final_ms: float = 0.0
    late_frames: int = 0
    memory_limit_bytes: int = 0
    region_bytes: int = 0
    region_hits: int = 0
    preloaded_bytes: int = 0
    unused_preload_bytes: int = 0
    preload_failures: int = 0
    decode_workers: int = 1
    reused_pixels: int = 0


class DigitalSlideDerivedCache:
    """Versioned, disposable display-LOD cache stored outside ``.fdmslide``."""

    def __init__(self, root: str | Path, *, byte_limit: int) -> None:
        self.root = Path(root).expanduser()
        self.byte_limit = max(0, int(byte_limit))
        self._root_state = _derived_cache_root_state(self.root)
        self._lock = self._root_state.lock

    @staticmethod
    def source_fingerprint(
        path: str | Path,
        manifest: DigitalSlideManifest,
        *,
        source_identity: str | Path | None = None,
        source_stat: tuple[int, int] | None = None,
    ) -> str:
        source = Path(path).expanduser()
        identity = Path(source_identity or source).expanduser() if source_stat is not None else (
            Path(source_identity).expanduser().resolve(strict=False)
            if source_identity is not None
            else source.resolve(strict=False)
        )
        # A network slide may be rendered from a localized temporary copy.  In
        # that case use the original source's size/mtime whenever it is still
        # reachable; otherwise fall back to the actual SQLite file.  Both paths
        # retain the required identity + size + mtime invalidation tuple.
        if source_stat is not None:
            # The opener already checked the canonical source in its I/O
            # worker. Reuse that revision without another SMB round trip.
            stat_payload = source_stat
        else:
            stat_source = identity if identity.is_file() else source
            try:
                stat = stat_source.stat()
                stat_payload = (int(stat.st_size), int(stat.st_mtime_ns))
            except OSError:
                stat_payload = (0, 0)
        manifest_payload = json.dumps(
            manifest.to_dict(),
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        token = "\0".join(
            (
                str(identity),
                str(stat_payload[0]),
                str(stat_payload[1]),
                manifest_payload,
                str(_RENDER_CACHE_VERSION),
            )
        )
        return sha256(token.encode("utf-8", errors="surrogatepass")).hexdigest()

    def _path(self, fingerprint: str, focus_index: int, tile_id: int, lod: int) -> Path:
        return (
            self.root
            / f"v{_RENDER_CACHE_VERSION}"
            / fingerprint[:2]
            / fingerprint
            / f"z{int(focus_index)}"
            / f"tile-{int(tile_id)}-lod-{int(lod)}.png"
        )

    def _preview_path(
        self,
        fingerprint: str,
        focus_index: int,
        maximum_edge: int,
    ) -> Path:
        return (
            self.root
            / f"v{_RENDER_CACHE_VERSION}"
            / fingerprint[:2]
            / fingerprint
            / f"z{int(focus_index)}"
            / f"preview-edge-{max(1, int(maximum_edge))}.png"
        )

    def load_preview(
        self,
        fingerprint: str,
        *,
        focus_index: int,
        maximum_edge: int,
    ) -> QImage:
        if self.byte_limit <= 0:
            return QImage()
        path = self._preview_path(fingerprint, focus_index, maximum_edge)
        try:
            image = QImage(str(path))
            if image.isNull():
                return QImage()
            os.utime(path, None)
            return image
        except OSError:
            return QImage()

    def load(
        self,
        fingerprint: str,
        *,
        focus_index: int,
        tile_id: int,
        lod: int,
    ) -> QImage:
        if self.byte_limit <= 0 or lod <= 0:
            return QImage()
        path = self._path(fingerprint, focus_index, tile_id, lod)
        try:
            image = QImage(str(path))
            if image.isNull():
                return QImage()
            os.utime(path, None)
            return image
        except OSError:
            return QImage()

    def store(
        self,
        fingerprint: str,
        image: QImage,
        *,
        focus_index: int,
        tile_id: int,
        lod: int,
    ) -> None:
        if self.byte_limit <= 0 or lod <= 0 or image.isNull():
            return
        path = self._path(fingerprint, focus_index, tile_id, lod)
        with self._lock:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                previous_size = path.stat().st_size if path.is_file() else 0
                temporary = path.with_name(
                    f".{path.stem}.{os.getpid()}.{get_ident()}.tmp.png"
                )
                if not image.save(str(temporary), "PNG"):
                    temporary.unlink(missing_ok=True)
                    return
                os.replace(temporary, path)
                stored_size = path.stat().st_size
                if self._root_state.known_total_bytes is None:
                    self._root_state.known_total_bytes = self._scan_total_bytes_locked()
                else:
                    self._root_state.known_total_bytes = max(
                        0,
                        self._root_state.known_total_bytes
                        - previous_size
                        + stored_size,
                    )
                try:
                    free = shutil.disk_usage(self.root).free
                except OSError:
                    free = _MIN_CACHE_FREE_RESERVE_BYTES
                if (
                    self._root_state.known_total_bytes > self.byte_limit
                    or free < _MIN_CACHE_FREE_RESERVE_BYTES
                ):
                    self._trim_locked()
            except OSError:
                try:
                    temporary.unlink(missing_ok=True)
                except (OSError, UnboundLocalError):
                    pass

    def store_preview(
        self,
        fingerprint: str,
        image: QImage,
        *,
        focus_index: int,
        maximum_edge: int,
    ) -> None:
        if self.byte_limit <= 0 or image.isNull():
            return
        path = self._preview_path(fingerprint, focus_index, maximum_edge)
        with self._lock:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                previous_size = path.stat().st_size if path.is_file() else 0
                temporary = path.with_name(
                    f".{path.stem}.{os.getpid()}.{get_ident()}.tmp.png"
                )
                if not image.save(str(temporary), "PNG"):
                    temporary.unlink(missing_ok=True)
                    return
                os.replace(temporary, path)
                stored_size = path.stat().st_size
                if self._root_state.known_total_bytes is None:
                    self._root_state.known_total_bytes = self._scan_total_bytes_locked()
                else:
                    self._root_state.known_total_bytes = max(
                        0,
                        self._root_state.known_total_bytes
                        - previous_size
                        + stored_size,
                    )
                try:
                    free = shutil.disk_usage(self.root).free
                except OSError:
                    free = _MIN_CACHE_FREE_RESERVE_BYTES
                if (
                    self._root_state.known_total_bytes > self.byte_limit
                    or free < _MIN_CACHE_FREE_RESERVE_BYTES
                ):
                    self._trim_locked()
            except OSError:
                try:
                    temporary.unlink(missing_ok=True)
                except (OSError, UnboundLocalError):
                    pass

    def clear(self) -> None:
        with self._lock:
            version_root = self.root / f"v{_RENDER_CACHE_VERSION}"
            if version_root.is_dir():
                shutil.rmtree(version_root, ignore_errors=True)
            self._root_state.known_total_bytes = 0

    def clear_fingerprint(self, fingerprint: str) -> None:
        with self._lock:
            fingerprint_root = (
                self.root
                / f"v{_RENDER_CACHE_VERSION}"
                / str(fingerprint)[:2]
                / str(fingerprint)
            )
            if fingerprint_root.is_dir():
                shutil.rmtree(fingerprint_root, ignore_errors=True)
            self._root_state.known_total_bytes = None

    def _scan_total_bytes_locked(self) -> int:
        version_root = self.root / f"v{_RENDER_CACHE_VERSION}"
        try:
            return sum(
                path.stat().st_size
                for path in version_root.rglob("*.png")
                if path.is_file()
            )
        except OSError:
            return 0

    def _trim_locked(self) -> None:
        if self.byte_limit <= 0:
            return
        version_root = self.root / f"v{_RENDER_CACHE_VERSION}"
        try:
            files = [path for path in version_root.rglob("*.png") if path.is_file()]
            records = [(path.stat().st_mtime_ns, path.stat().st_size, path) for path in files]
        except OSError:
            return
        total = sum(size for _mtime, size, _path in records)
        try:
            free = shutil.disk_usage(self.root).free
        except OSError:
            free = _MIN_CACHE_FREE_RESERVE_BYTES
        target = min(self.byte_limit, max(0, total + free - _MIN_CACHE_FREE_RESERVE_BYTES))
        if total <= target:
            self._root_state.known_total_bytes = total
            return
        for _mtime, size, path in sorted(records):
            try:
                path.unlink(missing_ok=True)
                total -= size
            except OSError:
                continue
            if total <= target:
                break
        self._root_state.known_total_bytes = total


class _DerivedCacheWriter:
    """Bounded low-priority writer so PNG encoding never blocks interaction."""

    def __init__(
        self,
        cache: DigitalSlideDerivedCache,
        fingerprint: str,
        *,
        byte_limit: int = 64 * 1024 * 1024,
    ) -> None:
        self._cache = cache
        self._fingerprint = fingerprint
        self._byte_limit = max(1, int(byte_limit))
        self._condition = Condition()
        self._pending: OrderedDict[tuple[object, ...], tuple[QImage, int]] = (
            OrderedDict()
        )
        self._pending_bytes = 0
        self._closed = False
        self._thread: Thread | None = None
        if self._cache.byte_limit > 0:
            self._thread = Thread(
                target=self._run,
                name="fdm-slide-derived-cache-writer",
                daemon=True,
            )
            self._thread.start()

    def submit_tile(
        self,
        image: QImage,
        *,
        focus_index: int,
        tile_id: int,
        lod: int,
    ) -> None:
        self._submit(
            ("tile", int(focus_index), int(tile_id), int(lod)),
            image,
        )

    def submit_preview(
        self,
        image: QImage,
        *,
        focus_index: int,
        maximum_edge: int,
    ) -> None:
        self._submit(
            ("preview", int(focus_index), int(maximum_edge)),
            image,
        )

    def _submit(self, key: tuple[object, ...], image: QImage) -> None:
        if self._thread is None or image.isNull():
            return
        image_bytes = max(0, int(image.sizeInBytes()))
        if image_bytes <= 0 or image_bytes > self._byte_limit:
            return
        with self._condition:
            if self._closed:
                return
            previous = self._pending.pop(key, None)
            if previous is not None:
                self._pending_bytes -= previous[1]
            self._pending[key] = (QImage(image), image_bytes)
            self._pending_bytes += image_bytes
            while self._pending and self._pending_bytes > self._byte_limit:
                _old_key, (_old_image, old_bytes) = self._pending.popitem(
                    last=False
                )
                self._pending_bytes = max(0, self._pending_bytes - old_bytes)
            self._condition.notify()

    def close(self, *, timeout: float = 2.0) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(max(0.0, float(timeout)))

    def is_alive(self) -> bool:
        return bool(self._thread is not None and self._thread.is_alive())

    def _run(self) -> None:
        while True:
            with self._condition:
                while not self._pending and not self._closed:
                    self._condition.wait()
                if not self._pending and self._closed:
                    return
                key, (image, image_bytes) = self._pending.popitem(last=False)
                self._pending_bytes = max(0, self._pending_bytes - image_bytes)
            if key[0] == "preview":
                self._cache.store_preview(
                    self._fingerprint,
                    image,
                    focus_index=int(key[1]),
                    maximum_edge=int(key[2]),
                )
            else:
                self._cache.store(
                    self._fingerprint,
                    image,
                    focus_index=int(key[1]),
                    tile_id=int(key[2]),
                    lod=int(key[3]),
                )


class DigitalSlideRenderer:
    """One long-lived, thread-affine SQLite renderer for an active slide."""

    def __init__(
        self,
        source_path: str | Path,
        manifest: DigitalSlideManifest,
        *,
        source_identity: str | Path | None = None,
        source_stat: tuple[int, int] | None = None,
        cache_root: str | Path,
        disk_cache_bytes: int,
        result_callback: Callable[[DigitalSlideRenderFrame], None],
        failure_callback: Callable[[DigitalSlideRenderFailure], None],
        memory_cache_bytes: int | None = None,
        match_viewport_pixels: bool = False,
    ) -> None:
        self.source_path = Path(source_path)
        self.manifest = manifest
        self._match_viewport_pixels = match_viewport_pixels
        self._result_callback = result_callback
        self._failure_callback = failure_callback
        self._derived_cache = DigitalSlideDerivedCache(
            cache_root,
            byte_limit=disk_cache_bytes,
        )
        self._fingerprint = self._derived_cache.source_fingerprint(
            self.source_path,
            manifest,
            source_identity=source_identity,
            source_stat=source_stat,
        )
        self._cache_writer = _DerivedCacheWriter(
            self._derived_cache,
            self._fingerprint,
        )
        self._local_jpeg = (
            str((manifest.metadata or {}).get("tile_codec")).lower() in {"jpeg", "jpg"}
            and not is_network_file_path(self.source_path)
        )
        self._budget = SlideCacheBudget(memory_cache_bytes)
        self._memory_cache_limit = self._budget.limit
        self._region_lock = Lock()
        self._regions: OrderedDict[tuple, DigitalSlideRenderFrame] = OrderedDict()
        self._edge_preview: tuple[int, QImage] | None = None
        self._edge_focus: int | None = None
        self._unused: set[tuple] = set()
        self._region_bytes = 0
        self._region_hits = 0
        self._preloaded_bytes = 0
        self._unused_preload_bytes = 0
        self._preload_failures = 0
        self._last_hits = 0
        self._requested_region_hits = 0
        self._warming = False
        self._last_motion_at = 0.
        self._front_anchor = (0., 0.)
        self._native_anchor_key: tuple | None = None
        self._workers = max(1, min(6, (os.cpu_count() or 2) - 1))
        self._pool = ThreadPoolExecutor(self._workers, thread_name_prefix="fdm-tile")
        self._reused_pixels = 0
        self._memory_cache: OrderedDict[tuple[int, int, int], QImage] = OrderedDict()
        self._memory_cache_bytes = 0
        self._last_lod: dict[tuple[str, int], int] = {}
        self._condition = Condition()
        self._latest_warm: DigitalSlideRenderRequest | None = None
        self._paused_warm: DigitalSlideRenderRequest | None = None
        self._idle_preview: DigitalSlideRenderRequest | None = None
        self._latest_probe: DigitalSlideRenderRequest | None = None
        self._latest_coarse: DigitalSlideRenderRequest | None = None
        self._latest_display: DigitalSlideRenderRequest | None = None
        self._latest_native: DigitalSlideRenderRequest | None = None
        self._latest_loupe: DigitalSlideRenderRequest | None = None
        self._loupe_id: int | None = None
        self._latest_overview: DigitalSlideRenderRequest | None = None
        self._active_request: DigitalSlideRenderRequest | None = None
        self._latest_generation = 0
        self._closed = False
        self._submitted = 0
        self._completed = 0
        self._cancelled = 0
        self._stale_dropped = 0
        self._decoded_tiles = 0
        self._memory_hits = 0
        self._disk_hits = 0
        self._descriptor_queries = 0
        self._scaled_decodes = 0
        self._preview_memory_hits = 0
        self._preview_disk_hits = 0
        self._preview_source_hits = 0
        self._progressive_frames = 0
        self._display_frame_hits = 0
        self._exact_frame_reuses = 0
        self._last_preview_ms = 0.0
        self._last_coarse_ms = 0.0
        self._last_final_ms = 0.0
        self._thread = Thread(
            target=self._run,
            name=f"fdm-slide-renderer-{self.source_path.name}",
            daemon=True,
        )
        self._thread.start()

    @property
    def fingerprint(self) -> str:
        return self._fingerprint

    def submit(self, request: DigitalSlideRenderRequest) -> None:
        with self._condition:
            if self._closed:
                return
            if request.generation < self._latest_generation:
                return
            # A cursor sample follows the camera. It cannot invalidate a
            # viewport request or occupy its queue slot.
            if request.purpose != "loupe":
                self._advance_generation_locked(int(request.generation))
            if request.purpose == "warm":
                self._latest_warm = request
                self._condition.notify()
                return
            if request.purpose == "preview" and request.browse:
                # A spare same-plane jump preview must not interrupt visible
                # work or neighbour preloading.
                self._idle_preview = request
            elif request.purpose == "preview":
                self._idle_preview = None
                self._latest_probe = request
            elif request.purpose in {"coarse", "focus_preview"}:
                self._latest_coarse = request
            elif request.purpose == "native":
                self._latest_native = request
            elif request.purpose == "loupe":
                self._latest_loupe = request
                self._loupe_id = request.request_id
            elif request.purpose == "overview":
                self._latest_overview = request
            else:
                self._latest_display = request
            self._submitted += 1
            self._condition.notify()

    def cancel_loupe(self, request_id: int) -> None:
        """Drop a pending sample or stop the active one between tiles."""
        with self._condition:
            if self._loupe_id == request_id:
                self._latest_loupe = None
                self._loupe_id = None

    def advance_generation(self, generation: int) -> None:
        """Cancel obsolete work even when the canvas hits its frame cache."""

        with self._condition:
            if self._closed:
                return
            self._advance_generation_locked(int(generation))
            self._condition.notify_all()

    def edge_preview(self, focus: int, *, prepare: bool) -> QImage | None:
        """Supply a missing pan edge from the displayed Z on the next tick.

        Keep one small source overview, including a negative result for older
        slides. Unlike viewport requests, it remains valid across XY changes.
        """
        with self._region_lock:
            cached = self._edge_preview
            if cached is not None and cached[0] == focus:
                return None if cached[1].isNull() else cached[1]
            if prepare:
                self._edge_focus = focus
        return None

    def _prepare_edge_preview(self, store: DigitalSlideStore) -> None:
        with self._region_lock:
            focus, self._edge_focus = self._edge_focus, None
            if focus is None or (self._edge_preview is not None and self._edge_preview[0] == focus):
                return
        if self._budget.pressure or self._budget.limit < 16 * 1024**2:
            return
        try:
            image = store.read_focus_overview(focus)
        except Exception:
            self._preload_failures += 1
            image = QImage()
        with self._region_lock:
            self._edge_preview = (focus, image)

    def _advance_generation_locked(self, generation: int) -> None:
        if generation <= self._latest_generation:
            return
        self._latest_generation = generation
        for name in (
            "_latest_warm",
            "_idle_preview",
            "_latest_probe",
            "_latest_coarse",
            "_latest_display",
            "_latest_native",
            "_latest_loupe",
            "_latest_overview",
        ):
            pending = getattr(self, name)
            if pending is not None and pending.generation < generation:
                setattr(self, name, None)

    def close(self, *, timeout: float = 2.0) -> None:
        with self._condition:
            self._closed = True
            self._latest_warm = None
            self._idle_preview = None
            self._latest_probe = None
            self._latest_coarse = None
            self._latest_display = None
            self._latest_native = None
            self._latest_loupe = None
            self._loupe_id = None
            self._latest_overview = None
            self._condition.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=max(0.0, float(timeout)))
        if not self._thread.is_alive():
            self._memory_cache.clear()
            self._memory_cache_bytes = 0
        self._cache_writer.close(timeout=timeout)

    def is_alive(self) -> bool:
        return self._thread.is_alive() or self._cache_writer.is_alive()

    def clear_derived_cache(self) -> None:
        self._derived_cache.clear_fingerprint(self._fingerprint)

    def record_canvas_cache_hit(self, *, exact: bool) -> None:
        """Account for a final frame restored synchronously by the canvas."""

        with self._condition:
            self._display_frame_hits += 1
            if exact:
                self._exact_frame_reuses += 1

    def record_preview_memory_hit(self) -> None:
        with self._condition:
            self._preview_memory_hits += 1

    def stats(self) -> DigitalSlideRendererStats:
        with self._condition:
            pending = int(self._active_request is not None) + int(
                self._latest_probe is not None
            ) + int(
                self._latest_coarse is not None
            ) + int(
                self._latest_display is not None
            ) + int(
                self._latest_native is not None
            ) + int(
                self._latest_loupe is not None
            ) + int(self._latest_overview is not None) + int(self._idle_preview is not None)
            return DigitalSlideRendererStats(
                submitted=self._submitted,
                completed=self._completed,
                cancelled=self._cancelled,
                stale_dropped=self._stale_dropped,
                decoded_tiles=self._decoded_tiles,
                memory_hits=self._memory_hits,
                disk_hits=self._disk_hits,
                memory_bytes=self._memory_cache_bytes + self._region_bytes,
                memory_limit_bytes=self._budget.limit,
                region_bytes=self._region_bytes,
                region_hits=self._region_hits,
                preloaded_bytes=self._preloaded_bytes,
                unused_preload_bytes=self._unused_preload_bytes,
                preload_failures=self._preload_failures,
                decode_workers=self._workers,
                reused_pixels=self._reused_pixels,
                pending_requests=pending,
                descriptor_queries=self._descriptor_queries,
                scaled_decodes=self._scaled_decodes,
                preview_memory_hits=self._preview_memory_hits,
                preview_disk_hits=self._preview_disk_hits,
                preview_source_hits=self._preview_source_hits,
                progressive_frames=self._progressive_frames,
                display_frame_hits=self._display_frame_hits,
                exact_frame_reuses=self._exact_frame_reuses,
                last_preview_ms=self._last_preview_ms,
                last_coarse_ms=self._last_coarse_ms,
                last_final_ms=self._last_final_ms,
                late_frames=self._stale_dropped,
            )

    def _take_request(self) -> DigitalSlideRenderRequest | None:
        order = ("_latest_probe", "_latest_coarse", "_latest_display", "_latest_native",
                 "_latest_loupe", "_latest_overview", "_latest_warm", "_idle_preview")
        while True:
            with self._condition:
                if self._closed:
                    return None
                for name in order:
                    request = getattr(self, name)
                    if request is not None:
                        setattr(self, name, None)
                        self._active_request = request
                        return request
                if self._condition.wait(timeout=2.):
                    continue
            # Sampling and releasing large images must not block GUI submit().
            self._resize_caches(active=False)

    def _finish_request(self, request: DigitalSlideRenderRequest) -> None:
        with self._condition:
            if self._active_request is request:
                self._active_request = None

    def _run(self) -> None:
        store: DigitalSlideStore | None = None
        try:
            store = DigitalSlideStore(self.source_path)
            store.open_read_only()
            store.set_decoded_image_cache_budget(max_images=0, max_bytes=0)
        except Exception as exc:  # noqa: BLE001 - publish worker startup failure
            message = f"{type(exc).__name__}: {exc}"
            if store is not None:
                try:
                    store.close()
                except Exception:
                    pass
            # Keep the worker alive in a terminal failure loop.  Explicit retry
            # requests then receive a deterministic error instead of entering
            # a dead queue after the first failed open.
            while True:
                failed_request = self._take_request()
                if failed_request is None:
                    self._pool.shutdown(cancel_futures=True)
                    self._budget.close()
                    return
                self._finish_request(failed_request)
                self._failure_callback(
                    DigitalSlideRenderFailure(
                        request_id=failed_request.request_id,
                        purpose=failed_request.purpose,
                        focus_index=failed_request.focus_index,
                        message=message,
                        generation=failed_request.generation,
                    )
                )
        try:
            while True:
                request = self._take_request()
                if request is None:
                    return
                self._resize_caches(active=True)
                if request.purpose == "warm":
                    self._finish_request(request)
                    self._warm_regions(store, request)
                    continue
                if request.uses_regions:
                    self._prepare_edge_preview(store)
                try:
                    frame = self._render(store, request)
                except Exception as exc:  # noqa: BLE001 - publish worker failure
                    current = self._is_current(request)
                    self._finish_request(request)
                    if current:
                        self._failure_callback(
                            DigitalSlideRenderFailure(
                                request_id=request.request_id,
                                purpose=request.purpose,
                                focus_index=request.focus_index,
                                message=f"{type(exc).__name__}: {exc}",
                                generation=request.generation,
                            )
                        )
                    continue
                if frame is None:
                    with self._condition:
                        self._cancelled += 1
                    self._finish_request(request)
                    continue
                if not self._is_current(request):
                    with self._condition:
                        self._stale_dropped += 1
                        reuse = self._nearby_pan_pending()
                    if reuse:
                        # Never publish the superseded camera. Its real slide
                        # coordinates and front strips can serve the next paint.
                        self._remember_region(frame, request, preload=True)
                        self._warm_regions(store, replace(request, force_lod=frame.lod))
                    self._finish_request(request)
                    continue
                with self._condition:
                    self._completed += 1
                    if request.purpose in {"preview", "overview"}:
                        self._last_preview_ms = float(frame.elapsed_ms)
                    elif request.purpose in {"coarse", "focus_preview"}:
                        self._last_coarse_ms = float(frame.elapsed_ms)
                    elif request.purpose != "loupe":
                        self._last_final_ms = float(frame.elapsed_ms)
                self._finish_request(request)
                if request.uses_regions:
                    self._remember_region(frame, request, preload=False)
                self._result_callback(frame)
                if (
                    request.purpose in {"coarse", "display"}
                    and request.preview_max_edge > 0
                    and _rect_contains_slide(request.source_rect, self.manifest)
                ):
                    preview = _whole_slide_preview_image(
                        frame,
                        self.manifest,
                        maximum_edge=int(request.preview_max_edge),
                    )
                    if not preview.isNull():
                        self._cache_writer.submit_preview(
                            preview,
                            focus_index=request.focus_index,
                            maximum_edge=int(request.preview_max_edge),
                        )
                if request.uses_regions:
                    self._warm_regions(store, replace(request, force_lod=frame.lod))
                elif request.purpose == "display":
                    try:
                        self._prefetch(store, request, frame.lod)
                    except Exception:
                        # Speculative reads must never terminate the renderer.
                        self._preload_failures += 1
        finally:
            try:
                if store is not None:
                    store.close()
            except Exception:
                pass
            self._memory_cache.clear()
            self._memory_cache_bytes = 0
            self._trim_regions(0)
            self._edge_preview = None
            self._pool.shutdown(cancel_futures=True)
            self._budget.close()

    def _is_current(self, request: DigitalSlideRenderRequest) -> bool:
        with self._condition:
            if self._closed or request.generation < self._latest_generation:
                return False
            if request.purpose == "loupe":
                return self._loupe_id == request.request_id
            latest = self._pending_for_purpose(request.purpose)
            return latest is None or latest.request_id <= request.request_id

    def _pending_for_purpose(
        self,
        purpose: str,
    ) -> DigitalSlideRenderRequest | None:
        if purpose == "preview":
            return self._latest_probe
        if purpose in {"coarse", "focus_preview"}:
            return self._latest_coarse
        if purpose == "native":
            return self._latest_native
        if purpose == "overview":
            return self._latest_overview
        return self._latest_display

    def _nearby_pan_pending(self) -> bool:
        """Keep one useful in-flight field during fast XY/Z input. Caller holds the condition."""
        active = self._active_request
        if (active is None or not active.uses_regions or self._budget.pressure
                or not active.focus_direction or not any(active.velocity_px_per_second)):
            return False
        latest = self._pending_for_purpose(active.purpose)
        if (latest is None or latest.generation <= active.generation
                or active.browse != latest.browse
                or active.focus_index != latest.focus_index
                or active.output_size_px != latest.output_size_px
                or active.device_pixel_ratio != latest.device_pixel_ratio
                or active.force_lod != latest.force_lod
                or active.blend_width != latest.blend_width):
            return False
        x, y, w, h = active.source_rect
        return (latest.source_rect[2:] == (w, h) and abs(latest.source_rect[0] - x) <= w / 8
                and abs(latest.source_rect[1] - y) <= h / 8)

    def _should_cancel(
        self,
        request: DigitalSlideRenderRequest,
    ) -> bool:
        with self._condition:
            if self._closed:
                return True
            # The wheel can catch a field while it is decoding. Finish just
            # that identical field, then let the foreground request pick it
            # up under its own id. A different XY, Z or blend still cancels.
            if (self._warming and request.purpose == "native"
                    and self._latest_native is not None
                    and self._region_key(request) == self._region_key(self._latest_native)):
                return False
            if request.generation < self._latest_generation:
                return not self._nearby_pan_pending()
            if request.purpose == "loupe":
                if self._loupe_id != request.request_id:
                    return True
                if any((self._latest_probe, self._latest_coarse, self._latest_display, self._latest_native)):
                    # Yield to the camera even within one generation. The
                    # cursor may be stationary, so retain its latest request.
                    self._latest_loupe = request
                    return True
                return False
            if request.purpose == "warm" or self._warming:
                return any((self._latest_probe, self._latest_coarse, self._latest_display,
                            self._latest_native, self._latest_loupe, self._latest_warm))
            if request.purpose == "overview" and (
                self._latest_probe is not None
                or self._latest_coarse is not None
                or self._latest_display is not None
                or self._latest_native is not None
            ):
                return True
            if request.purpose in {"native", "display"} and (
                self._latest_probe is not None
                or self._latest_coarse is not None
            ):
                return True
            if request.purpose == "coarse" and (
                self._latest_display is not None
                or self._latest_native is not None
            ):
                # The settle timer has fired.  Preserve any already-published
                # progressive snapshot, then yield the single renderer thread
                # to the final current-focus request immediately.
                return True
            latest = self._pending_for_purpose(request.purpose)
            if latest is None or latest.request_id <= request.request_id:
                return False
            if latest.focus_index != request.focus_index:
                return True
            return not _rects_intersect(latest.source_rect, request.source_rect)

    def _descriptors_in_rect(
        self,
        store: DigitalSlideStore,
        focus_index: int,
        rect: tuple[float, float, float, float],
    ) -> tuple[DigitalSlideTileDescriptor, ...]:
        x, y, width, height = rect
        self._descriptor_queries += 1
        return tuple(
            store.list_tile_descriptors_in_rect(
                z_index=int(focus_index),
                x=float(x),
                y=float(y),
                width=float(width),
                height=float(height),
            )
        )

    def _render(
        self,
        store: DigitalSlideStore,
        request: DigitalSlideRenderRequest,
    ) -> DigitalSlideRenderFrame | None:
        started = monotonic()
        x, y, width, height = request.source_rect
        output_width = max(1, int(request.output_size_px[0]))
        output_height = max(1, int(request.output_size_px[1]))
        if request.purpose == "native" and not self._warming and request.force_lod == 0:
            cached = self.cached_native_frame(request)
            if cached is not None:
                return replace(cached, request_id=request.request_id, generation=request.generation,
                               elapsed_ms=0., decoded_tiles=0, cache_hits=1)
        if request.purpose == "focus_preview":
            # Adjacent native planes are prepared at full resolution. Use a
            # complete hit for the atomic handoff without downsampling it or
            # promoting speculative pixels to the mounted measurement field.
            full = replace(request, output_size_px=(round(width), round(height)))
            ready = self.browse_regions(full, exact_only=True)
            if ready:
                return replace(
                    ready[0], request_id=request.request_id, generation=request.generation,
                    purpose=request.purpose, quality=request.quality, pixel_exact=False,
                    elapsed_ms=0., decoded_tiles=0, cache_hits=1,
                )
        if request.purpose in {"preview", "overview"}:
            preview_edge = max(
                1,
                int(request.preview_max_edge)
                if request.preview_max_edge > 0
                else max(output_width, output_height),
            )
            cached_preview = self._derived_cache.load_preview(
                self._fingerprint,
                focus_index=request.focus_index,
                maximum_edge=preview_edge,
            )
            if not cached_preview.isNull():
                self._preview_disk_hits += 1
                image = cached_preview.scaled(
                    output_width,
                    output_height,
                    Qt.AspectRatioMode.IgnoreAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
                return DigitalSlideRenderFrame(
                    request_id=request.request_id,
                    purpose=request.purpose,
                    source_rect=request.source_rect,
                    output_size_px=request.output_size_px,
                    focus_index=request.focus_index,
                    device_pixel_ratio=request.device_pixel_ratio,
                    lod=_lod_for_scale(
                        width,
                        height,
                        output_width,
                        output_height,
                    ),
                    image=image,
                    elapsed_ms=(monotonic() - started) * 1000.0,
                    decoded_tiles=0,
                    cache_hits=1,
                    generation=request.generation,
                    quality="coarse",
                    pixel_exact=False,
                )
            legacy_overview = store.read_focus_overview(
                request.focus_index,
                maximum_edge=preview_edge,
            )
            if not legacy_overview.isNull():
                self._preview_source_hits += 1
                image = legacy_overview.scaled(
                    output_width,
                    output_height,
                    Qt.AspectRatioMode.IgnoreAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
                self._cache_writer.submit_preview(
                    legacy_overview,
                    focus_index=request.focus_index,
                    maximum_edge=preview_edge,
                )
                return DigitalSlideRenderFrame(
                    request_id=request.request_id,
                    purpose=request.purpose,
                    source_rect=request.source_rect,
                    output_size_px=request.output_size_px,
                    focus_index=request.focus_index,
                    device_pixel_ratio=request.device_pixel_ratio,
                    lod=_lod_for_scale(
                        width,
                        height,
                        output_width,
                        output_height,
                    ),
                    image=image,
                    elapsed_ms=(monotonic() - started) * 1000.0,
                    decoded_tiles=0,
                    cache_hits=1,
                    generation=request.generation,
                    quality="coarse",
                    pixel_exact=False,
                )
            if request.purpose == "preview":
                placeholder = QImage(
                    output_width,
                    output_height,
                    QImage.Format.Format_RGB32,
                )
                placeholder.fill(QColor("#E6E6E6"))
                return DigitalSlideRenderFrame(
                    request_id=request.request_id,
                    purpose=request.purpose,
                    source_rect=request.source_rect,
                    output_size_px=request.output_size_px,
                    focus_index=request.focus_index,
                    device_pixel_ratio=request.device_pixel_ratio,
                    lod=_lod_for_scale(
                        width,
                        height,
                        output_width,
                        output_height,
                    ),
                    image=placeholder,
                    elapsed_ms=(monotonic() - started) * 1000.0,
                    decoded_tiles=0,
                    cache_hits=0,
                    generation=request.generation,
                    quality="placeholder",
                    pixel_exact=False,
                )
        lod = (
            max(0, int(request.force_lod))
            if request.force_lod is not None
            else self._lod_with_hysteresis(
                request,
                source_width=width,
                source_height=height,
                output_width=output_width,
                output_height=output_height,
            )
        )
        output = QImage(
            output_width,
            output_height,
            QImage.Format.Format_RGB32,
        )
        output.fill(QColor("#101820"))
        painter = QPainter(output)
        if not painter.isActive():
            raise RuntimeError("could not create digital-slide frame painter")
        scale_x = output_width / max(width, 1e-9)
        scale_y = output_height / max(height, 1e-9)
        exact_viewport = (self._match_viewport_pixels and not request.browse
                          and scale_x == scale_y == 1.0 and lod == 0)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, not exact_viewport)
        covered = QRegion()
        coverage_rects: list[tuple[float, float, float, float]] = []
        decoded_before = self._decoded_tiles
        hits_before = self._memory_hits + self._disk_hits
        descriptors = list(
            self._descriptors_in_rect(
                store,
                request.focus_index,
                request.source_rect,
            )
        )
        if self._match_viewport_pixels:
            # Match DigitalSlideStore.render_viewport for exports and analysis.
            # Acquisition order can run right-to-left on alternating rows.
            descriptors.sort(key=lambda tile: tile.tile_id)
        if request.browse and request.purpose == "display":
            missing = self._copy_regions(painter, request, lod, output.rect())
            if missing != QRegion(output.rect()):
                painter.setClipRegion(missing)
                needed = []
                for descriptor in descriptors:
                    target = QRectF((descriptor.x - x) * scale_x, (descriptor.y - y) * scale_y,
                                    descriptor.width * scale_x, descriptor.height * scale_y)
                    if missing.intersects(target.toAlignedRect()):
                        needed.append(descriptor)
                    else:
                        part = _descriptor_source_intersection(descriptor, request.source_rect)
                        if part is not None:
                            coverage_rects.append(part)
                descriptors = needed
        if request.purpose == "coarse":
            descriptors.sort(key=_progressive_descriptor_key)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#E6E6E6"))
            for descriptor in descriptors:
                target = QRectF(
                    (descriptor.x - x) * scale_x,
                    (descriptor.y - y) * scale_y,
                    descriptor.width * scale_x,
                    descriptor.height * scale_y,
                )
                target_int = target.toAlignedRect().intersected(output.rect())
                if not target_int.isEmpty():
                    painter.drawRect(target_int)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QColor("#C6CDD2"))
            for descriptor in descriptors:
                target = QRectF(
                    (descriptor.x - x) * scale_x,
                    (descriptor.y - y) * scale_y,
                    descriptor.width * scale_x,
                    descriptor.height * scale_y,
                )
                target_int = target.toAlignedRect().intersected(output.rect())
                if target_int.width() >= 8 and target_int.height() >= 8:
                    painter.drawLine(target_int.topLeft(), target_int.bottomRight())
                    painter.drawLine(target_int.topRight(), target_int.bottomLeft())
        last_progressive_publish = monotonic()
        try:
            images = self._ordered_tiles(store, request, descriptors, lod)
            for descriptor_index, (descriptor, image) in enumerate(images):
                if self._should_cancel(request):
                    return None
                if image.isNull():
                    if request.browse or request.purpose in {"native", "warm"}:
                        raise ValueError(f"Cannot decode slide tile {descriptor.tile_id}")
                    continue
                if exact_viewport and (image.width(), image.height()) != (descriptor.width, descriptor.height):
                    # A short tile must not be stretched into missing pixels.
                    # Apply the same intersection as the native crop reader.
                    descriptor = replace(descriptor, width=min(descriptor.width, image.width()),
                                         height=min(descriptor.height, image.height()))
                    image = image.copy(0, 0, descriptor.width, descriptor.height)
                target = QRectF(
                    (descriptor.x - x) * scale_x,
                    (descriptor.y - y) * scale_y,
                    descriptor.width * scale_x,
                    descriptor.height * scale_y,
                )
                target_int = target.toAlignedRect().intersected(output.rect())
                if target_int.isEmpty():
                    continue
                coverage = _descriptor_source_intersection(
                    descriptor,
                    request.source_rect,
                )
                if coverage is not None:
                    coverage_rects.append(coverage)
                if request.blend_width <= 0 or covered.isEmpty():
                    painter.drawImage(target, image)
                    covered = covered.united(QRegion(target_int))
                else:
                    overlap = QRegion(target_int).intersected(covered)
                    if overlap.isEmpty():
                        painter.drawImage(target, image)
                        covered = covered.united(QRegion(target_int))
                    else:
                        edge_x = max(1, int(round(request.blend_width * scale_x)))
                        edge_y = max(1, int(round(request.blend_width * scale_y)))
                        # Local strips must blend at acquisition tile edges,
                        # never at an arbitrary edge of a clipped strip.
                        bounds = target.toAlignedRect() if request.browse else target_int
                        edge = QRegion(
                            QRect(bounds.left(), bounds.top(), edge_x, bounds.height())
                        )
                        edge = edge.united(
                            QRegion(
                                QRect(
                                    bounds.right() - edge_x + 1,
                                    bounds.top(),
                                    edge_x,
                                    bounds.height(),
                                )
                            )
                        )
                        edge = edge.united(
                            QRegion(
                                QRect(
                                    bounds.left(),
                                    bounds.top(),
                                    bounds.width(),
                                    edge_y,
                                )
                            )
                        )
                        edge = edge.united(
                            QRegion(
                                QRect(
                                    bounds.left(),
                                    bounds.bottom() - edge_y + 1,
                                    bounds.width(),
                                    edge_y,
                                )
                            )
                        )
                        blend = overlap.intersected(edge)
                        opaque = QRegion(target_int).subtracted(blend)
                        if not opaque.isEmpty():
                            painter.save()
                            painter.setClipRegion(opaque, Qt.ClipOperation.IntersectClip)
                            painter.drawImage(target, image)
                            painter.restore()
                        if not blend.isEmpty():
                            painter.save()
                            painter.setOpacity(0.5)
                            if exact_viewport:
                                # Use the same sub-rect blit as render_viewport.
                                # Qt's clipped full-tile opacity path rounds
                                # some colour channels differently at seams.
                                for part in blend:
                                    source = QRectF(part).translated(-target.x(), -target.y())
                                    painter.drawImage(QRectF(part), image, source)
                            else:
                                painter.setClipRegion(blend, Qt.ClipOperation.IntersectClip)
                                painter.drawImage(target, image)
                            painter.restore()
                        covered = covered.united(QRegion(target_int))
                now = monotonic()
                if (
                    request.purpose == "coarse"
                    and descriptor_index + 1 < len(descriptors)
                    and now - last_progressive_publish >= 0.05
                    and self._is_current(request)
                ):
                    painter.end()
                    self._progressive_frames += 1
                    self._result_callback(
                        DigitalSlideRenderFrame(
                            request_id=request.request_id,
                            purpose=request.purpose,
                            source_rect=request.source_rect,
                            output_size_px=request.output_size_px,
                            focus_index=request.focus_index,
                            device_pixel_ratio=request.device_pixel_ratio,
                            lod=lod,
                            image=QImage(output),
                            elapsed_ms=(now - started) * 1000.0,
                            decoded_tiles=self._decoded_tiles - decoded_before,
                            cache_hits=(self._memory_hits + self._disk_hits) - hits_before,
                            generation=request.generation,
                            quality="coarse",
                            pixel_exact=False,
                            coverage_rects=tuple(coverage_rects),
                            complete=False,
                        )
                    )
                    if not painter.begin(output):
                        raise RuntimeError("could not resume digital-slide painter")
                    painter.setRenderHint(
                        QPainter.RenderHint.SmoothPixmapTransform,
                        True,
                    )
                    last_progressive_publish = now
            if self._should_cancel(request):
                return None
        finally:
            painter.end()
        return DigitalSlideRenderFrame(
            request_id=request.request_id,
            purpose=request.purpose,
            source_rect=request.source_rect,
            output_size_px=request.output_size_px,
            focus_index=request.focus_index,
            device_pixel_ratio=request.device_pixel_ratio,
            lod=lod,
            image=output,
            elapsed_ms=(monotonic() - started) * 1000.0,
            decoded_tiles=self._decoded_tiles - decoded_before,
            cache_hits=(self._memory_hits + self._disk_hits) - hits_before,
            generation=request.generation,
            quality=request.quality,
            pixel_exact=request.purpose == "native" and lod == 0,
            coverage_rects=tuple(coverage_rects),
        )

    def _lod_with_hysteresis(
        self,
        request: DigitalSlideRenderRequest,
        *,
        source_width: float,
        source_height: float,
        output_width: int,
        output_height: int,
    ) -> int:
        ratio = max(
            float(source_width) / max(1, int(output_width)),
            float(source_height) / max(1, int(output_height)),
            1.0,
        )
        candidate = _lod_for_scale(
            source_width,
            source_height,
            output_width,
            output_height,
        )
        key = (request.purpose, int(request.focus_index))
        previous = self._last_lod.get(key)
        if previous is not None and candidate == previous + 1:
            transition = float(1 << candidate)
            if ratio < transition * 1.15:
                candidate = previous
        elif not request.browse and previous is not None and candidate == previous - 1:
            transition = float(1 << previous)
            if ratio > transition / 1.15:
                candidate = previous
        candidate = max(0, min(16, candidate))
        self._last_lod[key] = candidate
        return candidate

    @staticmethod
    def _tile_size(descriptor: DigitalSlideTileDescriptor, lod: int) -> tuple[int, int]:
        return (max(1, math.ceil(descriptor.width / (1 << lod))),
                max(1, math.ceil(descriptor.height / (1 << lod))))

    def _use_disk_tile(self, lod: int) -> bool:
        if lod <= 0 or not self._derived_cache.byte_limit:
            return False
        # Local half-size JPEG decoding runs in parallel and is much cheaper
        # than serially inflating the corresponding large PNG derivatives.
        browse = self._warming or (self._active_request and self._active_request.browse)
        return not (self._local_jpeg and lod == 1 and browse)

    def _cached_tile(self, descriptor: DigitalSlideTileDescriptor, lod: int) -> QImage | None:
        key = (descriptor.z_index, descriptor.tile_id, lod)
        # Prefer memory to decompressing the derived PNG on disk.
        for level in range(lod, -1, -1):
            source = (descriptor.z_index, descriptor.tile_id, level)
            image = self._memory_cache.get(source)
            if image is None:
                continue
            self._memory_cache.move_to_end(source)
            self._memory_hits += 1
            if level != lod:
                image = image.scaled(*self._tile_size(descriptor, lod),
                                     Qt.AspectRatioMode.IgnoreAspectRatio,
                                     Qt.TransformationMode.SmoothTransformation)
                self._remember_tile(key, image)
            return image
        if self._use_disk_tile(lod):
            cached = self._derived_cache.load(
                self._fingerprint, focus_index=descriptor.z_index,
                tile_id=descriptor.tile_id, lod=lod,
            )
            if not cached.isNull():
                self._disk_hits += 1
                self._remember_tile(key, cached)
                return cached
        return None

    def _ordered_tiles(
        self, store: DigitalSlideStore, request: DigitalSlideRenderRequest,
        descriptors: list[DigitalSlideTileDescriptor], lod: int,
    ) -> Iterator[tuple[DigitalSlideTileDescriptor, QImage]]:
        """Bound the decode window and preserve SQLite order for blending."""
        parallel = request.browse or request.purpose in {"native", "warm"}
        workers = self._workers if parallel and not self._budget.pressure else 1
        if descriptors:
            largest = max(math.prod(self._tile_size(d, lod)) for d in descriptors)
            workers = min(workers, max(1, self._budget.limit // max(1, largest * 32)))
        if workers == 1 or len(descriptors) < 2:
            for descriptor in descriptors:
                if self._should_cancel(request):
                    return
                yield descriptor, self._tile_image(store, descriptor, lod)
            return

        # A field often spans four tiles on a machine with three decode
        # workers. The renderer can decode the last tile instead of blocking
        # on the pool, without increasing concurrency for large-area views.
        inline_last = (request.purpose == "native" and len(descriptors) == workers + 1
                       and workers == self._workers and workers < 6
                       and (workers + 1) * largest * 32 <= self._budget.limit)
        pending: OrderedDict[DigitalSlideTileDescriptor, Future[QImage] | QImage] = OrderedDict()
        remaining = iter(descriptors)
        try:
            while True:
                while len(pending) < workers + int(inline_last):
                    if self._should_cancel(request):
                        return
                    descriptor = next(remaining, None)
                    if descriptor is None:
                        break
                    if len(pending) == workers:
                        pending[descriptor] = self._tile_image(store, descriptor, lod)
                        continue
                    cached = self._cached_tile(descriptor, lod)
                    if cached is not None:
                        pending[descriptor] = cached
                    else:
                        packet = store.read_tile_payload(descriptor.tile_id)
                        if packet is None:
                            raise ValueError(f"Missing slide tile {descriptor.tile_id}")
                        pending[descriptor] = self._pool.submit(
                            decode_display_tile, *packet,
                            size=self._tile_size(descriptor, lod) if lod else None,
                        )
                if not pending:
                    return
                descriptor, value = pending.popitem(last=False)
                if isinstance(value, Future):
                    value = value.result()
                    self._accept_decode(descriptor, lod, value)
                yield descriptor, value
        finally:
            # Running decodes are still reusable after camera motion. Wait
            # at most one small batch, never drain a queue of obsolete views.
            for descriptor, future in pending.items():
                if isinstance(future, Future) and not future.cancel() and future.exception() is None:
                    self._accept_decode(descriptor, lod, future.result(), persist=False)

    def _tile_image(
        self, store: DigitalSlideStore, descriptor: DigitalSlideTileDescriptor, lod: int,
    ) -> QImage:
        image = self._cached_tile(descriptor, lod)
        if image is not None:
            return image
        if lod:
            width, height = self._tile_size(descriptor, lod)
            image = store.read_tile_image_scaled(descriptor.tile_id, width=width, height=height)
        else:
            image = store.read_tile_image(descriptor.tile_id)
        self._accept_decode(descriptor, lod, image)
        return image

    def _accept_decode(
        self, descriptor: DigitalSlideTileDescriptor, lod: int, image: QImage,
        *, persist: bool = True,
    ) -> None:
        if image.isNull():
            return
        self._decoded_tiles += 1
        self._scaled_decodes += int(lod > 0)
        self._remember_tile((descriptor.z_index, descriptor.tile_id, lod), image)
        if persist and not self._warming and self._use_disk_tile(lod):
            self._cache_writer.submit_tile(
                image, focus_index=descriptor.z_index, tile_id=descriptor.tile_id, lod=lod,
            )

    def _remember_tile(self, key: tuple[int, int, int], image: QImage) -> None:
        if image.isNull():
            return
        previous = self._memory_cache.pop(key, None)
        if previous is not None:
            self._memory_cache_bytes -= max(0, int(previous.sizeInBytes()))
        self._memory_cache[key] = image
        self._memory_cache_bytes += max(0, int(image.sizeInBytes()))
        self._trim_tiles()

    def _trim_tiles(self) -> None:
        while self._memory_cache and self._memory_cache_bytes > self._memory_cache_limit:
            _removed_key, removed = self._memory_cache.popitem(last=False)
            self._memory_cache_bytes = max(
                0,
                self._memory_cache_bytes - max(0, int(removed.sizeInBytes())),
            )

    def _resize_caches(self, *, active: bool) -> None:
        # Size up only after successful GUI reuse. A prefetch task hitting
        # its own raw tiles is not evidence that a larger cache is useful.
        hits = self._requested_region_hits + self._display_frame_hits
        limit = self._budget.refresh(
            self._memory_cache_bytes + self._region_bytes,
            active=active, reuse=hits > self._last_hits,
        )
        self._last_hits = hits
        if self._budget.pressure:
            # Speculative neighbourhoods go first. Visible GUI images are
            # independently referenced until replaced by a correct frame.
            self._trim_regions(0)
        else:
            self._trim_regions(limit // 3)
        self._memory_cache_limit = limit - self._region_bytes
        self._trim_tiles()

    def _trim_regions(self, limit: int) -> None:
        # Drop the final QImage references after the GUI can read the index.
        retired = []
        with self._region_lock:
            while self._regions and (self._region_bytes > limit or len(self._regions) > 384):
                key, frame = self._regions.popitem(last=False)
                self._region_bytes -= frame.image.sizeInBytes()
                self._unused.discard(key)
                retired.append(frame)

    @staticmethod
    def _region_key(request: DigitalSlideRenderRequest) -> tuple:
        # Native and display composition use different seam rules, even at 1:1.
        # A warm request preserves the originating camera's browse flag.
        return (request.focus_index, request.source_rect, request.output_size_px,
                request.device_pixel_ratio, request.blend_width, request.browse)

    def _remember_region(
        self, frame: DigitalSlideRenderFrame, request: DigitalSlideRenderRequest, *, preload: bool,
    ) -> None:
        size = frame.image.sizeInBytes()
        limit = self._budget.limit // 3
        if not size or size > limit or not frame.complete or frame.quality != "final":
            return
        key = self._region_key(request)
        with self._region_lock:
            previous = self._regions.get(key)
            if previous is not None:
                # A pan strip can coincide with an entire field near a slide
                # boundary. Only a true native render can upgrade that entry.
                if frame.pixel_exact and not previous.pixel_exact:
                    self._regions[key] = frame
                self._regions.move_to_end(key)
                return
            if request.purpose == "native" and not preload:
                # The canvas retains the latest exact field. Holding another
                # full field for every tiny pan would evict its neighbours.
                anchor = self._native_anchor_key
                if (anchor is not None and anchor in self._regions
                        and anchor[0] == key[0] and anchor[2:] == key[2:]):
                    x, y, w, h = request.source_rect
                    ax, ay = anchor[1][:2]
                    if abs(x - ax) < .4 * w and abs(y - ay) < .4 * h:
                        return
                self._native_anchor_key = key
        self._trim_regions(limit - size)
        self._memory_cache_limit = self._budget.limit - self._region_bytes - size
        self._trim_tiles()
        with self._region_lock:
            self._regions[key] = frame
            self._region_bytes += size
            if preload:
                self._unused.add(key)
                self._preloaded_bytes += size
                self._unused_preload_bytes += size

    def browse_regions(
        self, request: DigitalSlideRenderRequest, *, for_copy: bool = False,
        exact_only: bool = False,
    ) -> tuple[DigitalSlideRenderFrame, ...]:
        """Read immutable images only. No SQLite, resizing or decoding on the GUI thread."""
        key = self._region_key(request)
        x, y, w, h = request.source_rect
        ow, oh = request.output_size_px
        max_lod = _lod_for_scale(w, h, ow, oh) if request.browse else 0
        with self._region_lock:
            exact = self._regions.get(key)
            if exact is not None and exact.lod <= max_lod:
                keys = [key]
            elif exact_only:
                return ()
            else:
                # Prefer the most recent images and don't draw the same pixels
                # dozens of times during a long series of tiny translations.
                remaining = QRegion(QRect(0, 0, ow, oh))
                keys = []
                for k, frame in reversed(self._regions.items()):
                    if k[0] != key[0] or k[3:] != key[3:] or frame.lod > max_lod:
                        continue
                    left, top, width, height = frame.source_rect
                    fw, fh = frame.output_size_px
                    if (not _rects_intersect(frame.source_rect, request.source_rect)
                            or not math.isclose(width / fw, w / ow, rel_tol=1.e-6)
                            or not math.isclose(height / fh, h / oh, rel_tol=1.e-6)):
                        continue
                    rect = QRect(round((left-x)*ow/w), round((top-y)*oh/h), fw, fh)
                    if remaining.intersects(rect):
                        keys.append(k)
                        remaining = remaining.subtracted(QRegion(rect))
                        if remaining.isEmpty() or len(keys) >= 12:
                            break
                keys.reverse()
            frames = []
            for k in keys:
                frame = self._regions[k]
                self._regions.move_to_end(k)
                if k in self._unused:
                    self._unused.remove(k)
                    self._unused_preload_bytes -= frame.image.sizeInBytes()
                frames.append(frame)
            self._region_hits += len(frames)
            if not for_copy:
                self._requested_region_hits += len(frames)
            return tuple(frames)

    def cached_native_frame(self, request: DigitalSlideRenderRequest) -> DigitalSlideRenderFrame | None:
        """Reuse a complete, pixel-aligned field of the exact requested size."""
        if (request.browse or request.purpose != "native" or request.force_lod != 0
                or request.device_pixel_ratio != 1. or request.source_rect[2:] != request.output_size_px
                or not all(float(value).is_integer() for value in request.source_rect[:2])):
            return None
        fields = self.browse_regions(request, exact_only=True)
        if not fields:
            return None
        field = fields[0]
        if (field.purpose == "native" and field.pixel_exact and field.lod == 0
                and field.complete and field.quality == "final"
                and field.image.size().toTuple() == request.output_size_px):
            return field
        return None

    def _copy_regions(
        self, painter: QPainter, request: DigitalSlideRenderRequest, lod: int, output: QRect,
    ) -> QRegion:
        """Copy only grid-aligned pixels. Fractional pans recompose from tiles."""
        missing = QRegion(output)
        x, y, width, height = request.source_rect
        sx, sy = output.width() / width, output.height() / height
        for frame in reversed(self.browse_regions(request, for_copy=True)):
            left, top, w, h = frame.source_rect
            dx, dy = (left - x) * sx, (top - y) * sy
            if frame.lod != lod or any(abs(v - round(v)) > 1.e-6 for v in (dx, dy)):
                continue
            if abs(w*sx - frame.image.width()) > 1.e-6 or abs(h*sy - frame.image.height()) > 1.e-6:
                continue
            target = frame.image.rect().translated(round(dx), round(dy))
            if missing.intersects(target):
                painter.drawImage(target.topLeft(), frame.image)
                missing = missing.subtracted(QRegion(target))
                if missing.isEmpty():
                    break
        self._reused_pixels += output.width() * output.height() - sum(
            rect.width() * rect.height() for rect in missing
        )
        return missing

    def _native_focus_targets(
        self, request: DigitalSlideRenderRequest,
    ) -> Iterator[DigitalSlideRenderRequest]:
        """Schedule complete, independently mountable fields on the wheel grid."""
        last = len(self.manifest.focus_levels) - 1
        origin = request.focus_index
        step = max(1, request.focus_step)
        direction = -1 if request.focus_direction < 0 else 1
        # Reserve room for decoded tiles, neighbouring XY bands and other
        # views. On active Z scans use more of the adaptive budget.
        field_bytes = 4 * math.prod(request.output_size_px)
        capacity = min(32 if request.focus_direction else 16,
                       self._budget.limit // max(1, 14 * field_bytes))
        # Match the wheel's clamping, including a final short step. Protect
        # an immediate reversal, then spend three of four slots going forward.
        front = back = origin
        for index in range(capacity):
            ahead = index % (4 if request.focus_direction else 2) != 1
            next_front = min(last, max(0, front + direction * step))
            next_back = min(last, max(0, back - direction * step))
            if next_front != front and (ahead or next_back == back):
                z = front = next_front
            elif next_back != back:
                z = back = next_back
            else:
                break
            yield replace(request, purpose="native", focus_index=z, force_lod=0)

    def _warm_targets(
        self, request: DigitalSlideRenderRequest,
    ) -> Iterator[DigitalSlideRenderRequest]:
        manifest = self.manifest
        sides = [replace(request, source_rect=rect, output_size_px=size)
                 for rect, size in adjacent_regions(
                     request.source_rect, request.output_size_px,
                     (manifest.viewport_width, manifest.viewport_height),
                     (manifest.width, manifest.height), request.velocity_px_per_second,
                     native=not request.browse)]
        if not request.browse:
            # Use the native compositor for full Z fields. The surrounding
            # XY strips remain paint-only, regardless of their resolution.
            planes = list(self._native_focus_targets(request))
            if request.focus_direction:
                yield from planes[:6]
                yield from sides[:4]
                yield from planes[6:10]
                yield from sides[4:]
                yield from planes[10:]
            else:
                if any(request.velocity_px_per_second):
                    yield from sides[:4]
                    yield from planes[:2]
                    yield from sides[4:]
                    yield from planes[2:]
                else:
                    yield from planes[:4]
                    yield from sides[:4]
                    yield from planes[4:8]
                    yield from sides[4:]
                    yield from planes[8:]
            return
        direction = -1 if request.focus_direction < 0 else 1
        step = max(1, request.focus_step)
        count = len(manifest.focus_levels)
        offsets = (direction * step, -direction * step)
        focus = [replace(request, focus_index=request.focus_index + delta)
                 for delta in offsets if 0 <= request.focus_index + delta < count]
        if request.focus_direction:
            yield from focus
        yield from sides[:4]
        if not request.focus_direction:
            yield from focus
        yield from sides[4:]
        # Deeper look-ahead only while actually moving through Z.
        if request.focus_direction:
            for depth in range(2, 5):
                z = request.focus_index + direction * step * depth
                if 0 <= z < count:
                    yield replace(request, focus_index=z)

    def _advance_front(
        self, store: DigitalSlideStore, request: DigitalSlideRenderRequest,
    ) -> None:
        """Replenish one leading edge at a time during sustained movement."""
        x, y, w, h = request.source_rect
        ow, oh = request.output_size_px
        sx, sy = w / ow, h / oh
        ax, ay = self._front_anchor
        dx = (x - ax) / self.manifest.viewport_width
        dy = (y - ay) / self.manifest.viewport_height
        if max(abs(dx), abs(dy)) < .4:
            return
        # Extend across the travel direction. Native pans also need room
        # for a turn on either side through the next 0.4-field advance,
        # plus a short margin for decoding. Reset the stationary axis so
        # earlier motion cannot delay replenishment after a turn.
        vx, vy = request.velocity_px_per_second
        mx = math.ceil(self.manifest.viewport_width / sx)
        my = math.ceil(self.manifest.viewport_height / sy)
        if abs(dx) >= abs(dy):
            lead = min(my, max(-my, round(vy * .18 / sy)))
            guard = 0 if request.browse else math.ceil(.6 * my)
            left, top = (ow if dx > 0 else -mx), min(-guard, lead)
            width, height = mx, oh - top + max(guard, lead)
            next_anchor = (x, ay if vy or request.browse else y)
        else:
            lead = min(mx, max(-mx, round(vx * .18 / sx)))
            guard = 0 if request.browse else math.ceil(.6 * mx)
            left, top = min(-guard, lead), (oh if dy > 0 else -my)
            width, height = ow - left + max(guard, lead), my
            next_anchor = (ax if vx or request.browse else x, y)
        right = min(left + width, math.ceil((self.manifest.width - x) / sx))
        bottom = min(top + height, math.ceil((self.manifest.height - y) / sy))
        left = max(left, math.floor(-x / sx))
        top = max(top, math.floor(-y / sy))
        width, height = right - left, bottom - top
        if width <= 0 or height <= 0 or width * height * 4 > self._budget.limit // 8:
            return
        target = replace(request, source_rect=(x+left*sx, y+top*sy, width*sx, height*sy),
                         output_size_px=(width, height))
        frame = self._render(store, target)
        if frame is not None and not self._should_cancel(target):
            self._remember_region(frame, target, preload=True)
            self._front_anchor = next_anchor

    def _warm_regions(
        self, store: DigitalSlideStore, request: DigitalSlideRenderRequest,
    ) -> None:
        self._warming = True
        resumed = request is self._paused_warm
        self._paused_warm = None
        try:
            request = replace(request, purpose="warm", preview_max_edge=0)
            moving = any(request.velocity_px_per_second) and not request.focus_direction
            now = monotonic()
            if (moving and now - self._last_motion_at < .08
                    and not self._budget.pressure and not self._should_cancel(request)):
                self._advance_front(store, request)
            else:
                self._front_anchor = request.source_rect[:2]
            self._last_motion_at = now
            combined = request.focus_direction and any(request.velocity_px_per_second)
            if combined:
                # Protect the edges of the plane just published while the next
                # focus is loading. A whole Z stack at this XY would become
                # obsolete on the next pan tick and compete with foreground IO.
                for rect, size in leading_regions(
                    request.source_rect, request.output_size_px,
                    (self.manifest.width, self.manifest.height), request.velocity_px_per_second,
                ):
                    if self._should_cancel(request) or self._budget.pressure:
                        return
                    if 4 * math.prod(size) > self._budget.limit // 8:
                        continue
                    target = replace(request, source_rect=rect, output_size_px=size)
                    frame = self._render(store, target)
                    if frame is not None and not self._should_cancel(request):
                        self._remember_region(frame, target, preload=True)
                if not self._is_current(request):
                    return
            # Replenish the Z window during the wheel gesture itself. Wait
            # for a pause before spending bandwidth on a new XY neighbourhood.
            focusing = bool(request.focus_direction and not request.browse)
            # A cursor move isn't a new camera gesture. Restarting the idle
            # wait on every sample starves adjacent Z planes at 60 Hz.
            if not resumed and (not focusing or combined):
                with self._condition:
                    if self._condition.wait_for(
                        lambda: self._should_cancel(request), timeout=.032 if moving or combined else .012
                    ):
                        return
            # Limit work per generation even if neighbouring layers are
            # already cached. Never publish background output as a visible frame.
            allowance = self._budget.limit // 3 - 4 * math.prod(request.output_size_px)
            for index, target in enumerate(self._warm_targets(request)):
                delay = .035 if index == 1 and moving else 0.
                if focusing and target.purpose == "warm":
                    delay = max(0., now + .085 - monotonic())
                    focusing = False
                if delay:
                    with self._condition:
                        if self._condition.wait_for(lambda: self._should_cancel(request), timeout=delay):
                            break
                if self._should_cancel(target) or self._budget.pressure:
                    break
                size = 4 * math.prod(target.output_size_px)
                if size > allowance:
                    continue
                allowance -= size
                key = self._region_key(target)
                with self._region_lock:
                    existing = self._regions.get(key)
                    if existing is not None and (target.purpose != "native" or existing.pixel_exact):
                        self._regions.move_to_end(key)
                        continue
                frame = self._render(store, target)
                if frame is None or self._should_cancel(target):
                    break
                self._remember_region(frame, target, preload=True)
                self._resize_caches(active=False)
        except Exception:
            # A failed speculative read must not abort foreground rendering.
            self._preload_failures += 1
        finally:
            self._warming = False
            # A local sample should interrupt, not discard, the camera's
            # neighbouring field and focus preload. Already warm targets skip.
            with self._condition:
                if (self._latest_loupe is not None and self._latest_warm is None
                        and request.generation == self._latest_generation
                        and not any((self._latest_probe, self._latest_coarse,
                                     self._latest_display, self._latest_native))):
                    self._paused_warm = self._latest_warm = request

    def _prefetch(
        self,
        store: DigitalSlideStore,
        request: DigitalSlideRenderRequest,
        lod: int,
    ) -> None:
        velocity_x, velocity_y = request.velocity_px_per_second
        x, y, width, height = request.source_rect
        prediction = 0.18
        forward_x = velocity_x * prediction
        forward_y = velocity_y * prediction
        guard = (
            x - width * 0.25 + min(0.0, forward_x),
            y - height * 0.25 + min(0.0, forward_y),
            width * 1.5 + abs(forward_x),
            height * 1.5 + abs(forward_y),
        )
        descriptors = list(
            self._descriptors_in_rect(
                store,
                request.focus_index,
                guard,
            )
        )
        center_x = x + width / 2.0
        center_y = y + height / 2.0
        speed = math.hypot(velocity_x, velocity_y)
        direction_x = velocity_x / speed if speed > 1.0e-9 else 0.0
        direction_y = velocity_y / speed if speed > 1.0e-9 else 0.0

        def prefetch_order(
            descriptor: DigitalSlideTileDescriptor,
        ) -> tuple[int, float]:
            tile_x = descriptor.x + descriptor.width / 2.0
            tile_y = descriptor.y + descriptor.height / 2.0
            offset_x = tile_x - center_x
            offset_y = tile_y - center_y
            forward = offset_x * direction_x + offset_y * direction_y
            if speed <= 1.0e-9:
                priority = 1
            elif forward > 0.0:
                priority = 0
            elif abs(forward) <= max(descriptor.width, descriptor.height):
                priority = 1
            else:
                priority = 2
            return priority, offset_x * offset_x + offset_y * offset_y

        for descriptor in sorted(descriptors, key=prefetch_order):
            with self._condition:
                interrupted = (
                    self._latest_probe is not None
                    or self._latest_coarse is not None
                    or self._latest_display is not None
                    or self._latest_native is not None
                    or self._latest_loupe is not None
                    or self._closed
                    or request.generation < self._latest_generation
                )
            if interrupted:
                return
            self._tile_image(store, descriptor, lod)


def _lod_for_scale(
    source_width: float,
    source_height: float,
    output_width: int,
    output_height: int,
) -> int:
    source_per_device_pixel = max(
        float(source_width) / max(1, int(output_width)),
        float(source_height) / max(1, int(output_height)),
        1.0,
    )
    return max(0, min(16, int(math.floor(math.log2(source_per_device_pixel)))))


def _rects_intersect(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
) -> bool:
    ax, ay, aw, ah = first
    bx, by, bw, bh = second
    return (
        aw > 0.0
        and ah > 0.0
        and bw > 0.0
        and bh > 0.0
        and ax < bx + bw
        and bx < ax + aw
        and ay < by + bh
        and by < ay + ah
    )


def _rect_contains_slide(
    rect: tuple[float, float, float, float],
    manifest: DigitalSlideManifest,
) -> bool:
    x, y, width, height = rect
    return bool(
        x <= 1.0e-6
        and y <= 1.0e-6
        and x + width >= float(manifest.width) - 1.0e-6
        and y + height >= float(manifest.height) - 1.0e-6
    )


def _whole_slide_preview_image(
    frame: DigitalSlideRenderFrame,
    manifest: DigitalSlideManifest,
    *,
    maximum_edge: int,
) -> QImage:
    """Crop view padding and return an aspect-correct macro preview."""

    if frame.image.isNull() or not _rect_contains_slide(frame.source_rect, manifest):
        return QImage()
    x, y, width, height = frame.source_rect
    if width <= 0.0 or height <= 0.0:
        return QImage()
    scale_x = frame.image.width() / float(width)
    scale_y = frame.image.height() / float(height)
    left = max(0, int(math.floor((0.0 - x) * scale_x)))
    top = max(0, int(math.floor((0.0 - y) * scale_y)))
    right = min(
        frame.image.width(),
        int(math.ceil((float(manifest.width) - x) * scale_x)),
    )
    bottom = min(
        frame.image.height(),
        int(math.ceil((float(manifest.height) - y) * scale_y)),
    )
    if right <= left or bottom <= top:
        return QImage()
    exact_slide_frame = bool(
        math.isclose(x, 0.0, abs_tol=1.0e-6)
        and math.isclose(y, 0.0, abs_tol=1.0e-6)
        and math.isclose(width, float(manifest.width), abs_tol=1.0e-6)
        and math.isclose(height, float(manifest.height), abs_tol=1.0e-6)
    )
    cropped = (
        QImage(frame.image)
        if exact_slide_frame
        else frame.image.copy(QRect(left, top, right - left, bottom - top))
    )
    if cropped.isNull():
        return QImage()
    bounded_edge = min(
        max(1, int(maximum_edge)),
        max(cropped.width(), cropped.height()),
    )
    target_scale = min(
        1.0,
        float(bounded_edge)
        / max(float(manifest.width), float(manifest.height), 1.0),
    )
    target_width = max(1, int(round(float(manifest.width) * target_scale)))
    target_height = max(1, int(round(float(manifest.height) * target_scale)))
    if cropped.size().toTuple() == (target_width, target_height):
        return cropped
    return cropped.scaled(
        target_width,
        target_height,
        Qt.AspectRatioMode.IgnoreAspectRatio,
        Qt.TransformationMode.SmoothTransformation,
    )


def _descriptor_source_intersection(
    descriptor: DigitalSlideTileDescriptor,
    source_rect: tuple[float, float, float, float],
) -> tuple[float, float, float, float] | None:
    x, y, width, height = source_rect
    left = max(float(x), float(descriptor.x))
    top = max(float(y), float(descriptor.y))
    right = min(float(x + width), float(descriptor.x + descriptor.width))
    bottom = min(float(y + height), float(descriptor.y + descriptor.height))
    if right <= left or bottom <= top:
        return None
    return left, top, right - left, bottom - top


def _progressive_descriptor_key(
    descriptor: DigitalSlideTileDescriptor,
) -> tuple[int, int]:
    """Spread early preview tiles across the slide instead of row-major fill."""

    grid_x = max(0, int(descriptor.x // max(1, descriptor.width)))
    grid_y = max(0, int(descriptor.y // max(1, descriptor.height)))
    morton = 0
    for bit in range(16):
        morton |= ((grid_x >> bit) & 1) << (bit * 2)
        morton |= ((grid_y >> bit) & 1) << (bit * 2 + 1)
    reversed_bits = int(f"{morton:032b}"[::-1], 2)
    return reversed_bits, int(descriptor.tile_id)


__all__ = [
    "DigitalSlideDerivedCache",
    "DigitalSlideRenderFailure",
    "DigitalSlideRenderFrame",
    "DigitalSlideRenderRequest",
    "DigitalSlideRenderer",
    "DigitalSlideRendererStats",
]
