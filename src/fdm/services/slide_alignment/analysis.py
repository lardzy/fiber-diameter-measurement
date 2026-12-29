"""Read-only, bounded sampling of the original fields of an FDM grid."""
from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from fdm.services.digital_slide_store import DigitalSlideManifest, DigitalSlideStore, DigitalSlideTileDescriptor

from .geometry import Edge, Geometry, grid_edges, solve_grid
from .preview import SeamPreview, seam_previews


Progress = Callable[[int, str], None]
Cancelled = Callable[[], bool]
FileStamp = tuple[tuple[int, int, int], ...]


class AlignmentCancelled(RuntimeError):
    pass


def check_cancelled(cancelled: Cancelled | None) -> None:
    if cancelled is not None and cancelled():
        raise AlignmentCancelled("已取消视场校正。")


def file_stamp(path: Path) -> FileStamp:
    journal = Path(f"{path}-journal")
    if journal.exists() and journal.stat().st_size:
        raise ValueError("源切片存在未结束的写入，请先关闭采集或编辑程序再试。")
    stamps = []
    for p in (path, Path(f"{path}-wal")):
        try:
            stat = p.stat()
        except FileNotFoundError:
            if p == path:
                raise
            continue
        if stat.st_size or p == path:
            stamps.append((stat.st_ino, stat.st_size, stat.st_mtime_ns))
    return tuple(stamps)


def copy_snapshot(
    source: Path, stamp: FileStamp, target: Path, cancelled: Cancelled | None,
    report: Callable[[float], None],
) -> None:
    """Copy closed slide bytes first. Even SQLite mode=ro can create WAL sidecars.

    Keep a nonempty WAL with its database. SQLite rebuilds the shared memory
    index in our private directory. Do not accept a changing input.
    """
    total = sum(item[1] for item in stamp)
    done = 0
    for suffix, (_, remaining, _) in zip(("", "-wal"), stamp):
        with Path(f"{source}{suffix}").open("rb") as src, Path(f"{target}{suffix}").open("wb") as dest:
            while remaining:
                check_cancelled(cancelled)
                block = src.read(min(remaining, 4 * 1024**2))
                if not block:
                    raise ValueError("复制时源切片发生变动，请重新分析。")
                dest.write(block)
                remaining -= len(block)
                done += len(block)
                report(done / total)
    if file_stamp(source) != stamp or done != total:
        raise ValueError("复制时源切片发生变动，请重新分析。")


@dataclass(frozen=True, slots=True)
class Alignment:
    source: Path
    stamp: FileStamp
    columns: int
    rows: int
    field_size: tuple[int, int]
    original: tuple[tuple[int, int], ...]
    levels: tuple[int, ...]
    geometry: Geometry
    previews: tuple[SeamPreview, ...] = ()

    @property
    def can_save(self) -> bool:
        return bool(self.geometry.positions and self.geometry.positions != self.original)

    def check_source(self) -> None:
        if file_stamp(self.source) != self.stamp:
            raise ValueError("源切片已变动，请重新分析。")


def _validate_manifest(manifest: DigitalSlideManifest) -> None:
    if manifest.metadata.get("dsx") or manifest.metadata.get("field_alignment"):
        raise ValueError("请选择未经校正的原始采集切片，不能使用 DSX 派生切片或已校正副本。")
    if manifest.status != "ready" or not manifest.focus_levels:
        raise ValueError("切片未完成采集或缺少焦层，不能校正。")
    if min(manifest.viewport_width, manifest.viewport_height) < 64:
        raise ValueError("视场太小，无法可靠计算接缝。")


def _grid(
    manifest: DigitalSlideManifest, fields: list[DigitalSlideTileDescriptor],
) -> tuple[int, int, tuple[int, int], tuple[int, int]]:
    xs = sorted({f.x for f in fields})
    ys = sorted({f.y for f in fields})
    cols, rows = len(xs), len(ys)
    if (not fields or cols * rows < 2 or len(fields) != cols * rows
            or len(fields) * len(manifest.focus_levels) != manifest.tile_count
            or int(manifest.metadata.get("columns", cols)) != cols
            or int(manifest.metadata.get("rows", rows)) != rows
            or [(f.x, f.y) for f in fields] != [(x, y) for y in ys for x in xs]):
        raise ValueError("需要完整的矩形采集网格，不能校正缺失或重复的视场。")

    def stride(values: list[int]) -> int:
        steps = {b - a for a, b in zip(values, values[1:])}
        if len(steps) > 1:
            raise ValueError("原切片的视场步距不规则，请使用未校正的采集文件。")
        return next(iter(steps), 0)

    # Storage positions define the adjacency. Only offer conversion to motor
    # steps when coordinates come from a uniform axis-aligned stage grid.
    motor_x = [f.stage_x for f in fields[:cols]]
    motor_y = [f.stage_y for f in fields[::cols]]
    motor = (0, 0)
    if all((f.stage_x, f.stage_y) == (motor_x[i % cols], motor_y[i // cols])
           for i, f in enumerate(fields)):
        try:
            motor = stride(motor_x), stride(motor_y)
        except ValueError:
            # The original placement is regular, but variable motor steps
            # cannot be converted to one acquisition setting.
            motor = (0, 0)
    return cols, rows, (stride(xs), stride(ys)), motor


def _decode(packet: tuple[bytes, str] | None, size: tuple[int, int]) -> np.ndarray:
    if not packet or not packet[0]:
        raise ValueError("视场缺失。")
    gray = cv2.imdecode(np.frombuffer(packet[0], np.uint8),
                        cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
    if gray is None or gray.shape[::-1] != size:
        raise ValueError("视场图像损坏或尺寸不一致。")
    return gray


def _observe(
    edge: Edge, a: np.ndarray, b: np.ndarray, cancelled: Cancelled | None,
) -> None:
    check_cancelled(cancelled)
    edge.observe(a, b)


def _scan_plane(
    store: DigitalSlideStore, fields: list[DigitalSlideTileDescriptor], edges: list[Edge],
    size: tuple[int, int], pool: ThreadPoolExecutor, completed: Callable[[int], None],
    cancelled: Cancelled | None,
) -> None:
    # Decode once per batch and keep only shared endpoints for the next.
    # SQLite remains on its owner thread. No stitched frame is allocated.
    pixels = size[0] * size[1]
    batch_size = max(1, min(32, 48 * 1024**2 // pixels))
    cache: dict[int, np.ndarray] = {}
    for start in range(0, len(edges), batch_size):
        check_cancelled(cancelled)
        batch = edges[start:start + batch_size]
        indices = sorted({i for e in batch for i in (e.first, e.second)})
        cache = {i: cache[i] for i in indices if i in cache}
        pending = {}
        for i in indices:
            if i not in cache:
                check_cancelled(cancelled)
                packet = store.read_tile_payload(fields[i].tile_id)
                pending[i] = pool.submit(_decode, packet, size)
        cache.update((i, future.result()) for i, future in pending.items())
        jobs = [pool.submit(_observe, e, cache[e.first], cache[e.second], cancelled)
                for e in batch]
        for job in jobs:
            job.result()
        completed(len(batch))


def analyze_slide(
    source: str | Path, *, include_previews: bool = False,
    progress: Progress | None = None, cancelled: Cancelled | None = None,
) -> Alignment:
    """Estimate geometry without touching slide bytes, project data or acquisition settings."""
    path = Path(source).expanduser().resolve(strict=True)
    stamp = file_stamp(path)
    check_cancelled(cancelled)
    with TemporaryDirectory(prefix="fdm-alignment-") as directory:
        snapshot = Path(directory) / "source.fdmslide"
        copy_snapshot(path, stamp, snapshot, cancelled,
                      lambda part: progress(round(12 * part), "创建只读分析副本") if progress else None)
        store = DigitalSlideStore(snapshot)
        try:
            store.open_read_only()
            return _analyze_snapshot(store, path, stamp, include_previews, progress, cancelled)
        finally:
            store.close()


def _analyze_snapshot(
    store: DigitalSlideStore, path: Path, stamp: FileStamp, include_previews: bool,
    progress: Progress | None, cancelled: Cancelled | None,
) -> Alignment:
    manifest = store.read_manifest()
    _validate_manifest(manifest)
    size = manifest.viewport_width, manifest.viewport_height
    nz = len(manifest.focus_levels)
    levels = tuple(dict.fromkeys((nz // 2, nz // 4, 3 * nz // 4)))
    reference = store.list_tile_descriptors(z_index=levels[0])
    cols, rows, nominal, stage_step = _grid(manifest, reference)
    edges = grid_edges(cols, rows)
    done = 0
    total = len(levels) * len(edges)

    def completed(count: int) -> None:
        nonlocal done
        done += count
        if progress:
            progress(12 + round(78 * done / total), f"匹配相邻视场  {done} / {total}")

    with ThreadPoolExecutor(max_workers=4, thread_name_prefix="slide-align") as pool:
        for level in levels:
            fields = store.list_tile_descriptors(z_index=level)
            if len(fields) != len(reference) or any(
                f.status != "ready" or (f.width, f.height) != size
                or (f.x, f.y, f.stage_x, f.stage_y) != (ref.x, ref.y, ref.stage_x, ref.stage_y)
                for f, ref in zip(fields, reference)
            ):
                raise ValueError("采集网格在不同焦层不一致或视场尚未就绪。")
            _scan_plane(store, fields, edges, size, pool, completed, cancelled)
    if progress:
        progress(92, "核对纤维走向与整体布局")
    geometry = solve_grid(len(reference), edges, size, nominal, stage_step, lambda: check_cancelled(cancelled))
    previews = seam_previews(store, manifest, reference, edges, geometry, cols) if include_previews else ()
    result = Alignment(path, stamp, cols, rows, size, tuple((f.x, f.y) for f in reference),
                       levels, geometry, previews)
    result.check_source()
    check_cancelled(cancelled)
    if progress:
        progress(100, "分析完成")
    return result
