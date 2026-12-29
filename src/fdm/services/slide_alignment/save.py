"""Write an aligned .fdmslide as a new, standalone file."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from fdm.atomic_io import atomic_replace_file, staged_path_for
from fdm.services.digital_slide_store import (
    DIGITAL_SLIDE_OVERVIEW_MAX_EDGE,
    DIGITAL_SLIDE_SUFFIX,
    DigitalSlideOverviewAccumulator,
    DigitalSlideStore,
    _assert_existing_sqlite_target_is_standalone,
    _make_staged_database_standalone,
    _remove_sqlite_sidecars,
)

from .analysis import Alignment, Cancelled, Progress, check_cancelled, copy_snapshot


def _relocate(
    path: Path, alignment: Alignment, cancelled: Cancelled | None, progress: Progress | None,
) -> None:
    mapping = dict(zip(alignment.original, alignment.geometry.positions, strict=True))
    width, height = alignment.field_size
    with DigitalSlideStore(path) as store:
        manifest = store.read_manifest()
        if manifest.tile_count != len(mapping) * len(manifest.focus_levels):
            raise ValueError("视场或焦层数不一致。")
        moves = {}
        stage = {}
        for level in range(len(manifest.focus_levels)):
            check_cancelled(cancelled)
            fields = store.list_tile_descriptors(z_index=level)
            if {(f.x, f.y) for f in fields} != mapping.keys() or len(fields) != len(mapping):
                raise ValueError("焦层网格不一致，无法生成校正副本。")
            for f in fields:
                key = f.x, f.y
                motor = f.stage_x, f.stage_y
                if (f.status != "ready" or (f.width, f.height) != (width, height)
                        or stage.setdefault(key, motor) != motor):
                    raise ValueError("焦层视场缺失或采集坐标不一致。")
                moves[f.tile_id] = mapping[key]

        manifest.metadata["field_alignment"] = {
            "version": 1, "model": "stack_translation", "source": alignment.source.name,
            "source_size": [manifest.width, manifest.height],
            "source_origin": list(alignment.original[0]),
            "sampled_focus_indices": list(alignment.levels),
            "estimated": alignment.geometry.estimated,
            "axes": [asdict(r) for r in alignment.geometry.axes],
        }
        manifest.width = max(x for x, _ in mapping.values()) + width
        manifest.height = max(y for _, y in mapping.values()) + height
        if progress:
            progress(32, "更新各焦层的视场位置")
        store._relocate_staged_fields(manifest, moves, lambda: check_cancelled(cancelled))
        scale = min(1., DIGITAL_SLIDE_OVERVIEW_MAX_EDGE / max(manifest.width, manifest.height))
        total = 0
        for level in range(len(manifest.focus_levels)):
            # Drop old overviews even for planes not sampled by the analysis.
            # One small overview and one scaled decode are sufficient.
            preview = DigitalSlideOverviewAccumulator(manifest)
            # Ascending tile id is the compositor's paint order, even on
            # reverse passes where sorting by x/y would swap the top tile.
            for tile in sorted(store.list_tile_descriptors(z_index=level), key=lambda t: t.tile_id):
                check_cancelled(cancelled)
                image = store.read_tile_image_scaled(
                    tile.tile_id, width=max(1, round(scale * width)), height=max(1, round(scale * height)),
                )
                if image.isNull():
                    raise ValueError(f"视场 {tile.tile_id} 解码失败，未生成副本。")
                preview.add_tile(tile, image)
                total += 1
                if progress and (total % 16 == 0 or total == len(moves)):
                    progress(40 + round(55 * total / len(moves)), f"重建缩略图  {total} / {len(moves)}")
            if store.write_focus_overviews(preview.images()) != 1:
                raise ValueError("无法生成切片缩略图。")


def save_aligned_slide(
    alignment: Alignment, target: str | Path, *, allow_estimated: bool = False,
    progress: Progress | None = None, cancelled: Cancelled | None = None,
) -> Path:
    destination = Path(target).expanduser().absolute()
    if destination.suffix.lower() != DIGITAL_SLIDE_SUFFIX:
        raise ValueError("校正副本需使用 .fdmslide 扩展名。")
    if destination.resolve() == alignment.source or destination.exists() or destination.is_symlink():
        raise FileExistsError("不能覆盖原切片或已有文件，请另选副本名称。")
    if Path(f"{destination}-journal").exists():
        raise FileExistsError("目标位置有未处理的数据库日志，请另选副本名称。")
    if not alignment.can_save:
        raise ValueError("没有可应用的视场校正结果。")
    if alignment.geometry.estimated and not allow_estimated:
        raise ValueError("部分视场的位置需要推算，请先确认估算范围和缺口。")
    check_cancelled(cancelled)
    alignment.check_source()
    _assert_existing_sqlite_target_is_standalone(destination)
    with staged_path_for(destination, suffix=".fdmslide.tmp") as staged:
        try:
            copy_snapshot(alignment.source, alignment.stamp, staged, cancelled,
                          lambda part: progress(round(30 * part), "复制原始数据") if progress else None)
            _relocate(staged, alignment, cancelled, progress)
            if progress:
                progress(97, "校验校正副本")
            check_cancelled(cancelled)
            _make_staged_database_standalone(staged)
            alignment.check_source()
            check_cancelled(cancelled)
            _assert_existing_sqlite_target_is_standalone(destination)
            # Reserve the name exclusively, including when the user selected a
            # network folder. A competing save must never lose its existing file.
            with destination.open("xb"):
                pass
            try:
                atomic_replace_file(staged, destination)
            except Exception:
                if destination.exists() and destination.stat().st_size == 0:
                    destination.unlink()
                raise
        finally:
            _remove_sqlite_sidecars(staged)
    if progress:
        progress(100, "校正副本已保存")
    return destination
