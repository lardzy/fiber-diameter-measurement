"""Show native seam crops using exactly the same compositor as export."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PySide6.QtGui import QImage

from fdm.services.digital_slide_store import (
    DigitalSlideManifest, DigitalSlideStore, DigitalSlideTile, DigitalSlideTileDescriptor,
)
from .geometry import Edge, Geometry


@dataclass(frozen=True, slots=True)
class SeamPreview:
    label: str
    original: QImage
    corrected: QImage


def seam_previews(
    store: DigitalSlideStore, manifest: DigitalSlideManifest,
    fields: list[DigitalSlideTileDescriptor], edges: list[Edge],
    geometry: Geometry, columns: int,
) -> tuple[SeamPreview, ...]:
    if not geometry.positions:
        return ()
    size = (manifest.viewport_width, manifest.viewport_height)
    original = [(tile.x, tile.y) for tile in fields]
    corrected = geometry.positions
    width, height = min(360, size[0]), min(180, size[1])
    previews = []
    for axis in (0, 1):
        groups = {}
        for edge in edges:
            if edge.axis != axis:
                continue
            a, b = edge.first, edge.second
            gap = corrected[b][axis] - corrected[a][axis] - size[axis]
            # Keep a gap example even if there are much stronger overlaps.
            new_on_right = fields[b].tile_id > fields[a].tile_id
            traces = edge.traces[0][int(new_on_right)]
            extent = size[1-axis]
            hist = np.zeros(extent, float)
            if len(traces):
                np.add.at(hist, np.rint(traces[:, 0]).astype(int), np.abs(traces[:, 2]))
            margin = extent // 4
            score = np.convolve(hist, np.ones(min(160, margin)), mode="same")
            center = int(np.argmax(score[margin:-margin])) + margin if hist.any() else extent // 2
            if gap > 0:
                group = "缺口"
            elif edge.used_level == 0:
                group = "重叠"
            elif edge.used_level is not None:
                group = "跨焦层匹配"
            else:
                group = "估算"
            if group not in groups or groups[group][0] < score[center]:
                groups[group] = (score[center], a, b, center, new_on_right)
        for group, (_, a, b, center, new_on_right) in groups.items():
            order = (a, b) if new_on_right else (b, a)
            images = [store.read_tile_image(fields[i].tile_id) for i in order]

            def render(layout) -> QImage:
                x, y = layout[order[1]]
                x += center if axis else (0 if new_on_right else size[0])
                y += (0 if new_on_right else size[1]) if axis else center
                tiles = [(DigitalSlideTile(fields[i].z_index, *layout[i], *size), im)
                         for i, im in zip(order, images, strict=True)]
                return store.compose_viewport(
                    tiles, x=x - width // 2, y=y - height // 2, width=width, height=height,
                    blend_width=manifest.blend_width_px,
                )[0]

            row, col = divmod(a, columns)
            direction = "纵向" if axis else "横向"
            label = f"{direction} · {group}    第 {row+1} 行 {col+1} 列与{'下方' if axis else '右侧'}视场"
            previews.append(SeamPreview(label, render(original), render(corrected)))
    return tuple(previews)
