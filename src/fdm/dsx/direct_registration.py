"""Infer axis signs for a single direct trial's viewing mosaic.

Raw camera pixels and the microscope's displayed axes can have opposite signs.
Only the operator's pixel pitch and these particular images are used here.
No fitted matrix, instrument setting, or reusable calibration is produced.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from .processing import RegisteredScan, _register_session
from .stitching import RegistrationConfig, StitchResult, StitchTile, register_tiles

_MAX_PROBES_PER_AXIS = 8


def register_trial(
    path: str | Path, reference_z_index: int, *, cancelled: Callable[[], bool] | None = None
) -> RegisteredScan:
    """Validate a complete hardware direct-trial, inferring signs on one focal plane only."""
    return _register_session(path, reference_z_index, cancelled=cancelled, trial_only=True)


def _sample(pairs):
    """Cover the extent of the scan, including its first and last neighbouring pairs."""
    if len(pairs) <= _MAX_PROBES_PER_AXIS:
        return pairs
    return [
        pairs[i * (len(pairs) - 1) // (_MAX_PROBES_PER_AXIS - 1)]
        for i in range(_MAX_PROBES_PER_AXIS)
    ]


def _signed(tiles, x=1, y=1):
    # An unused axis needs an invertible placeholder for the stitcher. Its
    # sign is recorded as unknown in the trial evidence.
    calibration = replace(tiles[0].calibration, stage_to_pixel_matrix=None, stage_mapping_verified=False,
                          x_direction=x, y_direction=y)
    return [replace(tile, calibration=calibration) for tile in tiles]


def _probe_axis(by_id, pairs, axis, cancelled):
    probes = _sample(pairs)
    subset = [by_id[key] for key in sorted({key for pair in probes for key in pair})]
    candidates = {}
    for sign in (1, -1):
        result = register_tiles(_signed(subset, **{axis: sign}), neighbor_pairs=probes, cancelled=cancelled)
        candidates[sign] = result.edges

    # Comparing the accepted counts alone would silently pick one orientation
    # for periodic samples, or for a grid containing contradictory evidence.
    direction = None
    checks = []
    index = 0 if axis == "x" else 1
    label = axis.upper()
    for positive, negative in zip(candidates[1], candidates[-1], strict=True):
        checks.append({
            "tiles": [positive.a_id, positive.b_id],
            "positive": {"status": positive.status, "score": positive.score},
            "negative": {"status": negative.status, "score": negative.score},
        })
        if not positive.accepted and not negative.accepted:
            continue
        sign, chosen, alternate = (1, positive, negative) if positive.accepted else (-1, negative, positive)
        if alternate.accepted or chosen.score - alternate.score < RegistrationConfig().min_peak_margin:
            raise ValueError(f"试采 {label} 轴正负方向存在多解，无法唯一确定拼接方向")
        if chosen.measured_delta_px[index] * chosen.prior_delta_px[index] <= 0:
            raise ValueError(f"试采 {label} 轴实测位移无法核实方向")
        if direction is not None and sign != direction:
            raise ValueError(f"试采 {label} 轴的相邻视场方向相互矛盾，已停止拼接")
        direction = sign
    if direction is None:
        raise ValueError(f"试采 {label} 轴缺少可信重叠，无法核实方向。请检查像素标定、重叠量或改选清晰参考层")
    return direction, checks


def _register_trial_tiles(
    tiles: list[StitchTile], grid: dict[tuple[int, int], str], *, cancelled
) -> tuple[StitchResult, dict]:
    by_id = {tile.tile_id: tile for tile in tiles}
    if set(by_id) != set(grid.values()) or len(by_id) != len(tiles):
        raise ValueError("试采参考层视场与冻结网格不符")
    # Use plan indices, so serpentine acquisition and negative stage steps
    # never change which fields are physically adjacent.
    # For an explicitly reviewed seven-frame map, use its signed (possibly
    # rotated) prior for registration, while requiring this mosaic's own
    # measured overlaps. It is still a trial, never a verified device mapping.
    mapped = tiles[0].calibration.stage_to_pixel_matrix is not None
    neighbors = []
    directions = {"x": None, "y": None}
    probes = {}
    for axis, dr, dc in (("x", 0, 1), ("y", 1, 0)):
        pairs = [
            (key, grid[row + dr, col + dc])
            for (row, col), key in grid.items()
            if (row + dr, col + dc) in grid
        ]
        if pairs:
            if not mapped:
                directions[axis], probes[axis] = _probe_axis(by_id, pairs, axis, cancelled)
            neighbors.extend(pairs)

    # One complete, bounded registration. Never fill a disconnected region
    # from the nominal prior or try every sign combination over all fields.
    signed = tiles if mapped else _signed(tiles, directions["x"] or 1, directions["y"] or 1)
    result = register_tiles(signed, neighbor_pairs=neighbors, cancelled=cancelled)
    if any(not p.registered_to_reference for p in result.placements):
        raise ValueError("试采参考层视场不连通，无法确认整幅拼接。请改选清晰参考层或检查重叠量")
    kind = "image_inferred_trial" if neighbors else "single_field_trial"
    if mapped and neighbors:
        kind = "reviewed_map_trial"
    return replace(result, mapping_kind=kind), {
        "kind": kind,
        "hardware_validated": False,
        "stage_mapping_verified": False,
        "axis_directions": directions,
        "probes": probes,
    }
