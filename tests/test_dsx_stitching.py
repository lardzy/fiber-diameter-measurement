"""Synthetic image and geometry checks for the independent DSX stitcher.

These are array-level tests, not DSX hardware or vendor parity validation.
"""
from dataclasses import asdict, replace
import json

import cv2
import numpy as np
import pytest

from fdm.dsx.stitching import (
    EdgeEvidence,
    PixelCalibration,
    RegistrationConfig,
    StitchTile,
    _reconcile_edges,
    _least_squares,
    iter_rendered_chunks,
    mosaic_bounds,
    register_tiles,
    render_layer,
    render_region,
    render_stack,
)


def _calibration(size=160, **kwargs):
    return PixelCalibration(0.4, 0.7, size, size, "objective-A-160", **kwargs)


def _scene(seed=20261028, size=450):
    """Multiscale grains, curved boundaries and smooth illumination gradient."""
    rng = np.random.default_rng(seed)
    scene = cv2.GaussianBlur(rng.random((size, size)).astype(np.float32), (0, 0), 1.1)
    scene = 0.1 + 0.55 * scene
    for _ in range(65):
        xy = tuple(map(int, rng.integers(10, size-10, 2)))
        axes = tuple(map(int, rng.integers(3, 15, 2)))
        cv2.ellipse(scene, xy, axes, float(rng.uniform(0, 180)), 0, 360,
                    float(rng.uniform(0.16, 0.72)), 1)
    yy, xx = np.mgrid[:size, :size]
    scene += (0.06 * xx / size + 0.03 * np.sin(yy / 47)).astype(np.float32)
    return cv2.GaussianBlur(scene, (3, 3), 0.5)


def _crop(scene, xy, size=160):
    x, y = xy
    xx, yy = np.meshgrid(np.arange(size, dtype=np.float32) + np.float32(x+15),
                         np.arange(size, dtype=np.float32) + np.float32(y+15))
    return cv2.remap(scene, xx, yy, cv2.INTER_LINEAR)


def _grid(*, gain_offset=False):
    scene = _scene()
    calibration = _calibration()
    rng = np.random.default_rng(1909)
    tiles, truth = [], {}
    for row in range(3):
        for col in range(3):
            key = f"{row}{col}"
            xy = (col*111.55 + row*.23, row*112.35 + col*.31)
            truth[key] = xy
            prior = np.array([col*112., row*112.]) + rng.uniform(-1.2, 1.2, 2)
            if key == "00":
                prior[:] = 0
            image = _crop(scene, xy)
            if gain_offset:
                image = image * (0.82 + .03*(row*3+col)) + .015*(col-row)
            image = np.rint(np.clip(image, 0, 1)*65535).astype(np.uint16)
            stage = (prior[0]*calibration.um_per_pixel_x, prior[1]*calibration.um_per_pixel_y)
            tiles.append(StitchTile(key, image, stage, calibration))
    return tiles, truth, scene


@pytest.mark.parametrize("gain_offset", [False, True])
def test_realistic_3x3_subpixel_global_registration(gain_offset):
    tiles, truth, _ = _grid(gain_offset=gain_offset)
    sources = [tile.image.copy() for tile in tiles]
    result = register_tiles(tiles)
    assert len(result.edges) == 12
    assert all(edge.accepted for edge in result.edges), [(e.a_id, e.b_id, e.status, e.score,
                                                        e.peak_margin) for e in result.edges]
    assert max(np.linalg.norm(np.subtract(result.positions_by_id[key], xy))
               for key, xy in truth.items()) < 0.25
    assert all(tile.registered_to_reference for tile in result.placements)
    assert all(edge.residual_px < 0.2 for edge in result.edges)
    assert result.mapping_kind == "assumed_axis_aligned"
    assert not result.stage_mapping_verified
    assert any(abs(v - round(v)) > .1 for p in result.positions_by_id.values() for v in p)
    for tile, source in zip(tiles, sources):
        np.testing.assert_array_equal(tile.image, source)


def test_registration_is_stable_under_input_order():
    tiles, _, _ = _grid()
    first = register_tiles(tiles)
    second = register_tiles(list(reversed(tiles)))
    assert first.placements == second.placements
    assert first.edges == second.edges


@pytest.mark.parametrize("kind", ["flat", "ramp", "one_axis_stripes", "periodic"])
def test_low_texture_and_periodic_false_matches_rejected(kind):
    yy, xx = np.mgrid[:160, :160]
    if kind == "flat":
        image = np.full((160, 160), 0.4)
    elif kind == "ramp":
        image = .1 + .002*xx + .001*yy
    elif kind == "one_axis_stripes":
        image = .5 + .3*np.cos(xx*np.pi/4)
    else:
        image = .5 + .2*np.cos(xx*np.pi/4) + .2*np.cos(yy*np.pi/4)
    image = image.astype(np.float32)
    calibration = _calibration()
    result = register_tiles([StitchTile("a", image, (0., 0.), calibration),
                             StitchTile("b", image, (44.8, 0.), calibration)])
    assert len(result.edges) == 1
    assert not result.edges[0].accepted
    assert result.edges[0].status in ("insufficient_texture", "ambiguous_peak")
    assert result.positions_by_id["b"] == result.priors_by_id["b"]
    assert result.placements[1].status == "prior_fallback"


def test_bad_tile_does_not_gain_registration_from_graph_connectivity():
    tiles, truth, _ = _grid()
    tiles[4] = replace(tiles[4], image=np.rint(_crop(_scene(seed=41), (0, 0))*65535).astype(np.uint16))
    result = register_tiles(tiles)
    centre = next(tile for tile in result.placements if tile.tile_id == "11")
    assert centre.status == "prior_fallback"
    assert centre.xy_px == centre.prior_xy_px
    assert centre.confidence == 0
    assert all(not e.accepted for e in result.edges if "11" in (e.a_id, e.b_id))
    assert all(p.registered_to_reference for p in result.placements if p.tile_id != "11")
    assert max(np.linalg.norm(np.subtract(p.xy_px, truth[p.tile_id]))
               for p in result.placements if p.tile_id != "11") < .25


def test_disconnected_component_retains_prior_anchor_and_zero_global_confidence():
    tiles, _, _ = _grid()
    selected = [tiles[i] for i in (0, 1, 6, 7)]
    result = register_tiles(selected, neighbor_pairs=[("00", "01"), ("20", "21")])
    other = [p for p in result.placements if p.tile_id in ("20", "21")]
    assert len({p.component_id for p in result.placements}) == 2
    assert all(p.status == "component_registered_prior_anchor" for p in other)
    assert all(not p.registered_to_reference and p.confidence == 0 for p in other)
    assert result.positions_by_id["20"] == result.priors_by_id["20"]
    assert all(e.accepted for e in result.edges)


def _edge(a, b, delta):
    delta = tuple(map(float, delta))
    return EdgeEvidence(a, b, delta, delta, True, "accepted", confidence=.95)


def test_conflicting_cycle_is_rejected_without_selecting_arbitrary_winner():
    priors = {"a": (0., 0.), "b": (100., 0.), "c": (0., 100.), "d": (100., 100.)}
    edges = [_edge("a", "b", (100, 0)), _edge("a", "c", (0, 100)),
             _edge("b", "d", (0, 100)), _edge("c", "d", (104, 0))]
    positions, checked, components = _reconcile_edges(priors, edges, "a", RegistrationConfig())
    assert all(not e.accepted and e.status == "inconsistent_cycle" for e in checked)
    assert positions == priors
    assert len(components) == 4


def test_consistent_loop_uses_all_edges_and_has_fixed_reference():
    priors = {"a": (-2.5, 3.75), "b": (101., 4.), "c": (-3., 104.), "d": (101., 104.)}
    edges = [_edge("a", "b", (100.25, .125)), _edge("a", "c", (.125, 100.25)),
             _edge("b", "d", (.125, 100.35)), _edge("c", "d", (100.25, .125))]
    positions, checked, _ = _reconcile_edges(priors, edges, "a", RegistrationConfig())
    assert positions["a"] == priors["a"]
    assert all(e.accepted and 0 < e.residual_px < .04 for e in checked)
    # A weighted graph solution distributes the 0.1px loop closure error.
    assert positions["d"][1] == pytest.approx(104.175, abs=1e-9)


def test_anisotropic_units_noninteger_and_full_stage_matrix():
    image = np.zeros((40, 40), np.uint8)
    calibration = PixelCalibration(.4, .7, 40, 40, "rotated",
                                   stage_to_pixel_matrix=((0., -2.5), (1./.7, .2)),
                                   stage_mapping_verified=True)
    tiles = [StitchTile("a", image, (10., -20.), calibration),
             StitchTile("b", image, (11.75, -18.5), calibration)]
    result = register_tiles(tiles, neighbor_pairs=[])
    np.testing.assert_allclose(result.positions_by_id["b"], (-3.75, 2.8))
    assert result.positions_by_id["a"] == (0., 0.)
    assert result.mapping_kind == "explicit_matrix" and result.stage_mapping_verified
    fallback = register_tiles([replace(t, calibration=replace(calibration,
        stage_to_pixel_matrix=None, stage_mapping_verified=False, x_direction=-1)) for t in tiles], neighbor_pairs=[])
    np.testing.assert_allclose(fallback.positions_by_id["b"], (-4.375, 1.5/.7))


@pytest.mark.parametrize("change", [
    {"um_per_pixel_x": .41}, {"calibration_id": "other-lens"}, {"width": 159},
    {"stage_to_pixel_matrix": ((2.5, .01), (0., 1/.7))},
])
def test_mixed_resolution_scale_and_calibration_are_not_silently_resampled(change):
    tiles, _, _ = _grid()
    tiles[1] = replace(tiles[1], calibration=replace(tiles[1].calibration, **change))
    with pytest.raises(ValueError, match="Mixed calibration"):
        register_tiles(tiles)


@pytest.mark.parametrize("change", [
    {"um_per_pixel_x": 0}, {"um_per_pixel_y": np.nan}, {"width": 40.5},
    {"stage_to_pixel_matrix": ((1, 1), (1, 1))},
    {"stage_to_pixel_matrix": ((1, np.nan), (0, 1))},
    {"stage_mapping_verified": True},
])
def test_invalid_calibration_rejected(change):
    calibration = replace(_calibration(), **change)
    with pytest.raises(ValueError):
        register_tiles([StitchTile("a", np.zeros((160, 160), np.uint8), (0., 0.), calibration)])


def test_render_3x3_reconstructs_scene_and_sources_unchanged():
    tiles, truth, scene = _grid()
    result = register_tiles(tiles)
    original = {t.tile_id: t.image.copy() for t in tiles}
    rendered = render_layer({t.tile_id: t.image for t in tiles}, result)
    yy, xx = np.mgrid[:rendered.image.shape[0], :rendered.image.shape[1]]
    expected = cv2.remap(scene, (xx+rendered.origin_xy_px[0]+15).astype(np.float32),
                         (yy+rendered.origin_xy_px[1]+15).astype(np.float32), cv2.INTER_LINEAR)
    # Exclude boundary partial support; interpolation cannot recover a missing
    # outer pixel. This checks image reconstruction, not just transform values.
    mask = rendered.coverage.copy(); mask[:2] = False; mask[-2:] = False; mask[:, :2] = False; mask[:, -2:] = False
    assert np.mean(np.abs(rendered.image[mask]/65535.-expected[mask])) < .006
    # Rendering exact known transforms still incurs twice-bilinear sampling.
    # Compare registration against that oracle, and against a prior-only layout.
    def image_distance(other):
        x0 = max(rendered.origin_xy_px[0], other.origin_xy_px[0]) + 3
        y0 = max(rendered.origin_xy_px[1], other.origin_xy_px[1]) + 3
        x1 = min(rendered.origin_xy_px[0]+rendered.image.shape[1],
                 other.origin_xy_px[0]+other.image.shape[1]) - 3
        y1 = min(rendered.origin_xy_px[1]+rendered.image.shape[0],
                 other.origin_xy_px[1]+other.image.shape[0]) - 3
        def crop(layer):
            return layer.image[y0-layer.origin_xy_px[1]:y1-layer.origin_xy_px[1],
                               x0-layer.origin_xy_px[0]:x1-layer.origin_xy_px[0]].astype(float)/65535
        return np.mean(np.abs(crop(rendered)-crop(other)))
    images = {t.tile_id: t.image for t in tiles}
    oracle = render_layer(images, replace(result, placements=tuple(
        replace(p, xy_px=truth[p.tile_id]) for p in result.placements)))
    prior = render_layer(images, replace(result, placements=tuple(
        replace(p, xy_px=p.prior_xy_px) for p in result.placements)))
    assert image_distance(oracle) < .001
    assert image_distance(oracle) < image_distance(prior)*.1
    assert rendered.contribution_count.max() == 4
    assert np.all(rendered.registration_confidence[rendered.coverage] > 0)
    for tile in tiles:
        np.testing.assert_array_equal(tile.image, original[tile.tile_id])


def test_full_stack_reuses_one_transform_without_z_averaging():
    tiles, _, _ = _grid()
    result = register_tiles(tiles)
    stacks = {tile.tile_id: np.stack([tile.image//4 + z*7000 for z in range(5)]) for tile in tiles}
    before = {key: value.copy() for key, value in stacks.items()}
    rendered = render_stack(stacks, result)
    assert len(rendered) == 5
    for z, layer in enumerate(rendered):
        np.testing.assert_array_equal(layer.coverage, rendered[0].coverage)
        np.testing.assert_array_equal(layer.registration_confidence, rendered[0].registration_confidence)
        assert layer.origin_xy_px == rendered[0].origin_xy_px
        # Constant focus-layer marker survives both overlap blending and dtype
        # conversion. Any averaging along Z would erase this separation.
        assert np.max(np.abs(layer.image[layer.coverage].astype(int)
                             - rendered[0].image[layer.coverage].astype(int) - z*7000)) <= 1
    for key, value in stacks.items():
        np.testing.assert_array_equal(value, before[key])


def test_coverage_is_not_registration_confidence_and_layer_contracts_are_strict():
    calibration = PixelCalibration(1, 1, 40, 40, "test")
    tiles = [StitchTile("a", np.full((40, 40, 3), 30, np.uint8), (0., 0.), calibration),
             StitchTile("b", np.full((40, 40, 3), 90, np.uint8), (30.5, -2.25), calibration)]
    result = register_tiles(tiles, neighbor_pairs=[])
    images = {t.tile_id: t.image for t in tiles}
    rendered = render_layer(images, result)
    assert rendered.origin_xy_px == (0, -3)
    assert rendered.image.shape == (43, 71, 3)
    assert rendered.coverage.any() and not rendered.registration_confidence.any()
    assert rendered.contribution_count.max() == 2
    assert (rendered.image[rendered.coverage] >= 30).all()
    assert (rendered.image[rendered.coverage] <= 90).all()
    with pytest.raises(ValueError, match="exactly one"):
        render_layer({"a": images["a"]}, result)
    with pytest.raises(ValueError, match="pixel limit"):
        render_layer(images, result, max_output_pixels=100)
    with pytest.raises(ValueError, match="Unequal layer"):
        render_stack({"a": images["a"][None], "b": np.stack([images["b"]]*2)}, result)


def test_empty_unknown_duplicate_and_nonfinite_inputs_fail_explicitly():
    tiles, _, _ = _grid()
    with pytest.raises(ValueError):
        register_tiles([])
    with pytest.raises(ValueError, match="unique"):
        register_tiles([tiles[0], tiles[0]])
    with pytest.raises(ValueError, match="Reference"):
        register_tiles(tiles, reference_tile_id="missing")
    with pytest.raises(ValueError, match="neighbour"):
        register_tiles(tiles, neighbor_pairs=[("00", "missing")])
    with pytest.raises(ValueError, match="Duplicate"):
        register_tiles(tiles, neighbor_pairs=[("00", "01"), ("01", "00")])
    with pytest.raises(ValueError, match="finite micrometre"):
        register_tiles([replace(tiles[0], stage_xy_um=(np.inf, 1))])
    bad = tiles[0].image.astype(np.float32)/65535; bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        register_tiles([replace(tiles[0], image=bad)])
    with pytest.raises(ValueError, match="explicit"):
        register_tiles([replace(tiles[0], image=tiles[0].image.astype(np.float32))])


def test_search_boundary_and_insufficient_overlap_are_not_success():
    scene = _scene()
    calibration = _calibration()
    a = StitchTile("a", _crop(scene, (0, 0)), (0, 0), calibration)
    b = StitchTile("b", _crop(scene, (120, 0)), (112*.4, 0), calibration)
    result = register_tiles([a, b])
    assert not result.edges[0].accepted
    assert result.edges[0].status == "search_boundary"
    result = register_tiles([a, replace(b, stage_xy_um=(154*.4, 0))])
    assert result.edges[0].status == "insufficient_overlap"


def test_result_evidence_is_json_serializable_without_losing_fractional_positions():
    tiles, _, _ = _grid()
    result = register_tiles(tiles)
    data = json.loads(json.dumps(asdict(result), allow_nan=False))
    assert data["placements"][1]["xy_px"][0] == result.positions_by_id["01"][0]
    assert data["edges"][0]["overlap_shape"][0] > 0


def test_explicit_far_nonoverlap_and_tiny_texture_window_fail_safely():
    tiles, _, _ = _grid()
    far = replace(tiles[1], stage_xy_um=(1e100, 0))
    result = register_tiles([tiles[0], far], neighbor_pairs=[("00", "01")])
    assert result.edges[0].status == "insufficient_overlap"
    assert result.placements[1].status == "prior_fallback"
    with pytest.raises(ValueError, match="four overlap"):
        register_tiles(tiles, config=RegistrationConfig(min_overlap_px=1, min_overlap_area=1))


@pytest.mark.parametrize("dtype,channels", [(np.uint8, 3), (np.uint16, 1), (np.float32, 3)])
def test_chunk_windows_reassemble_exactly_with_fractional_negative_positions(dtype, channels):
    tiles, _, _ = _grid()
    registration = register_tiles(tiles)
    # Shift the entire layout, including subpixel origins and negative chunks.
    registration = replace(registration, placements=tuple(replace(p,
        xy_px=(p.xy_px[0]-19.3125, p.xy_px[1]-38.21875)) for p in registration.placements))
    images = {}
    for tile in tiles:
        value = tile.image.astype(float)/65535
        if channels == 3:
            value = np.stack([value, value*.7, value*.85], axis=-1)
        images[tile.tile_id] = (np.rint(value*np.iinfo(dtype).max).astype(dtype)
                                if np.issubdtype(dtype, np.integer) else value.astype(dtype))
    full = render_layer(images, registration)
    reads = []
    def reader(key, region):
        x, y, w, h = region; reads.append((key, region))
        assert 0 <= x < 160 and 0 <= y < 160 and x+w <= 160 and y+h <= 160
        assert w <= 41+4 and h <= 37+4  # only a bounded chunk plus interpolation halo
        return images[key][y:y+h, x:x+w]
    merged = np.zeros_like(full.image)
    covered = np.zeros_like(full.coverage)
    confidence = np.zeros_like(full.registration_confidence)
    counts = np.zeros_like(full.contribution_count)
    for chunk in iter_rendered_chunks(reader, registration, dtype=dtype, channels=channels,
                                      chunk_size=(41, 37)):
        x = chunk.origin_xy_px[0]-full.origin_xy_px[0]
        y = chunk.origin_xy_px[1]-full.origin_xy_px[1]
        h, w = chunk.coverage.shape
        merged[y:y+h, x:x+w] = chunk.image
        covered[y:y+h, x:x+w] = chunk.coverage
        confidence[y:y+h, x:x+w] = chunk.registration_confidence
        counts[y:y+h, x:x+w] = chunk.contribution_count
    assert reads
    np.testing.assert_array_equal(merged, full.image)
    np.testing.assert_array_equal(covered, full.coverage)
    np.testing.assert_array_equal(confidence, full.registration_confidence)
    np.testing.assert_array_equal(counts, full.contribution_count)


def test_region_reads_only_intersecting_tiles_and_preserves_empty_coverage():
    calibration = PixelCalibration(1, 1, 40, 40, "region")
    tiles = [StitchTile("a", np.full((40, 40), 77, np.uint8), (0., 0.), calibration),
             StitchTile("b", np.full((40, 40), 88, np.uint8), (1000., 0.), calibration)]
    registration = register_tiles(tiles, neighbor_pairs=[])
    images = {t.tile_id: t.image for t in tiles}; calls = []
    def reader(key, region):
        calls.append(key); x, y, w, h = region
        return images[key][y:y+h, x:x+w]
    result = render_region(reader, registration, (1005, 5, 9, 8), dtype="uint8", channels=1)
    assert calls == ["b"] and result.origin_xy_px == (1005, 5)
    assert result.coverage.all() and not result.registration_confidence.any()
    np.testing.assert_array_equal(result.image, np.full((8, 9), 88, np.uint8))
    calls.clear()
    blank = render_region(reader, registration, (100, 100, 9, 8), dtype="uint8", channels=1)
    assert not calls and not blank.image.any() and not blank.coverage.any()
    with pytest.raises(ValueError, match="shape or dtype"):
        render_region(lambda *_: np.zeros((1, 1), np.uint8), registration, (1, 1, 5, 5),
                      dtype="uint8", channels=1)
    with pytest.raises(ValueError, match="chunk count"):
        list(iter_rendered_chunks(reader, registration, dtype="uint8", channels=1,
                                  chunk_size=(10, 10), max_chunks=1))


def test_graph_solver_400_vertices_matches_known_geometry_without_dense_design():
    rng = np.random.default_rng(640)
    truth = {f"{r:02d}:{c:02d}": (100.*c+.3*r, 101.*r+.2*c) for r in range(20) for c in range(20)}
    priors = {key: tuple(np.asarray(value)+rng.uniform(-3, 3, 2)) for key, value in truth.items()}
    priors["00:00"] = truth["00:00"]
    edges = []
    for row in range(20):
        for col in range(20):
            a = f"{row:02d}:{col:02d}"
            for dr, dc in ((1, 0), (0, 1)):
                if row+dr < 20 and col+dc < 20:
                    b = f"{row+dr:02d}:{col+dc:02d}"
                    edges.append(_edge(a, b, np.subtract(truth[b], truth[a])))
    positions, components = _least_squares(priors, edges, "00:00")
    assert len(components) == 1
    assert max(np.linalg.norm(np.subtract(positions[key], value)) for key, value in truth.items()) < 1e-7


def test_graph_solver_matches_independent_dense_weighted_oracle():
    priors = {"a": (1.25, -2.5), "b": (101., 4.), "c": (-3., 104.), "d": (101., 104.)}
    edges = [_edge("a", "b", (100.25, .125)), _edge("a", "c", (.125, 100.25)),
             _edge("b", "d", (.125, 100.35)), _edge("c", "d", (100.25, .125))]
    edges = [replace(e, confidence=w) for e, w in zip(edges, [.9, .2, .7, .4])]
    matrix = np.array([[1, 0, 0], [0, 1, 0], [-1, 0, 1], [0, -1, 1]], dtype=float)
    target = np.array([e.measured_delta_px for e in edges]); target[:2] += priors["a"]
    weights = np.sqrt([e.confidence for e in edges])
    oracle = np.linalg.lstsq(matrix*weights[:, None], target*weights[:, None], rcond=None)[0]
    positions, _ = _least_squares(priors, edges, "a")
    np.testing.assert_allclose([positions[k] for k in ("b", "c", "d")], oracle, atol=1e-9)


def test_registration_cancellation_does_not_publish_partial_layout():
    tiles, _, _ = _grid(); count = 0
    def cancel():
        nonlocal count
        count += 1
        return count > 20
    with pytest.raises(InterruptedError, match="cancelled"):
        register_tiles(tiles, cancelled=cancel)
