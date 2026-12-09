"""Large detail tables keep their original shape in current and legacy projects."""

import csv

import numpy as np
import pytest

from fdm.analysis_artifacts import AnalysisArtifact, AnalysisAssetReference
from fdm.services.analysis_asset_io import open_verified_analysis_npz, write_safe_analysis_npz
from fdm.services.analysis_export import AnalysisExportService
from fdm.services.analysis_result_data import numerical_assets, read_numerical_asset


@pytest.mark.parametrize("kind, stem, version, title, member, width", [
    ("table", "maxima-table", 1, "极值点", "values", 5),
    ("table", "maxima-table", 2, "极值点", "values", 5),
    ("graph", "skeleton-network", 1, "骨架分支", "branches", 7),
    ("graph", "skeleton-network", 2, "骨架分支", "branches", 7),
    ("other", "local-thickness", 1, "最大内切圆", "maximal_circles", 4),
    ("other", "local-thickness", 2, "最大内切圆", "maximal_circles", 4),
])
def test_detail_page_and_csv_follow_persisted_layout(tmp_path, kind, stem, version, title, member, width):
    values = np.arange(2 * width, dtype=np.float64).reshape(2, width)
    arrays = {member: values}
    plane = np.zeros((4, 5), dtype=np.uint8)
    if stem == "skeleton-network":
        arrays.update(skeleton=plane, endpoints_xy=np.empty((0, 2)), branchpoints_xy=np.empty((0, 2)))
        if version == 2:
            arrays.update(classification_map=plane, pruning_audit=np.empty((0, 4)))
    elif stem == "local-thickness":
        arrays["thickness_px"] = plane.astype(np.float32)
        if version == 2:
            arrays["thickness"] = arrays["thickness_px"].copy()
    elif version == 2:
        arrays["viewport_origin"] = np.array([37, 50], dtype=np.int64)
    path = tmp_path / "data.npz"
    info = write_safe_analysis_npz(path, schema=f"fdm.{stem}.v{version}", arrays=arrays)
    ref = AnalysisAssetReference(
        kind=kind, path="analysis/data.npz", media_type="application/x-npz", sha256=info.sha256,
        metadata={"schema": info.schema, "members": {
            n: {"dtype": dtype, "shape": list(shape)} for n, dtype, shape in info.members
        }},
    )
    artifact = AnalysisArtifact(id="asset-table", tool_id="fdm.test", tool_version="1",
                                source_document_id="sample", source_pixel_revision=0, assets=(ref,))
    assert numerical_assets(artifact) == {title: ref}
    table = read_numerical_asset(path, ref, "px")
    assert table.name == title
    np.testing.assert_array_equal(table.rows, values)
    result = AnalysisExportService().export_table_csv(
        artifact, title, tmp_path / "detail.csv", asset_source_paths={ref.path: path},
    )
    assert result.success, result.message
    with result.path.open(encoding="utf-8-sig", newline="") as handle:
        headings, *rows = csv.reader(handle)
    assert tuple(headings) == table.columns
    np.testing.assert_array_equal(np.array(rows, dtype=float), values)


def test_pinned_reader_survives_atomic_replacement(tmp_path):
    target = tmp_path / "data.npz"
    next_asset = tmp_path / "next.npz"
    original = write_safe_analysis_npz(target, schema="fdm.maxima-table.v1", arrays={"values": np.ones((1, 5))})
    write_safe_analysis_npz(next_asset, schema=original.schema, arrays={"values": np.zeros((1, 5))})
    ref = AnalysisAssetReference(
        kind="table", path="analysis/data.npz", media_type="application/x-npz",
        sha256=original.sha256, metadata={"schema": original.schema},
    )
    with open_verified_analysis_npz(target, ref) as archive:
        try:
            next_asset.replace(target)
        except PermissionError:
            # Windows may postpone replacement until the reader closes its descriptor.
            pass
        np.testing.assert_array_equal(archive["values"], np.ones((1, 5)))
    if next_asset.exists():
        next_asset.replace(target)
    with pytest.raises(ValueError, match="SHA256"):
        read_numerical_asset(target, ref, "px")
