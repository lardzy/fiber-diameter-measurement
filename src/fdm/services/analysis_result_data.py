"""Read numerical result pages whose size exceeded the project's inline limits."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from fdm.analysis_artifacts import AnalysisArtifact, AnalysisAssetReference
from fdm.services.analysis_asset_io import open_verified_analysis_npz


@dataclass(frozen=True, slots=True)
class AssetTable:
    name: str
    columns: tuple[str, ...]
    rows: NDArray


@dataclass(frozen=True, slots=True)
class AssetCurve:
    name: str
    x: NDArray
    y: NDArray
    x_unit: str
    y_unit: str


_PARTICLE_COLUMNS = (
    "序号",
    "精确面积(px²)",
    "面积",
    "质心X(px)",
    "质心Y(px)",
    "周长(px)",
    "圆度",
    "孔洞数",
    "接触边缘",
)
_MAXIMA_COLUMNS = ("序号", "X(px)", "Y(px)", "强度", "prominence")
_BRANCH_COLUMNS = ("序号", "起点X", "起点Y", "终点X", "终点Y", "长度", "闭环")
_CIRCLE_COLUMNS = ("序号", "中心X(px)", "中心Y(px)", "半径(px)")
_TABLE_MEMBERS = {
    "fdm.particle-table.v1": ("粒子明细", "values", _PARTICLE_COLUMNS),
    "fdm.maxima-table.v1": ("极值点", "values", _MAXIMA_COLUMNS),
    "fdm.maxima-table.v2": ("极值点", "values", _MAXIMA_COLUMNS),
    "fdm.skeleton-network.v1": ("骨架分支", "branches", _BRANCH_COLUMNS),
    "fdm.skeleton-network.v2": ("骨架分支", "branches", _BRANCH_COLUMNS),
    "fdm.local-thickness.v1": ("最大内切圆", "maximal_circles", _CIRCLE_COLUMNS),
    "fdm.local-thickness.v2": ("最大内切圆", "maximal_circles", _CIRCLE_COLUMNS),
}


def analysis_spatial_unit(artifact: AnalysisArtifact) -> str:
    signature = artifact.dependency_signature
    calibration = signature.dependencies.get("calibration") if signature else None
    if isinstance(calibration, dict) and calibration.get("unit"):
        return str(calibration["unit"])
    return str(
        artifact.scalars.get("unit")
        or ("px" if not artifact.calibration_signature else "")
    )


def numerical_assets(
    artifact: AnalysisArtifact, *, curves: bool = False
) -> dict[str, AnalysisAssetReference]:
    inline = {item.name for item in (artifact.curves if curves else artifact.tables)}
    result = {}
    for reference in artifact.assets:
        metadata = reference.metadata
        schema = str(metadata["schema"])
        if curves and schema == "fdm.intensity-profile.v1":
            name = "强度剖面"
            required = ("distance", "value")
        elif not curves and schema in _TABLE_MEMBERS:
            name, member, _ = _TABLE_MEMBERS[schema]
            required = (member,)
        else:
            continue
        members = metadata.get("members")
        if isinstance(members, dict) and not all(key in members for key in required):
            continue
        if name not in inline:
            result[name] = reference
    return result


def read_numerical_asset(
    path: Path, reference: AnalysisAssetReference, spatial_unit: str
) -> AssetTable | AssetCurve:
    schema = str(reference.metadata["schema"])
    with open_verified_analysis_npz(path, reference) as archive:
        if schema == "fdm.intensity-profile.v1":
            distance = archive["distance"]
            value = archive["value"]
            if (
                distance.ndim != 1
                or distance.shape != value.shape
                or not np.isfinite(distance).all()
            ):
                raise ValueError("强度剖面的距离和取值不匹配。")
            return AssetCurve("强度剖面", distance, value, spatial_unit, "强度")
        name, member, columns = _TABLE_MEMBERS[schema]
        values = archive[member]
        if values.ndim != 2 or values.shape[1] != len(columns):
            raise ValueError(f"{name}的列数与资产格式不符。")
        return AssetTable(name, columns, values)
