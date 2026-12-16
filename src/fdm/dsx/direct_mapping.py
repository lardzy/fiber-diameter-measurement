"""Seven snapshot pairs from the direct controller, never a motor command.

Each acquisition is the TIFF *and* its readback JSON. A provisional matrix
does not authorize a move and is only usable in the creating optical revision.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from uuid import uuid4

import numpy as np
import tifffile

from .direct_fields import mapping_identity
from .direct_trial import physical
from .mapping import LABELS, MappingFrame, _calibrate_planes
from .plan import Position
from .session import file_sha256, json_text
from .stitching import PixelCalibration


@dataclass(frozen=True)
class Observation:
    path: Path
    image_hash: str
    metadata_hash: str
    identity: dict
    frame: MappingFrame

    def verify(self):
        if self.image_hash != file_sha256(self.path) or self.metadata_hash != file_sha256(
            self.path.with_suffix(".json")
        ):
            raise ValueError(f"标定原图或配套记录已改变，请重新拍摄 {self.frame.label}")


def _position(state, info, simulated):
    if simulated:
        return Position(*state["position"])
    before = physical(state["position"])
    if not state.get("can_move") or not info.get("after_position") or before != physical(info["after_position"]):
        raise ValueError("拍摄前后位置不一致或未回读，无法建立映射")
    return Position(*before)


def _check_location(label, origin, current):
    if current.z_um != origin.z_um:
        raise ValueError("七帧标定须保持同一焦面，请勿改变 Z")
    same_x, same_y = origin.x_um == current.x_um, origin.y_um == current.y_um
    if label.startswith("O") and not (same_x and same_y):
        raise ValueError("请先回到 O0 的 XY 位置")
    if label == "X" and (same_x or not same_y):
        raise ValueError("X 帧只允许沿 X 轴移动")
    if label == "Y" and (same_y or not same_x):
        raise ValueError("Y 帧只允许沿 Y 轴移动")
    if label == "H" and (same_x or same_y):
        raise ValueError("H 帧须在 X、Y 两轴均有位移")


def _capture_mode(state, reply, simulated, fid, identity):
    mode = {"identity": identity, "illumination": state.get("light_percent")}
    if not simulated:
        proof = reply["receipt"]
        if (
            proof.get("source") != "CM74-SIA"
            or proof.get("frame_id") != fid
            or proof.get("request_id") != fid
            or not proof.get("camera_session")
            or proof.get("freshness_verified") is not True
            or proof.get("callback_verified") is not True
            or proof.get("exposure_mode") != 0
            or proof.get("exposure_us", 0) <= 0
            or [proof.get("width"), proof.get("height")] != identity["sensor"]
        ):
            raise ValueError("请使用相同画幅、已核实标尺和手动曝光新帧")
        mode.update({k: proof[k] for k in ("camera_session", "orientation", "iso", "exposure_us")})
    return sha256(json_text(mode).encode()).hexdigest()


def read_snapshot(path, previous=()) -> Observation:
    """Load only the newly delivered controller snapshot; never infer a position."""
    if len(previous) >= len(LABELS):
        raise ValueError("已采完七帧")
    label = LABELS[len(previous)]
    path = Path(path)
    meta = path.with_suffix(".json").read_bytes()
    info = json.loads(meta)
    if info.get("schema") != "fdm.dsx.snapshot/1":
        raise ValueError("需要本次单帧及其配套 JSON")
    state, reply = info["state"], info["receipt"]
    identity = mapping_identity(state)
    simulated = identity["mode"] == "simulation"
    if info.get("source") != ("demo" if simulated else "candidate"):
        raise ValueError("拍摄模式和来源不一致")
    position = _position(state, info, simulated)
    fid = reply.get("frame_id")
    if not fid or any(o.frame.capture_id == fid for o in previous):
        raise ValueError("每次回位都须独立拍摄，不能复用旧帧")
    mode_key = _capture_mode(state, reply, simulated, fid, identity)
    if previous:
        if previous[0].frame.mode_identity != mode_key:
            raise ValueError("本次连接、物镜、画幅、标尺或拍摄条件已改变，请重新开始")
        _check_location(label, previous[0].frame.position_um, position)
    raw = path.read_bytes()
    image_hash, meta_hash = sha256(raw).hexdigest(), sha256(meta).hexdigest()
    if image_hash != info.get("sha256"):
        raise ValueError("图像与拍摄记录的 SHA-256 不符")
    # The simulated sensor is deterministic at the same exact location.
    # Bind TIFF + original capture metadata, with a separate TIFF hash.
    pair_hash = sha256((image_hash + meta_hash).encode("ascii")).hexdigest()
    image = tifffile.imread(BytesIO(raw))
    w, h = identity["image"]
    if image.dtype != np.uint8 or image.shape != (h, w, 3):
        raise ValueError("标定仅接受当前画幅下的 RGB8 原始图像")
    scale = float(identity["scale"])
    calibration = PixelCalibration(scale, scale, w, h, "direct-" + mode_key)
    frame = MappingFrame(
        label, image, position, calibration, fid, pair_hash,
        identity["motion_session"] or "simulation",
        "operator_recorded" if simulated else "hardware_query",
        path.with_suffix(".json").name,
        fid,
        mode_key,
        image_type="DirectSimulation" if simulated else "CM74-SIA",
    )
    return Observation(path, image_hash, meta_hash, identity, frame)


def analyze_snapshots(observations, marks, cancelled=None) -> tuple[dict, Path]:
    if len(observations) != len(LABELS):
        raise ValueError("需要依次拍摄 O0、X、O1、Y、O2、H、O3")
    identity = observations[0].identity
    simulated = identity["mode"] == "simulation"
    result = _calibrate_planes(
        [o.frame for o in observations],
        marks,
        image_type="DirectSimulation" if simulated else "CM74-SIA",
        source_scope="simulation" if simulated else "field_recorded",
        cancelled=cancelled,
    )
    for o in observations:
        o.verify()
    value = {
        "schema": "fdm.dsx.direct-map/1",
        "identity": identity,
        "reviewed": False,
        "result": result.to_dict(),
        "inputs": [
            {"label": o.frame.label, "file": o.path.name, "tiff_sha256": o.image_hash, "json_sha256": o.metadata_hash}
            for o in observations
        ],
    }
    output = observations[-1].path.with_name("mapping-" + uuid4().hex[:12] + ".json")
    encoded = json_text(value)
    with output.open("x", encoding="utf-8") as stream:
        stream.write(encoded)
    # Keep tuples/arrays in memory identical to the re-opened scan manifest.
    return json.loads(encoded), output
