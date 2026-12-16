"""CM74 ABI regression checks using saved projections. No vendor DLL is loaded."""

from __future__ import annotations

import gzip
import json
import os
import re
import struct
import subprocess
from hashlib import sha256
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "native/dsx_direct"
EVIDENCE = ROOT / "docs/research/dsx1000-implementation-2026-10-28/control/deeper-static-20261028"
DRIVER = "2a5469f216345909be66d8bfe59a9a3ab03f05ba962d075440980336729566d1"
CAMERA = "19a1e1b01cafda823c8daafe11f3b461705157213798f116fd90dc25119a0955"


def evidence(path):
    source = EVIDENCE / path
    if not source.exists():
        pytest.skip(f"Optional offline DSX evidence missing: {path}")
    if source.suffix == ".gz":
        with gzip.open(source) as stream:
            return json.load(stream)
    return json.loads(source.read_text(encoding="utf-8"))


def test_cm74_driver_bindings_match_ctrl_exports_and_winapi():
    native = (SRC / "CameraNative.cs").read_text(encoding="utf-8")
    assert DRIVER in native and CAMERA in native
    exports = evidence("camera-native/pe-identities-exports.json")["files"]
    ctrl = next(entry for entry in exports if entry["sha256"] == DRIVER)
    assert ctrl["machine"] == "0x8664"
    bound = set(re.findall(r'"(CAM_[a-zA-Z0-9_]+)"', native))
    assert {"CAM_CreateCameraEx", "CAM_InitCameraEx", "CAM_SIA_CaptureEx", "CAM_DeleteCameraEx"} <= bound
    assert not (bound - {item["name"] for item in ctrl["exports"]})
    assert not ({"CAM_LV_StartMovieEx", "CAM_SIA_StopEx"} & bound)
    methods = evidence("camera-init-lifecycle/pinvoke-evidence.json.gz")["normalized_result"]
    assert methods["artifact"]["sha256"] == CAMERA
    imports = {item["import_name"] for item in methods["pinvoke_imports"]
               if item["import_scope_name"] == "CamDriver64.dll" and item["call_convention"] == "winapi"}
    assert {"CAM_GetRegisteredCallbackEx", "CAM_EXP_GetManualShutterSpeedEx",
            "CAM_IP_GetOrientationEx", "CAM_EXP_GetIsoEx"} <= bound
    # Only these getters need evidence beyond the managed interface.
    assert bound - imports == {"CAM_SIA_GetCaptureImageSizeEx", "CAM_SIA_GetImageInformation",
                               "CAM_SIA_GetCCDImageTypeEx", "CAM_IP_GetColorSpace", "CAM_IP_GetHdrMode"}


def test_cm74_callback_and_exposure_abi():
    methods = evidence("camera-init-lifecycle/managed-full-evidence.json.gz")["normalized_result"]["methods"]
    params = {v["name"]: v["signature"]["parameter_types"] for v in methods}
    assert params["CAM_GetRegisteredCallbackEx"] == ["native-int", "native-int&", "native-int&"]
    assert params["CAM_IP_GetOrientationEx"] == ["native-int", "valuetype:193", "valuetype:137&", "i4&"]
    assert params["CAM_EXP_GetIsoEx"] == ["native-int", "valuetype:193", "i4&"]
    assert params["CAM_EXP_GetManualShutterSpeedEx"] == ["native-int", "valuetype:193", "native-int"]


def test_cm74_original_ctrl_binary_read_only():
    # Optional recheck of the raw, hash-bound x64 PE. Never import or execute it.
    directory = os.environ.get("DSX_CTRL_COPY", "/Volumes/LARD/2.中转/OLYMPUS/OLYMPUS/DSX-BSW/DSX-BSW-CTRL")
    path = Path(directory) / "CamDriver64.dll"
    if not path.is_file():
        pytest.skip("Set DSX_CTRL_COPY to the archived CTRL directory to reproduce native checks")
    data = path.read_bytes()
    assert sha256(data).hexdigest() == DRIVER

    def offset(address):
        # This specific PE has .text RVA 0x1000/raw 0x400, .rdata RVA 0x169000/raw 0x167800.
        return address - 0x180000000 - (0xC00 if address < 0x180169000 else 0x1800)

    for slot, target in {0x38: 0x180122FB0, 0x40: 0x18011D0C0, 0x160: 0x180118F90,
                         0x2A0: 0x18011B460, 0x378: 0x18011A790, 0x518: 0x18011D5B0,
                         0x880: 0x18011AD40, 0x5D0: 0x18011D9F0}.items():
        assert struct.unpack_from("<Q", data, offset(0x18016C568 + slot))[0] == target
    states = {}
    for address in range(0x18025CB10, 0x18025EBE0, 48):
        func, *allowed = struct.unpack_from("<12I", data, offset(address))
        states[func] = {n for n, valid in enumerate(allowed) if valid}
    assert states[5] == states[6] == {1, 3}  # callback register / readback
    assert 3 in states[0x8D] and 3 in states[0x98]  # SIA and metadata
    for address, code in {
        0x180123034: "4889bbf00100004889b3f8010000",  # callback + user writes
        0x18011D123: "488b83f0010000488906488b83f8010000488907",  # same two reads
        0x18011D65D: "8b83f89305008907",  # CCD mode
        0x18011A83E: "8b834c9305008907",  # color space
        0x18011B50E: "8b833c9305008907",  # orientation
        0x18011E3E0: "8b81c80300008902",  # first HDR i32
        0x18011E477: "488b812004000048894258c3",  # final HDR qword at +0x58
        0x180119100: "8b442430c7470440420f008907",  # EXP_T2 / 1,000,000
        0x18012BEE4: "418b405cc7421c40420f00894218",  # SIA descriptor+0x5c / 1,000,000
        0x180122B1E: "c7878c92050040420f008b465c898788920500",  # same descriptor field on Live
        0x180118A76: "8b838c9205008947048b83889205008907",  # Live shutter getter
    }.items():
        assert data.startswith(bytes.fromhex(code), offset(address)), hex(address)


def test_cm74_manual_mode_and_rational_layout():
    # Restore the complete IL from the retained _AutoExposureOff opcode counts,
    # offsets and call anchors. The immediate before SetExpMode is ldc.i4.0.
    raw = bytes.fromhex(
        "02 28 15 00 00 0a 6f 16 00 00 0a 6f 2a 00 00 0a 7d 38 00 00 04 "
        "28 15 00 00 0a 6f 16 00 00 0a 16 6f 17 00 00 0a "
        "28 15 00 00 0a 6f 16 00 00 0a 02 7b 38 00 00 04 6f 2b 00 00 0a 2a"
    )
    source = evidence("camera/OlybCameraDomain.dll.retained.json")["normalized_result"]
    method = next(v for v in source["methods"] if v["token"] == "0x0600002e")
    assert method["name"] == "_AutoExposureOff"
    assert method["body"]["il_sha256"] == sha256(raw).hexdigest()
    members = {v["token"]: v["name"] for v in source["member_refs"]}
    assert members["0x0a000017"] == "SetExpMode"
    assert members["0x0a00002b"] == "SetExpManualExposureTime"
    definition = evidence("camera-init-lifecycle/managed-full-evidence.json.gz")["normalized_result"]
    assert definition["artifact"]["sha256"] == CAMERA
    fields = [(v["name"], v["signature"]["field_type"]) for v in definition["fields"]
              if v["declaring_type"] == "CAM_RATIONAL"]
    assert fields == [("_UiNumerator", "u4"), ("_UiDenominator", "u4")]


@pytest.mark.skipif(os.name != "nt", reason="Win32 receiver fence and Framework x64 compiler")
def test_windows_cm74_adapter_without_hardware(tmp_path):
    compiler = Path(os.environ["WINDIR"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    exe = tmp_path / "CameraCheck.exe"
    subprocess.run([str(compiler), "/nologo", "/platform:x64", "/target:exe",
                    f"/out:{exe}", str(SRC / "CameraDevice.cs"), str(SRC / "CameraNative.cs"),
                    str(SRC / "tests/CameraCheck.cs")], cwd=tmp_path, timeout=40, check=True)
    report = subprocess.check_output([str(exe)], cwd=tmp_path, timeout=45)
    assert b"windows_fences=True vendor_loaded=false" in report
