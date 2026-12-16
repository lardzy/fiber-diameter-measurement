"""Check the exact historical ABI used by the C# binding, without loading vendor DLLs."""
import gzip
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / "native/dsx_direct"
EVIDENCE = ROOT / "docs/research/dsx1000-implementation-2026-10-28/control/deeper-static-20261028"


@pytest.fixture(scope="module")
def bindings():
    names = (
        "startup-restored/OlydPort.dll.members.json",
        "startup-restored/OlydDeviceControl.dll.members.json",
        "position/device-evidence.json.gz",
        "position/xy-device-evidence.json.gz",
        "position/z-device-evidence.json.gz",
    )
    if not all((EVIDENCE / name).is_file() for name in names):
        pytest.skip("Retained static records absent from this checkout")
    source = "\n".join((NATIVE / name).read_text(encoding="utf-8")
                       for name in ("MotionVendor.cs", "MotionCompletion.cs"))
    identities = dict(re.findall(r'\{ "(Oly\w+)", "([a-f0-9]{64})" \}', source))
    methods = {}
    for name in names:
        blob = (EVIDENCE / name).read_bytes()
        record = json.loads(gzip.decompress(blob) if name.endswith(".gz") else blob)
        payload = record["normalized_result"]
        filename = Path(payload["artifact"]["path"]).stem
        assert identities[filename] == payload["artifact"]["sha256"]
        for method in payload["methods"]:
            methods[filename, int(method["token"], 16)] = method
    return source, methods


@pytest.mark.parametrize(
    "assembly,token,owner,method,params,result",
    [
        ("OlydPort", 0x4B, "PortConfig", "ReadPortConfigFile", [], "class:64"),
        ("OlydDeviceControl", 0x1A, "DeviceController", "CreateDeviceController", ["class:40"], "void"),
        ("OlydDeviceControl", 0x1C, "DeviceController", "InitInstance", [], "void"),
        ("OlydDeviceControl", 0x1D, "DeviceController", "ExitInstance", [], "void"),
        ("OlydDeviceControl", 0x1E, "DeviceController", "PortInitInstance", [], "void"),
        ("OlydDeviceControl", 0x1F, "DeviceController", "PortExitInstance", [], "void"),
        ("OlydDeviceControl", 0x21, "DeviceController", "GetErrorCode", [], "string"),
        ("OlydDeviceControl", 0x24, "DeviceController", "DetectUnits", [], "valuetype:28"),
        ("OlydDevice", 0x1C, "AHardwareWithPort", "WaitForAsyncCommandResponse", ["class:28"], "void"),
        ("OlydDevice", 0x2E, "CommandHandle", "Close", [], "void"),
        ("OlydMicroscope", 0x58, "HomocentricLight", "AsyncSetBrightness", ["u4"], "class:49"),
        ("OlydMicroscope", 0x7F, "ZDrive", "AsyncMoveAbsolutely", ["u4", "u4", "i4"], "class:49"),
        ("OlydMicroscope", 0x80, "ZDrive", "StopZ", [], "void"),
        ("OlydMicroscope", 0x84, "ZDrive", "GetZPosition", ["i4"], "u4"),
        ("OlydStage", 0x57, "SsuStage", "AsyncMoveAbsolutely", ["u4", "r8", "r8", "i4"], "class:45"),
        ("OlydStage", 0x5B, "SsuStage", "DecelerationStop", [], "void"),
        ("OlydStage", 0x5F, "SsuStage", "GetCoodinates", ["r8&", "r8&"], "void"),
        ("OlydStage", 0x6B, "SsuStage", "ConvertAbsoluteCoordinatesFromSoftToHard",
         ["r8", "r8", "i4&", "i4&", "i4"], "void"),
    ],
)
def test_motion_vendor_signature(bindings, assembly, token, owner, method, params, result):
    source, methods = bindings
    metadata = methods[assembly, 0x06000000 + token]
    assert metadata["declaring_type"].split(".")[-1] == owner
    assert metadata["flags"] & 7 == 6  # public
    assert metadata["name"] == method
    assert metadata["signature"]["parameter_types"] == params
    assert metadata["signature"]["return_type"] == result
    assert f'"{method}"' in source


def test_light_command_bound_matches_vendor_metadata(bindings):
    _, methods = bindings
    body = methods["OlydMicroscope", 0x06000058]["body"]["anchors"]
    assert any(op["opcode"] == "ldc.i4" and op["operand"] == "42352" for op in body)
    assert body[next(i for i, op in enumerate(body) if op["operand"] == "42352") + 1]["opcode"] == "ble.un.s"


def _application_task(token, name, il_hash):
    path = EVIDENCE / "startup-restored/OlybApplicationDomain.dll.members.json"
    if not path.is_file():
        pytest.skip("Retained static records absent from this checkout")
    payload = json.loads(path.read_bytes())["normalized_result"]
    digest = payload["artifact"]["sha256"]
    assert digest == "3cc9c9fce7439430d426b0dc1dc28e3ca6d3545e3c1976683f260541629394ba"
    source = (NATIVE / "MechanicalConfiguration.cs").read_text(encoding="utf-8")
    assert f'"OlybApplicationDomain.dll", "{digest}"' in source
    method = next(m for m in payload["methods"] if int(m["token"], 16) == token)
    assert method["declaring_type"].endswith(".ApplicationService") and method["name"] == name
    body = method["body"]
    assert body["il_sha256"] == il_hash
    assert body["issue"] is None and body["truncated_instructions"] == 0
    assert len(body["anchors"]) == body["decoded_instruction_count"] == body["instruction_count"]
    symbols = {
        ref["token"]: ref["parent_name"].split(".")[-1] + "." + ref["name"]
        for ref in payload["member_refs"]
    }
    symbols.update({s["token"]: s["value"] for s in payload["user_strings"]["literals"]})
    return {
        op["il_offset"]: (op["opcode"], symbols.get(op["operand"], op["operand"]))
        for op in body["anchors"]
    }


def test_vendor_system_configuration_uses_database_backlight():
    il = _application_task(
        0x06000027, "SystemConfigurationCheckTask",
        "9e18a67ddb12976666baf376b540f6aaa6f9f53e0e973f6232092a5d3a3acd76",
    )
    assert il[0] == ("call", "DaoHelper.GetSystemVariationMaster")
    assert il[0x2C] == ("callvirt", "SystemVariationMaster.get_BackLightAvailable")
    assert il[0xA8] == ("callvirt", "DeviceController.DetectUnits")
    assert il[0x1C2] == ("call", "UnitInfo.get_CNSL")
    assert all(operand != "UnitInfo.get_BLED" for _, operand in il.values())
    assert il[0x2BD] == ("ldstr", "BACKLIGHT_ISVALID : {0} / {1}")
    assert il[0x2C9] == ("ldstr", "---")
    # Only frame 2 overrides the database value in local 6. The TF is frame 0.
    assert [pc for pc, op in il.items() if op == ("stloc.s", "6")] == [0x31, 0x35E]
    assert il[0x35A] == ("ldc.i4.2", None)
    assert il[0x35B] == ("bne.un.s", str(0x360))
    assert il[0x35D] == ("ldc.i4.0", None)
    assert il[0x368] == ("ldloc.s", "6")
    assert il[0x36A] == ("call", "DaoHelper.GetSystemVariationMaster")


def test_vendor_error_code_checks_fifth_digit_in_each_group():
    il = _application_task(
        0x06000017, "GetErrorCodeTask",
        "896b3a6e8f64b557116baa32fbd26de56f415787f5b44dec8dcb77167f80fbe8",
    )
    assert il[5] == ("callvirt", "DeviceController.GetErrorCode")
    assert il[0x5D] == ("ldstr", "E")
    assert il[0x67] == ("brtrue", str(0x109))  # Skip E without advancing the digit index.
    assert il[0xB9] == ("ldstr", ",")
    assert il[0xCF] == ("ldc.i4.0", None)
    assert il[0xD0] == ("stloc.3", None)
    # Zero-based index 4 and a nonzero character set the error flag in local 4.
    assert il[0xE9] == ("ldloc.3", None)
    assert il[0xEA] == ("ldc.i4.4", None)
    assert il[0xEB] == ("bne.un.s", str(0x105))
    assert il[0xF4] == ("ldstr", "0")
    assert il[0xF9] == ("call", "String.op_Inequality")
    assert il[0xFE] == ("brfalse.s", str(0x105))
    assert il[0x100] == ("ldc.i4.1", None)
    assert il[0x101] == ("stloc.s", "4")


def test_motion_fixture_with_installed_compiler(tmp_path):
    if sys.platform == "win32":
        compiler = Path(r"C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe")
        if not compiler.is_file():
            pytest.skip("Requires .NET Framework x64 C# compiler")
        compile_command = [str(compiler), "/codepage:65001"]
        run = []
    elif shutil.which("mcs") and shutil.which("mono"):
        compile_command = ["mcs"]
        run = ["mono"]
    else:
        pytest.skip("Requires .NET Framework x64 C# compiler or Mono")
    output = tmp_path / "MotionTests.exe"
    subprocess.run(
        [*compile_command, "/nologo", "/platform:x64", f"/out:{output}",
         *sorted(p.name for pattern in ("Motion*.cs", "Mechanical*.cs") for p in NATIVE.glob(pattern)),
         "/r:System.Configuration.dll", "/r:System.ServiceProcess.dll",
         *(str(Path("tests") / (name + "Tests.cs")) for name in ("Motion", "Observation", "Parking", "Database"))],
        cwd=NATIVE, timeout=30, check=True,
    )
    result = subprocess.run([*run, str(output)], cwd=tmp_path, timeout=15, check=True, capture_output=True)
    assert b"Motion fixture PASS" in result.stdout
