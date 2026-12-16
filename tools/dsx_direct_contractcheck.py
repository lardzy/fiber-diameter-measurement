"""Windows build check, temporary fake devices. Never shipped or run against hardware."""

import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def check(exe):
    from fdm.dsx import direct_host
    from fdm.dsx.direct import DirectController
    from fdm.dsx.session import ScanSession
    from fdm.services.digital_slide_store import DigitalSlideStore

    if exe.name != "TestStand.exe" or not exe.is_file():
        raise ValueError("requires the test-only stub")
    with (
        tempfile.TemporaryDirectory(dir=exe.parent) as folder,
        patch.object(direct_host, "host_path", return_value=exe),
    ):
        controller = DirectController(log_root=folder)
        if controller.preflight("cold") != "SYNTHETIC TEST ONLY":
            raise ValueError("not the test-only fixture")
        try:
            controller.initialize("cold")
            controller.initialize_motion()
            controller.move("0.3125", "-0.3125", "0")
            controller.move("-0.3125", "0.3125", "0")
            controller.exposure("1")
            controller.calibrate("0.8")
            controller.scan(
                {
                    "mode": "fixed",
                    "x": 0,
                    "y": 0,
                    "z": 20,
                    "columns": 1,
                    "rows": 1,
                    "layers": 5,
                    "step_x": 0,
                    "step_y": 0,
                    "step_z": 1,
                },
                folder,
                lambda _: None,
            )
            with ScanSession(next(Path(folder).glob("*.dsxscan")), read_only=True) as s:
                assert s.audit()["complete_data"] and not s.manifest["hardware_validated"]
                assert [s.frame_position(r).z_um for r in s.frames()] == list(range(20, 25))
                assert [int(s.read_frame(r)[0, 0, 2]) for r in s.frames()] == list(range(3, 8))
            slide = DigitalSlideStore(next(Path(folder).glob("*.fdmslide")))
            slide.open_read_only()
            try:
                assert slide.read_manifest().focus_levels == list(range(5))
            finally:
                slide.close()
            state = controller.state
            for z in ("21", "20"):
                controller.focus_to(
                    z, expected_position=controller.state["position"], session=state["motion_session"]
                )
            assert controller.state["position"][2] == "20"
            controller.meter()
            controller.frame()
            assert controller.state["imaging"]["us"] == 80000
            assert controller.state["imaging"]["dark"] == 1
            assert not controller.state["can_scan"]
        finally:
            controller.close()
    print(
        "SYNTHETIC ONLY: C# host, Python IPC, XY roundtrip, 5 Z targets, SIA receipts, raw TIFFs, "
        "slide, absolute Z and dark preview metering: PASS"
    )


if __name__ == "__main__":
    check(Path(sys.argv[1]).resolve())
