"""Portable build acceptance. Deliberately no vendor DLL loads or hardware commands."""

import json
import os
import subprocess
import tempfile
import traceback
import zipfile
from pathlib import Path


def check(directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    report = {"source": "simulation", "hardware_validated": False, "passed": False}
    try:
        from PySide6.QtWidgets import QApplication

        from fdm.dsx.direct import DirectController
        from fdm.dsx.direct_host import Host, host_path
        from fdm.dsx.session import ScanSession
        from fdm.services.digital_slide_store import DigitalSlideStore
        from fdm.ui.dsx_r6_window import DsxAcquisitionWindow
        from fdm.ui.dsx_workbench import DsxWorkbench

        app = QApplication.instance() or QApplication([])
        if os.name == "nt":
            for bits in ("64", "32"):
                helper = host_path().with_name(f"DsxConfig{bits}.exe")
                if not helper.with_suffix(".exe.config").is_file():
                    raise AssertionError("configuration helper is incomplete")
                check_arch = subprocess.check_output(
                    [str(helper), "--check-architecture"], timeout=10, creationflags=subprocess.CREATE_NO_WINDOW
                )
                if check_arch.decode("utf-8-sig").strip() != f"DSX-CONFIG{bits}/4":
                    raise AssertionError("station helper architecture mismatch")
            report["config_helper"] = "x64 + x86, architecture only, no DB connection"
            host = Host(lambda *args: None)
            try:
                report["host"] = host.call("hello", timeout=10)["message"]
                if host.call("stop")["stop_confirmed"]:
                    raise AssertionError("idle host reported mechanical stop")
                if not host.call("close")["released"]:
                    raise AssertionError("host did not close")
            finally:
                host.finish()
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            controller = DirectController(log_root=tmp)
            window = DsxAcquisitionWindow(controller=controller, output_root=tmp, startup=False)
            window.resize(1280, 720)
            window.show()
            app.processEvents()
            if controller.state["connected"]:
                raise AssertionError("unexpected connection")
            window.close()
            review = DsxWorkbench()
            review.close()
            app.processEvents()
            controller.initialize("simulation")
            controller.optical("mode", "PO")
            controller.optical("slot", 2)
            if controller.state["optics"]["mode"] != "PO":
                raise AssertionError("lost compatible PO selection")
            controller.register_lens("3-1",2,"MPLFLN1.25X","LMPLFLN50XBD")
            controller.optical("slot",1)
            if controller.state["optics"]["mode"] != "BF" or not controller.state["optics"]["po_supported"]:
                raise AssertionError("incompatible PO fallback")
            controller.optical("zoom", 1.)
            controller.optical("aspect", "4:3")
            if controller.frame().shape[:2] != (1200,1600):
                raise AssertionError("preview crop")
            controller.optical("aspect", "1:1")
            report["optics"] = "simulation: PO/BF, two slots, 4:3 and 1:1"

            controller.light(50)
            controller.exposure(10)
            controller.move("1", "0", "-21.72")
            controller.drag(5, 2)
            controller.snapshot(tmp)
            fixed = {
                "mode": "fixed",
                "x": "0",
                "y": "0",
                "z": "-43.44",
                "step_z": "21.72",
                "step_x": "1536",
                "step_y": "1536",
                "columns": "3",
                "rows": "3",
                "layers": "5",
            }
            bounds = {
                "mode": "bounds",
                "x": 1536,
                "y": 0,
                "z": "21.72",
                "x2": 0,
                "y2": 0,
                "z2": "-21.72",
                "step_z": "21.72",
                "overlap": 20,
            }
            for s, n, layers in [(fixed, 45, 5), (bounds, 6, 3)]:
                dst = Path(tmp) / s["mode"]
                if controller.preview_plan(s)["frames"] != n:
                    raise AssertionError("unexpected frame count")
                controller.scan(s, str(dst), lambda _: None)
                with ScanSession(next(dst.glob("*.dsxscan")), read_only=True) as session:
                    audit = session.audit()
                    if session.count != n or session.status != "complete" or not audit["complete_data"]:
                        raise AssertionError("incomplete raw stack")
                store = DigitalSlideStore(next(dst.glob("*.fdmslide")))
                store.open_read_only()
                try:
                    m = store.read_manifest()
                    if m.focus_levels != list(range(layers)) or m.metadata["dsx"]["source"] != "simulation":
                        raise AssertionError("slide identity mismatch")
                    for z in m.focus_levels:
                        tile = store.list_tile_descriptors(z_index=z)[0]
                        if store.read_tile_image(tile.tile_id).isNull():
                            raise AssertionError("unreadable tile")
                    report[s["mode"]] = {"frames": n, "layers": layers, "width": m.width, "height": m.height}
                finally:
                    store.close()
            state = controller.state
            controller.park_for_exit((state["motion_session"],state["optical_revision"],state["position"]),park_z=True)
            controller.close()
            controller.initialize("simulation")
            controller.stop()
            controller.close()
            history = controller.history()
            if len(history)!=2 or {r["intent"] for r in history}!={"exit","release"}:
                raise AssertionError("independent connection logs")
            with zipfile.ZipFile(controller.export_history([r["id"] for r in history],tmp)) as history_zip:
                if history_zip.testzip() or "manifest.json" not in history_zip.namelist():
                    raise AssertionError("offline history export")
            report["history"] = "two sessions: confirmed exit and release"
            with zipfile.ZipFile(controller.bundle(tmp)) as z:
                if z.testzip() is not None or "events.jsonl" not in z.namelist():
                    raise AssertionError("report archive error")
        report["passed"] = True
    except Exception:  # noqa: BLE001 - persist portable test failures
        report["failure"] = traceback.format_exc()
    (directory / "selftest.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return 0 if report["passed"] else 1
