"""Check the trial workbench on a 1366x768 offscreen display with a 768x576 camera.

    .venv/bin/python scripts/validation/validate_trial_small_screen.py \
        --screenshots --output /tmp/fdm-trial-preview

Each scale runs in a separate Qt process with a fresh profile. The windowed
client reserves 78 physical pixels for a title bar and taskbar. Fullscreen
uses Qt's simulated screen, not a manually resized approximation. This checks
Qt rendering, not OS-specific window decorations or camera hardware.
"""
from __future__ import annotations

import argparse
from contextlib import chdir
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import traceback
from unittest.mock import patch


SCREEN = (1366, 768)
WINDOW = (1366, 690)
FRAME = (768, 576)
SCALES = (1.0, 1.25, 1.5)
EDGE = 0xFFFF00FF


def checked_frame():
    """A one-pixel border makes even a one-pixel crop unambiguous."""
    from PySide6.QtGui import QColor, QPainter
    from validate_workflow_redesign import synthetic_frame

    image = synthetic_frame(FRAME)
    width, height = FRAME
    painter = QPainter(image)
    for x in (0, width - 1):
        painter.fillRect(x, 0, 1, height, QColor.fromRgb(EDGE))
    for y in (0, height - 1):
        painter.fillRect(0, y, width, 1, QColor.fromRgb(EDGE))
    painter.end()
    return image


def intact_frame(pixmap, original):
    """Compare actual screen pixels, independently of the canvas transform."""
    import numpy as np
    from PySide6.QtGui import QImage

    raster = pixmap.toImage().convertToFormat(QImage.Format.Format_RGB32)
    screen = np.frombuffer(raster.constBits(), dtype=np.uint32).reshape(raster.height(), raster.width())
    source = np.frombuffer(original.constBits(), dtype=np.uint32).reshape(original.height(), original.width())
    rows, cols = np.nonzero(screen == EDGE)
    if not len(rows):
        return False
    x, y = int(cols.min()), int(rows.min())
    return np.array_equal(screen[y:y + original.height(), x:x + original.width()], source)


def visible(widget):
    return (widget is not None and widget.isVisible() and not widget.size().isEmpty()
            and widget.visibleRegion().boundingRect() == widget.rect())


def inspect_layout(h, page, image, name, report, screenshots):
    from PySide6.QtCore import QPoint, QRect, QSize
    from PySide6.QtTest import QTest

    h.backend.tick(image=image)
    QTest.qWait(150)  # Allow the record dock and the trial status timer to settle.
    h.backend.tick(image=image)
    window = h.window
    capture = window.grab()
    scroll, canvas = page.image_scroll, page.canvas
    viewport = scroll.viewport()
    dpr = canvas.devicePixelRatioF()
    scale, offset = canvas._transform()
    origin = canvas.mapTo(viewport, QPoint())
    frame = QRect(round((origin.x() + offset[0]) * dpr), round((origin.y() + offset[1]) * dpr), *FRAME)
    viewport_rect = QRect(QPoint(), viewport.size() * dpr)
    bars = [scroll.horizontalScrollBar(), scroll.verticalScrollBar()]
    controls = {key: visible(getattr(page, key, None)) for key in (
        "display_choice", "trial_sidebar", "workflow_tabs",
        "save_button", "ruler_choice", "measure_mode")}
    fullscreen_button = getattr(page, "trial_fullscreen_button", None)
    controls["trial_fullscreen_button"] = (
        visible(fullscreen_button) and fullscreen_button.isEnabled()
        and not fullscreen_button.icon().isNull() and fullscreen_button.defaultAction() is h.hub.fullscreen_action
    )
    if name.startswith("content-"):
        controls["classification_mode"] = visible(page.classification_mode)
        controls["visible_material_rows"] = sum(visible(row["select"]) for row in page.material_rows.values())
    compact = "regular" not in name
    if compact:
        header = h.hub.presentation
        controls["records"] = (
            visible(header.records_button) and header.records_button.isEnabled()
            and header.records_button.defaultAction() is h.hub.records_action
            and header.records_button.isChecked() == h.hub.records.is_open
        )
        controls["panels"] = (
            visible(header.panel_button) and header.panel_button.isEnabled()
            and header.panel_button.menu() is h.hub.trial_panel_menu
            and h.hub.compact_action in h.hub.trial_panel_menu.actions()
        )
        switch = header.switch_button
        controls["trial_switch"] = (
            visible(switch) and switch.isEnabled() and switch.menu() is not None
            and all(action in switch.menu().actions() and action.isEnabled()
                    for action in window._acquisition_page_actions)
        )
    else:
        controls["records"] = visible(page.records_toggle)
        controls["panels"] = visible(window._panel_command_button)
        controls["trial_switch"] = visible(h.hub.navigation)
    full = "fullscreen" in name
    expected = window.screen().size() if full else QSize(*h.size)
    info = report["layouts"][name] = {
        "logical_window": window.size().toTuple(),
        "logical_minimum": window.minimumSize().toTuple(),
        "logical_sidebar": page.trial_sidebar.size().toTuple(),
        "logical_records": h.hub.records.dock.size().toTuple() if h.hub.records.is_open else None,
        "physical_window": capture.size().toTuple(),
        "physical_viewport": viewport_rect.size().toTuple(),
        "physical_visible": viewport_rect.intersected(frame).size().toTuple(),
        "exact_frame_match": intact_frame(capture, image),
        "physical_pixel_scale": scale * dpr,
        "scrollbars_xy": [bar.isVisible() for bar in bars],
        "controls": controls,
    }
    if screenshots and not capture.save(str(screenshots / f"{name}.png")):
        raise OSError(f"Failed to save {name}.png")
    errors = report["errors"]
    if window.size() != expected or window.isFullScreen() != full:
        errors.append(f"{name}: expected {expected.toTuple()} fullscreen={full}, "
                      f"got {window.size().toTuple()} fullscreen={window.isFullScreen()}")
    if not canvas.frame or canvas.frame.size != FRAME or abs(scale * dpr - 1) > 1e-6:
        errors.append(f"{name}: missing frame or changed actual-pixel scale")
    expected_open = not name.endswith("hidden")
    if h.hub.records.is_open != expected_open:
        errors.append(f"{name}: record panel visibility changed")
    elif h.hub.records.is_open and not name.endswith(h.hub.records.preferences["position"]):
        errors.append(f"{name}: record panel moved unexpectedly")
    if not report["baseline"] and not controls["trial_fullscreen_button"]:
        errors.append(f"{name}: fullscreen button clipped, missing or disabled")
    if compact:
        for key, available in controls.items():
            if not available and key != "trial_fullscreen_button":
                errors.append(f"{name}: {key} clipped or unavailable")
        # Explicit left docking consumes horizontal space by user choice.
        if name.endswith("left"):
            if viewport_rect.width() < FRAME[0] and not info["scrollbars_xy"][0]:
                errors.append(f"{name}: no horizontal scrollbar to reach the clipped frame")
        elif not info["exact_frame_match"] or any(info["scrollbars_xy"]):
            errors.append(f"{name}: expected the original unscaled frame without scrollbars")
    print(f"{name:29} visible={info['physical_visible']} exact={info['exact_frame_match']}")


def exercise(h, report, screenshots):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from fdm.live_experiment.models import MaterialSnapshot
    from validate_workflow_redesign import settle, wait_ready

    hub = h.enter()
    image = checked_frame()
    for index, mode in enumerate(("content", "diameter"), 1):
        hub.select_page(index)
        wait_ready(lambda: hub._selected == index and hub._page_load_state == "ready")
        wait_ready(h.window._capture_manager.is_preview_active)
        h.backend.tick(image=image)
        page = hub.pages.currentWidget()
        page.display_binding.set_mode("pixel")
        page.ruler_choice.setCurrentIndex(1)
        page.ruler_choice.activated.emit(1)
        if mode == "content":
            names = ("绵羊毛", "山羊绒", "棉", "亚麻", "苎麻", "聚酯纤维", "锦纶", "粘胶纤维", "其他纤维")
            page.session.set_materials([MaterialSnapshot(str(i), label, 1.3) for i, label in enumerate(names)])
            page._refresh_materials()
        settle()

        def inspect_docks(layout):
            hub.records.close()
            inspect_layout(h, page, image, f"{mode}-{layout}-hidden", report, screenshots)
            for position in ("bottom", "left"):
                hub.records.set_position(position)
                if not hub.records.is_open:
                    hub.records.open()
                inspect_layout(h, page, image, f"{mode}-{layout}-{position}", report, screenshots)
            hub.records.set_position("bottom")
            settle()
            # Do not carry one case's already reported geometry failure into the next.
            if not h.window.isFullScreen() and h.window.size().toTuple() != h.size:
                h.window.resize(*h.size)
                settle()

        inspect_docks("regular")
        if report["baseline"]:
            continue
        if hub.compact_action.isChecked():
            raise AssertionError(f"{mode}: unexpected compact default or shared preference")
        hub.compact_action.trigger()
        wait_ready(hub.compact_action.isChecked)
        inspect_docks("compact")
        QTest.mouseClick(page.trial_fullscreen_button, Qt.MouseButton.LeftButton)
        wait_ready(lambda: h.window.isFullScreen() and hub.fullscreen_action.isChecked())
        inspect_docks("fullscreen")
        QTest.keyClick(h.window, Qt.Key.Key_F11)
        wait_ready(lambda: not h.window.isFullScreen() and not hub.fullscreen_action.isChecked())
        QTest.qWait(120)
        report.setdefault("restored_windows", {})[mode] = h.window.size().toTuple()
        if h.window.size().toTuple() != h.size:
            report["errors"].append(f"{mode}: fullscreen exit changed the previous window dimensions")
            h.window.resize(*h.size)
        if not hub.compact_action.isChecked():
            report["errors"].append(f"{mode}: fullscreen exit did not restore compact layout")


def run_scale(args, output):
    scale = args.scale
    output.mkdir(parents=True, exist_ok=True)
    logical = tuple(round(n / scale) for n in WINDOW)
    report = dict(scale=scale, screen=SCREEN, client=WINDOW, camera=FRAME, theme=args.theme,
                  baseline=args.baseline, simulated=True, layouts={}, errors=[])
    try:
        with tempfile.TemporaryDirectory(prefix="fdm-trial-layout-") as tmp, chdir(tmp):
            # Avoid an absolute Windows drive letter in Qt's colon-delimited platform arguments.
            Path("screen.json").write_text(json.dumps({"screens": [{
                "name": "Trial", "width": SCREEN[0], "height": SCREEN[1],
                "logicalDpi": 96, "logicalBaseDpi": 96, "dpr": 1}]}), encoding="utf-8")
            for key in ("QT_SCREEN_SCALE_FACTORS", "QT_FONT_DPI", "QT_ENABLE_HIGHDPI_SCALING"):
                os.environ.pop(key, None)
            os.environ.update(QT_QPA_PLATFORM="offscreen:configfile=screen.json", QT_SCALE_FACTOR=str(scale))
            from validate_workflow_redesign import FakeCaptureBackend, WorkflowHarness
            harness = WorkflowHarness(Path(tmp) / "profile", theme=args.theme, size=logical,
                                      backend=FakeCaptureBackend(FRAME))
            try:
                with harness as h, patch("fdm.ui.trial_excel_lifecycle.ensure_live_excel"):
                    screen = h.window.screen()
                    if (screen.size().toTuple() != tuple(round(n / scale) for n in SCREEN)
                            or screen.devicePixelRatio() != scale):
                        raise AssertionError("The Qt offscreen platform did not honor the simulated screen configuration")
                    exercise(h, report, output if args.screenshots else None)
            finally:
                report["errors"].extend(harness.slot_errors)
                report["errors"].extend(harness.modal_messages)
    except Exception:
        report["errors"].append(traceback.format_exc())
    report["passed"] = not report["errors"]
    path = output / "layout.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{scale:.0%}: {path}  {'PASS' if report['passed'] else report['errors']}")
    return int(not report["passed"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--scale", type=float, choices=SCALES, help="By default run all three scales")
    parser.add_argument("--theme", choices=("dark", "light", "navy", "warm"), default="dark")
    parser.add_argument("--screenshots", action="store_true", help="Save a PNG of every main window")
    parser.add_argument("--baseline", action="store_true", help="Only measure the existing regular layout")
    args = parser.parse_args()
    output = (args.output or Path(tempfile.mkdtemp(prefix="fdm-screen-report-"))).resolve()
    script = Path(__file__).resolve()
    if args.scale is not None:
        sys.path.insert(0, str(script.parents[2] / "src"))
        return run_scale(args, output / str(round(100 * args.scale)))
    results = []
    for scale in SCALES:
        cmd = [sys.executable, str(script), "--theme", args.theme, "--output", str(output), "--scale", str(scale)]
        if args.screenshots:
            cmd.append("--screenshots")
        if args.baseline:
            cmd.append("--baseline")
        results.append(subprocess.run(cmd).returncode)
    return int(any(results))


if __name__ == "__main__":
    raise SystemExit(main())
