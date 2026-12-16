"""Standalone DSX entry point. No FDM main window and no implicit device session."""

import sys
from pathlib import Path

if not getattr(sys, "frozen", False):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main():
    if sys.argv[1:2] == ["--self-test"] and len(sys.argv) == 3:
        import os

        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        from dsx_direct_selftest import check

        return check(Path(sys.argv[2]))
    from PySide6.QtWidgets import QApplication, QMessageBox

    app = QApplication(sys.argv)
    app.setOrganizationName("FDM")
    app.setApplicationName("DSX1000 Direct")
    try:
        if sys.argv[1:] == ["--review"]:
            from fdm.ui.dsx_workbench import DsxWorkbench

            window = DsxWorkbench()
        elif sys.argv[1:]:
            return 2
        else:
            from fdm.ui.dsx_r6_window import DsxAcquisitionWindow

            window = DsxAcquisitionWindow()
        if sys.argv[1:]:
            window.show()
        else:
            window.showMaximized()
    except Exception as exc:  # noqa: BLE001 - report failures at the process boundary
        QMessageBox.critical(None, "DSX1000", str(exc))
        return 1
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
