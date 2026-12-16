"""Portable GUI entry; the main FDM app keeps its existing digital-slide entry."""
from pathlib import Path
import sys

if not getattr(sys, "frozen", False):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from PySide6.QtWidgets import QApplication
from fdm.ui.dsx_workbench import DsxWorkbench
from fdm.ui.dsx_field_panel import DsxFieldPanel


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--validate-portable":
        if len(sys.argv) != 3:
            raise SystemExit("Usage: --validate-portable OUTPUT_DIRECTORY")
        from dsx_workbench_validation import validate_portable
        return validate_portable(Path(sys.argv[2]))
    if len(sys.argv) > 1 and sys.argv[1] == "--validate-mapping":
        if len(sys.argv) != 3:
            raise SystemExit("Usage: --validate-mapping OUTPUT_DIRECTORY")
        from dsx_mapping_windows_validation import validate_mapping_portable
        return validate_mapping_portable(Path(sys.argv[2]))
    if len(sys.argv) > 1 and sys.argv[1] == "--validate-mapping-binding":
        if len(sys.argv) != 3:
            raise SystemExit("Usage: --validate-mapping-binding OUTPUT_DIRECTORY")
        from dsx_binding_windows_validation import validate_binding_portable
        return validate_binding_portable(Path(sys.argv[2]))
    app = QApplication(sys.argv)
    app.setApplicationName("FDM DSX1000 Workbench")
    app.setOrganizationName("FDM")
    window = DsxWorkbench()
    window.tabs.addTab(DsxFieldPanel(window), "实机验证准备")
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
