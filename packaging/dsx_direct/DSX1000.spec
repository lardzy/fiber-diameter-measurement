from pathlib import Path
import sys
from PyInstaller.utils.hooks import collect_data_files, copy_metadata

root = Path(SPECPATH).parents[1]
datas = [(str(root / "LICENSE"), ".")]
for distribution in ("numpy", "tifffile", "opencv-python", "PySide6", "PySide6_Essentials", "shiboken6"):
    datas += copy_metadata(distribution)
datas += collect_data_files("cv2", includes=["LICENSE*"])
datas += collect_data_files("PySide6", includes=["*LICENSE*", "**/LICENSE*", "**/licenses/*"])
python_license = Path(sys.base_prefix) / "LICENSE.txt"
if python_license.is_file():
    datas.append((str(python_license), "licenses/python"))
a = Analysis([str(root / "tools/run_dsx_direct.py")],
    pathex=[str(root / "src"), str(root / "tools")], binaries=[], datas=datas,
    hiddenimports=["dsx_direct_selftest"], hookspath=[], runtime_hooks=[],
    excludes=["matplotlib","scipy","skimage","torch","torchvision","pandas","zarr",
              "pytest","IPython","jupyter","PyQt5","PyQt6","fdm._vendor"], noarchive=False)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="DSX1000", debug=False,
          bootloader_ignore_signals=False, strip=False, upx=False, console=False)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name="DSX1000")
