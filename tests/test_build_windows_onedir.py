from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys
from types import ModuleType
import unittest
from unittest.mock import patch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from build_support import RuntimeProfileCheck
from build_windows_onedir import (
    build,
    check_windows_build_dependencies,
    main as onedir_main,
    run_packaged_self_check,
)


def _prepare_build_root(root: Path) -> None:
    (root / "packaging" / "pyinstaller").mkdir(parents=True, exist_ok=True)
    (root / "packaging" / "inno-setup").mkdir(parents=True, exist_ok=True)
    (root / "src" / "fdm").mkdir(parents=True, exist_ok=True)
    (root / "packaging" / "pyinstaller" / "fdm_onedir.spec").write_text("# stub\n", encoding="utf-8")
    (root / "src" / "fdm" / "version.py").write_text('__version__ = "1.2.3"\n', encoding="utf-8")
    templates_root = root / "runtime" / "content-templates"
    templates_root.mkdir(parents=True)
    (templates_root / "internal-template.xlsm").write_bytes(b"template")


class BuildWindowsOnedirTests(unittest.TestCase):
    def setUp(self) -> None:
        self._dependency_patcher = patch(
            "build_windows_onedir.check_windows_build_dependencies",
            return_value=[],
        )
        self._dependency_mock = self._dependency_patcher.start()
        self.addCleanup(self._dependency_patcher.stop)
        native_patcher = patch("build_windows_onedir.ensure_native_kernels", return_value=[])
        self._native_mock = native_patcher.start()
        self.addCleanup(native_patcher.stop)

    @staticmethod
    def _native_report():
        return {
            "ok": True, "backend": "native", "api_version": 1, "compiled_extension": True,
            "build_info": {"api_version": 1, "compiler": "test", "python_abi": "test",
                           "pybind11_version": "3.0.4", "source_sha256": "a" * 64},
            "cases": {name: True for name in ("boundary_segments", "contour_sections", "prune_short_spurs", "inputs_unchanged")},
        }

    @staticmethod
    def _cu_live_report():
        return {"ok": True, "revision": 6, "cases": {name: True for name in (
            "manual_native", "traditional_native", "multiscale_native", "optical_adaptive", "optical_empty", "optical_worker", "content_formula",
            "field_motion", "field_preparation", "project_roundtrip", "microview_bridge_import",
            "microview_bridge_build", "microview_bridge_transport",
            "content_deferred_rebuild", "content_width_undo", "content_width_redo",
            "evidence_png_gray", "evidence_png_bgr", "evidence_png_bgra",
            "evidence_leases_released", "project_asset_rebase",
            "candidate_alignment_worker", "candidate_alignment_same",
            "candidate_alignment_noisy", "candidate_alignment_drift",
            "candidate_alignment_reference_reset", "candidate_alignment_closed",
            "candidate_alignment_child_process")}}

    def test_failed_native_rebuild_preserves_existing_package(self) -> None:
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _prepare_build_root(root)
            previous = root / "dist/windows/FiberDiameterMeasurement/previous.exe"
            previous.parent.mkdir(parents=True)
            previous.write_bytes(b"previous package")
            self._native_mock.return_value = ["native kernel build probe failed: stale binary"]
            with (
                patch.dict(sys.modules, {"PyInstaller": ModuleType("PyInstaller")}),
                patch("build_windows_onedir.check_runtime_profile") as profile_mock,
                patch("build_windows_onedir.subprocess.run") as run_mock,
            ):
                self.assertEqual(build(True, console=False, bootloader_debug=False, root=root), 1)
            profile_mock.assert_not_called()
            run_mock.assert_not_called()
            self.assertEqual(previous.read_bytes(), b"previous package")
            self._native_mock.assert_called_once_with(root)

    def test_missing_native_is_deferred_to_automatic_builder(self) -> None:
        with patch("build_windows_onedir.importlib.util.find_spec", return_value=object()) as find:
            self.assertEqual(check_windows_build_dependencies("core", root=PROJECT_ROOT), [])
        self.assertNotIn("fdm._native._kernels", [call.args[0] for call in find.call_args_list])

    def test_cli_public_release_excludes_both_private_components(self) -> None:
        with (
            patch.object(sys, "argv", ["build_windows_onedir.py", "--public-release"]),
            patch("build_windows_onedir.build", return_value=0) as build_mock,
        ):
            result = onedir_main()

        self.assertEqual(result, 0)
        self.assertTrue(build_mock.call_args.kwargs["exclude_area_models"])
        self.assertTrue(build_mock.call_args.kwargs["exclude_content_templates"])

    def test_spec_uses_flat_onedir_layout_for_all_executables(self) -> None:
        spec_payload = (
            PROJECT_ROOT / "packaging" / "pyinstaller" / "fdm_onedir.spec"
        ).read_text(encoding="utf-8")

        self.assertEqual(spec_payload.count('contents_directory="."'), 3)
        self.assertIn('name="FiberScreenshotTool"', spec_payload)
        self.assertIn("FDM_EXCLUDED_COMPONENTS", spec_payload)
        self.assertIn("collect_private_content_template_datas", spec_payload)
        self.assertIn("resolve_runtime_profile", spec_payload)
        self.assertEqual(spec_payload.count('hookspath=[str(project_root / "packaging" / "pyinstaller" / "hooks")]'), 3)
        hook_payload = (PROJECT_ROOT / "packaging" / "pyinstaller" / "hooks" / "hook-fdm.services.fiber_quick_geometry.py").read_text(encoding="utf-8")
        self.assertIn('"scikit-image", "scipy", "lazy-loader"', hook_payload)
        self.assertIn('hiddenimports = ["skimage.morphology"]', hook_payload)
        self.assertIn('includes=["**/*.pyi"]', hook_payload)
        self.assertIn("copy_metadata(distribution_name)", spec_payload)
        self.assertIn('collection_packages.add("et_xmlfile")', spec_payload)
        self.assertIn('hiddenimports.append("fdm._native._microview")', spec_payload)
        self.assertIn('"fdm._native._kernels", "fdm._native._microview"}', spec_payload)

    def test_dependency_probe_is_derived_from_inherited_runtime_profile(self) -> None:
        def find_spec(module_name: str):
            if module_name in {"openpyxl", "httpx", "torch"}:
                return None
            return object()

        with patch(
            "build_windows_onedir.importlib.util.find_spec",
            side_effect=find_spec,
        ):
            self.assertEqual(
                check_windows_build_dependencies("core", root=PROJECT_ROOT),
                ["openpyxl", "httpx"],
            )
            self.assertEqual(
                check_windows_build_dependencies("full", root=PROJECT_ROOT),
                ["openpyxl", "httpx", "torch"],
            )

    def test_build_blocks_before_pyinstaller_when_profile_dependency_is_missing(self) -> None:
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _prepare_build_root(root)
            self._dependency_mock.return_value = ["openpyxl"]

            with (
                patch.dict(sys.modules, {"PyInstaller": ModuleType("PyInstaller")}),
                patch("build_windows_onedir.check_runtime_profile") as profile_mock,
                patch("build_windows_onedir.subprocess.run") as run_mock,
            ):
                result = build(
                    clean=True,
                    console=False,
                    bootloader_debug=False,
                    profile="full",
                    root=root,
                )

            self.assertEqual(result, 1)
            profile_mock.assert_not_called()
            run_mock.assert_not_called()
            self._dependency_mock.assert_called_once_with("full", root=root)
            self._native_mock.assert_not_called()

    def test_dependency_probe_reports_the_scikit_image_distribution_name(self) -> None:
        with patch("build_windows_onedir.importlib.util.find_spec", side_effect=lambda name: None if name == "skimage" else object()):
            self.assertEqual(check_windows_build_dependencies("core", root=PROJECT_ROOT), ["scikit-image"])

    def test_installer_displays_the_project_license_before_installation(self) -> None:
        installer_payload = (
            PROJECT_ROOT / "packaging" / "inno-setup" / "fdm_installer.iss"
        ).read_text(encoding="utf-8")

        self.assertIn('LicenseFile={#ProjectRoot}\\LICENSE', installer_payload)
        self.assertIn('#ifnexist ProjectRoot + "\\LICENSE"', installer_payload)
        self.assertIn('ScreenshotToolExeName "FiberScreenshotTool.exe"', installer_payload)
        self.assertIn('Name: "{group}\\Fiber 截图工具"', installer_payload)
        self.assertIn("procedure RemoveOwnedScreenshotAutostart();", installer_payload)
        self.assertIn("CompareText(Trim(CurrentCommand), QuotedCommand)", installer_payload)
        self.assertIn("CompareText(Trim(CurrentCommand), UnquotedCommand)", installer_payload)
        self.assertIn("ScreenshotAutostartValueName", installer_payload)

    def test_packaged_self_check_rejects_contradictory_or_invalid_error_payloads(self) -> None:
        cases = (
            ({"ok": True, "errors": ["worker failed"]}, ["worker failed"]),
            ({"ok": True, "errors": "worker failed"}, ["packaged self-check errors field must be a list of strings"]),
            ({"ok": True, "errors": [1]}, ["packaged self-check errors field must be a list of strings"]),
            ([{"ok": True}], ["packaged self-check JSON root must be an object"]),
        )
        for payload, expected_errors in cases:
            with self.subTest(payload=payload), TemporaryDirectory() as tmpdir:
                completed = subprocess.CompletedProcess(
                    [],
                    0,
                    stdout=json.dumps(payload),
                    stderr="",
                )
                with patch("build_windows_onedir.subprocess.run", return_value=completed):
                    errors = run_packaged_self_check(Path(tmpdir))

                self.assertEqual(errors, expected_errors)

    @staticmethod
    def _scale_report():
        from fdm.ui.scale_overlay_self_check import run_scale_overlay_self_check
        return run_scale_overlay_self_check()

    def test_packaged_self_check_requires_completed_windowed_rendering(self) -> None:
        for overlay in (
            None,
            "skipped_non_windows",
            False,
            {"ok": True},
            {"ok": False, "worker_stdio_none": True},
        ):
            with self.subTest(overlay=overlay), TemporaryDirectory() as tmpdir:
                payload = {
                    "ok": True,
                    "errors": [],
                    "functional_checks": {"overlay_renderer": overlay},
                }
                completed = subprocess.CompletedProcess(
                    [], 0, stdout=json.dumps(payload), stderr=""
                )
                with patch(
                    "build_windows_onedir.subprocess.run", return_value=completed
                ):
                    errors = run_packaged_self_check(Path(tmpdir))
                self.assertEqual(
                    errors,
                    [
                        "packaged self-check did not pass the windowed overlay renderer probe"
                    ],
                )

        with TemporaryDirectory() as tmpdir:
            payload["functional_checks"]["overlay_renderer"] = {
                "ok": True,
                "worker_stdio_none": True,
                "scale_overlay": self._scale_report(),
            }
            payload["functional_checks"]["fiber_quick_geometry"] = {
                "ok": True,
                "backend": "skimage_zhang",
                "geometry_revision": 3,
                "backend_version": "0.26.0",
                "compiled_extension": True,
            }
            from fdm.ui.watermark_self_check import run_watermark_self_check

            payload["functional_checks"]["watermark_renderer"] = run_watermark_self_check()
            from fdm.ui.project_save_self_check import run_project_save_self_check
            payload["functional_checks"]["project_save"] = run_project_save_self_check()
            payload["functional_checks"]["native_kernels"] = self._native_report()
            payload["functional_checks"]["cu_live_measurement"] = self._cu_live_report()
            completed = subprocess.CompletedProcess(
                [], 0, stdout=json.dumps(payload), stderr=""
            )
            with patch("build_windows_onedir.subprocess.run", return_value=completed):
                self.assertEqual(run_packaged_self_check(Path(tmpdir)), [])

            native = self._native_report()
            invalid = [None, {"ok": True}, {**native, "backend": "python"},
                       {**native, "compiled_extension": False}, {**native, "api_version": 2},
                       {**native, "build_info": {**native["build_info"], "source_sha256": ""}}]
            invalid += [{**native, "cases": {**native["cases"], name: False}} for name in native["cases"]]
            for report in invalid:
                payload["functional_checks"]["native_kernels"] = report
                completed = subprocess.CompletedProcess([], 0, stdout=json.dumps(payload), stderr="")
                with self.subTest(native=report), patch("build_windows_onedir.subprocess.run", return_value=completed):
                    self.assertEqual(run_packaged_self_check(Path(tmpdir)), ["packaged self-check did not pass the native kernels probe"])

    def test_background_save_probe_is_required_and_checked_per_case(self) -> None:
        from fdm.ui.watermark_self_check import run_watermark_self_check
        from fdm.ui.project_save_self_check import run_project_save_self_check
        save = run_project_save_self_check()
        self.assertTrue(save["ok"])
        payload = {"ok": True, "errors": [], "functional_checks": {
            "overlay_renderer": {"ok": True, "worker_stdio_none": True, "scale_overlay": self._scale_report()},
            "fiber_quick_geometry": {"ok": True, "backend": "skimage_zhang", "geometry_revision": 3,
                                     "backend_version": "0.26.0", "compiled_extension": True},
            "watermark_renderer": run_watermark_self_check(),
        }}
        invalid = [None, {"ok": True, "revision": 1, "cases": {}}, {**save, "revision": 0}]
        for name in save["cases"]:
            for value in (None, False):
                cases = dict(save["cases"])
                if value is None:
                    cases.pop(name)
                else:
                    cases[name] = value
                invalid.append({**save, "cases": cases})
        with TemporaryDirectory() as tmpdir:
            for invalid_save in invalid:
                payload["functional_checks"]["project_save"] = invalid_save
                completed = subprocess.CompletedProcess([], 0, stdout=json.dumps(payload), stderr="")
                with self.subTest(save=invalid_save), patch("build_windows_onedir.subprocess.run", return_value=completed):
                    self.assertEqual(run_packaged_self_check(Path(tmpdir)), ["packaged self-check did not pass the background project save probe"])

    def test_failed_watermark_report_is_saved_and_names_failed_cases(self) -> None:
        # Shape of the reported Windows failure, including its generic error.
        cases = {"codec_png": True, "tile@2": True} | {
            f"{name}@{dpr}": False
            for name in ("text", "datetime_text", "datetime_logo")
            for dpr in ("1", "1.5", "2")
        }
        for runtime in (None, {"qt_platform": "offscreen", "font_family_count": 0}):
            with self.subTest(runtime=runtime), TemporaryDirectory() as tmpdir:
                payload = {
                    "ok": False,
                    "errors": ["watermark renderer self-check returned a failure"],
                    "functional_checks": {"watermark_renderer": {"ok": False, "cases": cases, "runtime": runtime}},
                }
                completed = subprocess.CompletedProcess(
                    [], 1, stdout="\ufeff" + json.dumps(payload), stderr="QFontDatabase: Cannot find font directory\n",
                )
                report_path = Path(tmpdir) / "build" / "self-check" / "packaged-runtime.json"
                with patch("build_windows_onedir.subprocess.run", return_value=completed):
                    errors = run_packaged_self_check(Path(tmpdir), report_path=report_path)
                self.assertEqual(json.loads(report_path.read_text(encoding="utf-8")), payload)
                self.assertIn('\n  "functional_checks"', report_path.read_text(encoding="utf-8"))
                self.assertEqual(report_path.with_suffix(".stderr.log").read_text(encoding="utf-8"), completed.stderr)
                self.assertEqual(errors[0], payload["errors"][0])
                for name, passed in cases.items():
                    self.assertEqual(name in errors[1], not passed)
                if runtime:
                    self.assertIn("font families=0", errors[1])

    def test_malformed_self_check_output_is_preserved_for_diagnosis(self) -> None:
        with TemporaryDirectory() as tmpdir:
            report_path = Path(tmpdir) / "self-check.json"
            completed = subprocess.CompletedProcess([], 1, stdout="interrupted JSON", stderr="Qt failed\n")
            with patch("build_windows_onedir.subprocess.run", return_value=completed):
                errors = run_packaged_self_check(Path(tmpdir), report_path=report_path)
            self.assertIn("did not return JSON", errors[0])
            self.assertEqual(report_path.read_text(encoding="utf-8"), completed.stdout)
            self.assertEqual(report_path.with_suffix(".stderr.log").read_text(encoding="utf-8"), completed.stderr)

    def test_timed_out_self_check_preserves_partial_output(self) -> None:
        with TemporaryDirectory() as tmpdir:
            report_path = Path(tmpdir) / "self-check.json"
            failure = subprocess.TimeoutExpired("self-check", 600, output=b"partial", stderr=b"last warning")
            with patch("build_windows_onedir.subprocess.run", side_effect=failure):
                errors = run_packaged_self_check(Path(tmpdir), report_path=report_path)
            self.assertIn("unable to execute", errors[0])
            self.assertEqual(report_path.read_text(encoding="utf-8"), "partial")
            self.assertIn("last warning", report_path.with_suffix(".stderr.log").read_text(encoding="utf-8"))

    def test_packaged_self_check_rejects_missing_or_noncompiled_diameter_probe(self) -> None:
        for geometry in (
            None,
            {"ok": False},
            {"ok": True, "backend": "python"},
            {"ok": True, "backend": "skimage_zhang", "backend_version": "0.26.0", "compiled_extension": False},
            {"ok": True, "backend": "skimage_zhang", "backend_version": "0.26.0", "compiled_extension": True, "geometry_revision": 1},
            {"ok": True, "backend": "skimage_zhang", "backend_version": "0.26.0", "compiled_extension": True, "geometry_revision": 2},
        ):
            with self.subTest(geometry=geometry), TemporaryDirectory() as tmpdir:
                payload = {"ok": True, "errors": [], "functional_checks": {
                    "overlay_renderer": {"ok": True, "worker_stdio_none": True, "scale_overlay": self._scale_report()},
                    "fiber_quick_geometry": geometry,
                }}
                completed = subprocess.CompletedProcess([], 0, stdout=json.dumps(payload), stderr="")
                with patch("build_windows_onedir.subprocess.run", return_value=completed):
                    self.assertEqual(run_packaged_self_check(Path(tmpdir)), ["packaged self-check did not pass the compiled quick diameter probe"])

    def test_packaged_self_check_rejects_missing_or_incomplete_scale_probe(self) -> None:
        invalid_scales = [None, {"ok": False}, {"ok": True, "revision": 1, "cases": {}}]
        for name in ("endpoint_pixels", "fractional_span_coverage", "style_variants", "division_geometry", "actual_layout_geometry"):
            for missing in (True, False):
                scale = self._scale_report()
                if missing:
                    scale["cases"].pop(name)
                else:
                    scale["cases"][name] = False
                invalid_scales.append(scale)
        for scale in invalid_scales:
            payload = {"ok": True, "errors": [], "functional_checks": {
                "overlay_renderer": {"ok": True, "worker_stdio_none": True, "scale_overlay": scale},
            }}
            completed = subprocess.CompletedProcess([], 0, stdout=json.dumps(payload), stderr="")
            with TemporaryDirectory() as tmpdir, patch("build_windows_onedir.subprocess.run", return_value=completed):
                self.assertEqual(run_packaged_self_check(Path(tmpdir)), ["packaged self-check did not pass the scale preview/export probe"])

    def test_build_passes_profile_to_pyinstaller_and_generates_release_manifest(self) -> None:
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _prepare_build_root(root)
            app_dir = root / "dist" / "windows" / "FiberDiameterMeasurement"

            def run_pyinstaller(*_args, **_kwargs) -> subprocess.CompletedProcess[str]:
                app_dir.mkdir(parents=True, exist_ok=True)
                (app_dir / "FiberDiameterMeasurement.exe").write_bytes(b"main")
                (app_dir / "FiberAreaWorker.exe").write_bytes(b"worker")
                (app_dir / "FiberScreenshotTool.exe").write_bytes(b"screenshot")
                (app_dir / "runtime_assets.toml").write_text("schema_version = 1\n", encoding="utf-8")
                return subprocess.CompletedProcess([], 0)

            manifest_path = app_dir / "release-manifest.json"
            with (
                patch.dict(sys.modules, {"PyInstaller": ModuleType("PyInstaller")}),
                patch("build_windows_onedir.check_runtime_profile", return_value=RuntimeProfileCheck("core", (), ())),
                patch("build_windows_onedir.subprocess.run", side_effect=run_pyinstaller) as run_mock,
                patch("build_windows_onedir.write_release_manifest", return_value=manifest_path) as manifest_mock,
                patch("build_windows_onedir.run_packaged_self_check", return_value=[]) as self_check_mock,
            ):
                result = build(clean=True, console=False, bootloader_debug=False, profile="core", root=root)

            self.assertEqual(result, 0)
            self.assertIn("--clean", run_mock.call_args.args[0])
            self._native_mock.assert_called_once_with(root)
            self_check_mock.assert_called_once_with(
                app_dir, report_path=root / "build" / "self-check" / "packaged-runtime.json"
            )
            environment = run_mock.call_args.kwargs["env"]
            self.assertEqual(environment["FDM_BUILD_PROFILE"], "core")
            self.assertEqual(environment["FDM_STRICT_ASSET_HASHES"], "0")
            self.assertEqual(environment["FDM_EXCLUDED_COMPONENTS"], "")
            manifest_mock.assert_called_once_with(
                app_dir,
                root,
                profile="core",
                clean_build=True,
                excluded_components=(),
                included_components=("content-templates",),
            )

    def test_no_clean_reuses_analysis_but_rebuilds_and_checks_output(self) -> None:
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _prepare_build_root(root)
            cache = root / "build/pyinstaller/Analysis-00.toc"
            cache.parent.mkdir(parents=True)
            cache.write_text("cached analysis")
            app_dir = root / "dist/windows/FiberDiameterMeasurement"
            old_model = app_dir / "runtime/area-models/obsolete.pth"
            old_model.parent.mkdir(parents=True)
            old_model.write_bytes(b"old variant")

            def compile_changed_sources(command, **kwargs):
                self.assertNotIn("--clean", command)
                self.assertIn("PyInstaller", command)
                self.assertEqual(cache.read_text(), "cached analysis")
                self.assertFalse(old_model.exists(), "incremental builds must start with a fresh COLLECT directory")
                app_dir.mkdir(parents=True, exist_ok=True)
                for name in ("FiberDiameterMeasurement.exe", "FiberAreaWorker.exe", "FiberScreenshotTool.exe", "runtime_assets.toml"):
                    (app_dir / name).write_bytes(b"rebuilt content")
                return subprocess.CompletedProcess(command, 0)

            with (
                patch.dict(sys.modules, {"PyInstaller": ModuleType("PyInstaller")}),
                patch("build_windows_onedir.check_runtime_profile", return_value=RuntimeProfileCheck("core", (), ())),
                patch("build_windows_onedir.subprocess.run", side_effect=compile_changed_sources) as compiler,
                patch("build_windows_onedir.write_release_manifest") as manifest,
                patch("build_windows_onedir.run_packaged_self_check", return_value=[]) as check,
            ):
                self.assertEqual(build(clean=False, console=False, bootloader_debug=False, profile="core", root=root), 0)
            compiler.assert_called_once()
            check.assert_called_once()
            self.assertFalse(manifest.call_args.kwargs["clean_build"])

    def test_build_warns_and_continues_on_hash_mismatch_by_default(self) -> None:
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _prepare_build_root(root)
            app_dir = root / "dist" / "windows" / "FiberDiameterMeasurement"
            check = RuntimeProfileCheck("full", (), (), ("runtime/model.pth (hash mismatch)",))

            def run_pyinstaller(*_args, **_kwargs) -> subprocess.CompletedProcess[str]:
                app_dir.mkdir(parents=True, exist_ok=True)
                (app_dir / "FiberDiameterMeasurement.exe").write_bytes(b"main")
                (app_dir / "FiberAreaWorker.exe").write_bytes(b"worker")
                (app_dir / "FiberScreenshotTool.exe").write_bytes(b"screenshot")
                (app_dir / "runtime_assets.toml").write_text("schema_version = 1\n", encoding="utf-8")
                return subprocess.CompletedProcess([], 0)

            with (
                patch.dict(sys.modules, {"PyInstaller": ModuleType("PyInstaller")}),
                patch("build_windows_onedir.check_runtime_profile", return_value=check),
                patch("build_windows_onedir.subprocess.run", side_effect=run_pyinstaller) as run_mock,
                patch(
                    "build_windows_onedir.write_release_manifest",
                    return_value=app_dir / "release-manifest.json",
                ),
                patch("build_windows_onedir.run_packaged_self_check", return_value=[]),
            ):
                result = build(clean=True, console=False, bootloader_debug=False, profile="full", root=root)

            self.assertEqual(result, 0)
            self.assertEqual(run_mock.call_args.kwargs["env"]["FDM_STRICT_ASSET_HASHES"], "0")

    def test_build_can_exclude_both_private_components(self) -> None:
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _prepare_build_root(root)
            app_dir = root / "dist" / "windows" / "FiberDiameterMeasurement"

            def run_pyinstaller(*_args, **_kwargs) -> subprocess.CompletedProcess[str]:
                app_dir.mkdir(parents=True, exist_ok=True)
                (app_dir / "FiberDiameterMeasurement.exe").write_bytes(b"main")
                (app_dir / "FiberAreaWorker.exe").write_bytes(b"worker")
                (app_dir / "FiberScreenshotTool.exe").write_bytes(b"screenshot")
                (app_dir / "runtime_assets.toml").write_text("schema_version = 1\n", encoding="utf-8")
                return subprocess.CompletedProcess([], 0)

            manifest_path = app_dir / "release-manifest.json"
            with (
                patch.dict(sys.modules, {"PyInstaller": ModuleType("PyInstaller")}),
                patch(
                    "build_windows_onedir.check_runtime_profile",
                    return_value=RuntimeProfileCheck("full", (), ()),
                ) as profile_mock,
                patch("build_windows_onedir.subprocess.run", side_effect=run_pyinstaller) as run_mock,
                patch("build_windows_onedir.write_release_manifest", return_value=manifest_path) as manifest_mock,
                patch("build_windows_onedir.run_packaged_self_check", return_value=[]),
            ):
                result = build(
                    clean=True,
                    console=False,
                    bootloader_debug=False,
                    profile="full",
                    exclude_area_models=True,
                    exclude_content_templates=True,
                    root=root,
                )

            self.assertEqual(result, 0)
            exclusions = ("area-models", "content-templates")
            self.assertEqual(run_mock.call_args.kwargs["env"]["FDM_EXCLUDED_COMPONENTS"], ",".join(exclusions))
            self.assertEqual(profile_mock.call_args.kwargs["excluded_groups"], exclusions)
            manifest_mock.assert_called_once_with(
                app_dir,
                root,
                profile="full",
                clean_build=True,
                excluded_components=exclusions,
                included_components=(),
            )

    def test_default_build_requires_private_content_templates(self) -> None:
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _prepare_build_root(root)
            template = root / "runtime" / "content-templates" / "internal-template.xlsm"
            template.unlink()

            with (
                patch.dict(sys.modules, {"PyInstaller": ModuleType("PyInstaller")}),
                patch(
                    "build_windows_onedir.check_runtime_profile",
                    return_value=RuntimeProfileCheck("full", (), ()),
                ),
                patch("build_windows_onedir.subprocess.run") as run_mock,
            ):
                result = build(
                    clean=True,
                    console=False,
                    bootloader_debug=False,
                    profile="full",
                    root=root,
                )

            self.assertEqual(result, 1)
            run_mock.assert_not_called()

    def test_build_strict_hash_mode_blocks_before_pyinstaller(self) -> None:
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _prepare_build_root(root)
            check = RuntimeProfileCheck("full", (), (), ("runtime/model.pth (hash mismatch)",))

            with (
                patch.dict(sys.modules, {"PyInstaller": ModuleType("PyInstaller")}),
                patch("build_windows_onedir.check_runtime_profile", return_value=check),
                patch("build_windows_onedir.subprocess.run") as run_mock,
            ):
                result = build(
                    clean=True,
                    console=False,
                    bootloader_debug=False,
                    profile="full",
                    strict_asset_hashes=True,
                    root=root,
                )

            self.assertEqual(result, 1)
            run_mock.assert_not_called()

    def test_build_blocks_when_packaged_self_check_fails(self) -> None:
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _prepare_build_root(root)
            app_dir = root / "dist" / "windows" / "FiberDiameterMeasurement"

            def run_pyinstaller(*_args, **_kwargs) -> subprocess.CompletedProcess[str]:
                app_dir.mkdir(parents=True, exist_ok=True)
                (app_dir / "FiberDiameterMeasurement.exe").write_bytes(b"main")
                (app_dir / "FiberAreaWorker.exe").write_bytes(b"worker")
                (app_dir / "FiberScreenshotTool.exe").write_bytes(b"screenshot")
                (app_dir / "runtime_assets.toml").write_text("schema_version = 1\n", encoding="utf-8")
                return subprocess.CompletedProcess([], 0)

            with (
                patch.dict(sys.modules, {"PyInstaller": ModuleType("PyInstaller")}),
                patch("build_windows_onedir.check_runtime_profile", return_value=RuntimeProfileCheck("full", (), ())),
                patch("build_windows_onedir.subprocess.run", side_effect=run_pyinstaller),
                patch("build_windows_onedir.write_release_manifest", return_value=app_dir / "release-manifest.json"),
                patch("build_windows_onedir.run_packaged_self_check", return_value=["worker failed"]),
            ):
                result = build(clean=True, console=False, bootloader_debug=False, profile="full", root=root)

            self.assertEqual(result, 1)

    def test_build_blocks_incomplete_full_profile_before_pyinstaller(self) -> None:
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _prepare_build_root(root)
            check = RuntimeProfileCheck("full", ("runtime/area-models/missing.pth",), ())

            with (
                patch.dict(sys.modules, {"PyInstaller": ModuleType("PyInstaller")}),
                patch("build_windows_onedir.check_runtime_profile", return_value=check),
                patch("build_windows_onedir.subprocess.run") as run_mock,
            ):
                result = build(clean=True, console=False, bootloader_debug=False, profile="full", root=root)

            self.assertEqual(result, 1)
            run_mock.assert_not_called()

    def test_build_blocks_incomplete_asset_metadata_before_pyinstaller(self) -> None:
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _prepare_build_root(root)
            check = RuntimeProfileCheck(
                "full",
                (),
                (),
                (),
                ("required_file 'runtime/area-infer/app/engine.py' is missing complete asset metadata",),
            )

            with (
                patch.dict(sys.modules, {"PyInstaller": ModuleType("PyInstaller")}),
                patch("build_windows_onedir.check_runtime_profile", return_value=check),
                patch("build_windows_onedir.subprocess.run") as run_mock,
            ):
                result = build(clean=True, console=False, bootloader_debug=False, profile="full", root=root)

            self.assertEqual(result, 1)
            run_mock.assert_not_called()

    def test_build_returns_failure_when_pyinstaller_process_fails(self) -> None:
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _prepare_build_root(root)

            with (
                patch.dict(sys.modules, {"PyInstaller": ModuleType("PyInstaller")}),
                patch("build_windows_onedir.check_runtime_profile", return_value=RuntimeProfileCheck("full", (), ())),
                patch(
                    "build_windows_onedir.subprocess.run",
                    side_effect=subprocess.CalledProcessError(1, ["PyInstaller"]),
                ),
                patch("build_windows_onedir.write_release_manifest") as manifest_mock,
                patch("build_windows_onedir.run_packaged_self_check") as self_check_mock,
            ):
                result = build(clean=True, console=False, bootloader_debug=False, profile="full", root=root)

            self.assertEqual(result, 1)
            manifest_mock.assert_not_called()
            self_check_mock.assert_not_called()

    def test_clean_build_blocks_when_stale_dist_cannot_be_removed(self) -> None:
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _prepare_build_root(root)
            stale_dist = root / "dist" / "windows"
            stale_dist.mkdir(parents=True)

            with (
                patch.dict(sys.modules, {"PyInstaller": ModuleType("PyInstaller")}),
                patch("build_windows_onedir.check_runtime_profile", return_value=RuntimeProfileCheck("full", (), ())),
                patch("build_windows_onedir.shutil.rmtree", side_effect=OSError("locked stale dist")),
                patch("build_windows_onedir.subprocess.run") as run_mock,
            ):
                result = build(clean=True, console=False, bootloader_debug=False, profile="full", root=root)

            self.assertEqual(result, 1)
            run_mock.assert_not_called()


if __name__ == "__main__":
    unittest.main()
