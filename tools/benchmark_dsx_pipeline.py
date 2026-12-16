"""Reproducible software-only pipeline run; never loads vendor or hardware APIs."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fdm.dsx.acquisition import SimulatedBackend, acquire
from fdm.dsx.plan import Position, ScanPlan
from fdm.dsx.processing import export_fdmslide, register_session
from fdm.dsx.session import ScanSession, file_sha256
from fdm.services.digital_slide_store import DigitalSlideStore


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--size", type=int, default=1200)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    plan = ScanPlan(Position("0", "0", "-26593.53"), 3, 3, 5,
                    str(args.size * .8), str(args.size * .8), "21.72", "1", "1",
                    args.size, args.size, "synthetic/benchmark/1")
    phases = {}
    start = time.perf_counter()
    with ScanSession.create(args.output / "raw.dsxscan", plan, source="simulation") as session:
        acquire(session, SimulatedBackend(plan))
        phases["simulate_and_durably_save_45_frames_seconds"] = time.perf_counter() - start
    start = time.perf_counter()
    registered = register_session(args.output / "raw.dsxscan", 2)
    phases["register_reference_layer_seconds"] = time.perf_counter() - start
    start = time.perf_counter()
    slide = export_fdmslide(args.output / "raw.dsxscan", registered, args.output / "full-z.fdmslide")
    phases["stream_all_5_layers_to_fdmslide_seconds"] = time.perf_counter() - start
    start = time.perf_counter()
    with ScanSession(args.output / "raw.dsxscan", read_only=True) as raw:
        audit = raw.audit()
    phases["audit_source_hashes_seconds"] = time.perf_counter() - start
    manifest = DigitalSlideStore.read_manifest_read_only(slide)
    report = {"schema": "fdm.dsx.pipeline-benchmark/1", "created_utc": datetime.now(timezone.utc).isoformat(),
              "source": "simulation", "hardware_commands": 0, "hardware_performance_measured": False,
              "plan": plan.to_dict(), "phases": phases, "audit": audit,
              "registered_edges": sum(e.accepted for e in registered.registration.edges),
              "rejected_edges": sum(not e.accepted for e in registered.registration.edges),
              "output_dimensions": [manifest.width, manifest.height], "output_layers": len(manifest.focus_levels),
              "render_chunks": manifest.tile_count, "fdmslide_bytes": slide.stat().st_size,
              "fdmslide_sha256": file_sha256(slide)}
    try:
        import resource
        maximum = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        report["process_peak_rss_bytes"] = maximum if sys.platform == "darwin" else maximum * 1024
    except ImportError:
        pass
    (args.output / "benchmark.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
