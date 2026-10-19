"""Run the full analysis stack and write results/summary.json."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone

import duckdb
import numpy as np

from liftlab import ab, cuped, hte, power, sequential, sql_layer
from liftlab.config import DB_PATH, RESULTS_DIR, ROOT, SUMMARY_PATH
from liftlab.log import log


def _machine() -> str:
    cpu = platform.processor() or platform.machine()
    try:
        brand = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
        if brand:
            cpu = brand
    except Exception:  # noqa: BLE001
        pass
    mem_gb = None
    try:
        mem = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip())
        mem_gb = mem / (1024**3)
    except Exception:  # noqa: BLE001
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            size = os.sysconf("SC_PAGE_SIZE")
            mem_gb = pages * size / (1024**3)
        except Exception:  # noqa: BLE001
            mem_gb = None
    mem_s = f", {mem_gb:.0f} GB RAM" if mem_gb else ""
    return f"{platform.platform()} ({cpu}{mem_s})"


def _run_tests() -> dict:
    log("running unit tests")
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", str(ROOT / "tests"), "-q"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
    )
    tail = (proc.stdout or "") + "\n" + (proc.stderr or "")
    summary_line = ""
    for line in tail.strip().splitlines()[::-1]:
        if line.strip():
            summary_line = line.strip()
            break
    return {
        "returncode": proc.returncode,
        "summary": summary_line,
        "passed": proc.returncode == 0,
        "stdout_tail": tail[-2000:],
    }


def run() -> dict:
    os.environ.setdefault("LOKY_MAX_CPU_COUNT", "8")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if not DB_PATH.exists():
        raise FileNotFoundError("DuckDB store missing. Run `make data` first.")

    m1 = sql_layer.run()
    m2 = ab.analyze()
    m3 = cuped.analyze()
    m4 = sequential.analyze()
    m5 = hte.analyze()
    m_power = power.analyze()
    tests = _run_tests()
    elapsed_min = (time.time() - t0) / 60.0

    summary = {
        "meta": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "duckdb": duckdb.__version__,
            "machine": _machine(),
            "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            "date_iso": datetime.now(timezone.utc).isoformat(),
            "criteo_rows": m1["criteo"]["users"],
            "hillstrom_rows": m1["hillstrom"]["users"],
            "runtime_min": elapsed_min,
            "tests": tests,
        },
        "m1": m1["criteo"],
        "m1_hillstrom": m1["hillstrom"],
        "m2": m2,
        "m3": m3,
        "m4": m4,
        "m5": m5,
        "m6": {
            "tests": tests["summary"],
            "tests_passed": tests["passed"],
            "pipeline_min": elapsed_min,
        },
        "power": m_power,
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2))
    log(f"wrote {SUMMARY_PATH} in {elapsed_min:.2f} min")
    return summary


def main() -> None:
    run()


if __name__ == "__main__":
    main()
