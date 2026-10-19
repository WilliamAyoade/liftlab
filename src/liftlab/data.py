"""Download public experiment datasets and load them into DuckDB."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import duckdb

from liftlab.config import (
    CRITEO_EXPECTED_ROWS,
    CRITEO_PATH,
    CRITEO_SOURCE,
    CRITEO_URLS,
    DATA_PROC,
    DATA_RAW,
    DB_PATH,
    HILLSTROM_EXPECTED_ROWS,
    HILLSTROM_PATH,
    HILLSTROM_SOURCE,
    HILLSTROM_URLS,
)
from liftlab.log import log


def _download(urls: list[str], dest: Path, min_bytes: int) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size >= min_bytes:
        log(f"already have {dest.name} ({dest.stat().st_size:,} bytes)")
        return
    last_err: Exception | None = None
    for url in urls:
        log(f"downloading {dest.name} from {url}")
        try:
            subprocess.run(
                [
                    "curl",
                    "-L",
                    "--fail",
                    "--retry",
                    "5",
                    "--retry-delay",
                    "3",
                    "-C",
                    "-",
                    "-o",
                    str(dest),
                    url,
                ],
                check=True,
            )
            if dest.exists() and dest.stat().st_size >= min_bytes:
                log(f"downloaded {dest.name} ({dest.stat().st_size:,} bytes)")
                return
            last_err = RuntimeError(f"{dest.name} too small after {url}")
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            log(f"failed {url}: {exc}")
    raise RuntimeError(f"could not download {dest.name}: {last_err}")


def connect(read_only: bool = False) -> duckdb.DuckDBPyConnection:
    DATA_PROC.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(DB_PATH), read_only=read_only)


def load_tables() -> dict:
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    DATA_PROC.mkdir(parents=True, exist_ok=True)
    _download(CRITEO_URLS, CRITEO_PATH, min_bytes=80_000_000)
    _download(HILLSTROM_URLS, HILLSTROM_PATH, min_bytes=1_000_000)

    con = connect(read_only=False)
    log("loading Criteo into DuckDB (this can take a few minutes)")
    con.execute("PRAGMA threads=8")
    con.execute(
        f"""
        CREATE OR REPLACE TABLE criteo AS
        SELECT
            f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11,
            CAST(treatment AS INTEGER) AS treatment,
            CAST(conversion AS INTEGER) AS conversion,
            CAST(visit AS INTEGER) AS visit,
            CAST(exposure AS INTEGER) AS exposure
        FROM read_csv(
            '{CRITEO_PATH.as_posix()}',
            header=true,
            auto_detect=true,
            sample_size=50000
        )
        """
    )
    log("loading Hillstrom into DuckDB")
    # DuckDB treats `conversion` as a reserved name, so read then rename.
    con.execute(
        f"""
        CREATE OR REPLACE TABLE hillstrom AS
        SELECT * FROM read_csv(
            '{HILLSTROM_PATH.as_posix()}',
            header=true,
            auto_detect=true
        )
        """
    )
    cols = [r[0] for r in con.execute("DESCRIBE hillstrom").fetchall()]
    log(f"Hillstrom columns={cols}")
    if "_conversion" in cols and "conversion" not in cols:
        con.execute('ALTER TABLE hillstrom RENAME COLUMN "_conversion" TO conversion')
    spend_cols = [c for c in cols if c.strip() == "spend" and c != "spend"]
    for extra in spend_cols:
        con.execute(f'ALTER TABLE hillstrom RENAME COLUMN "{extra}" TO spend')
    criteo_n = int(con.execute("SELECT COUNT(*) FROM criteo").fetchone()[0])
    hill_n = int(con.execute("SELECT COUNT(*) FROM hillstrom").fetchone()[0])
    criteo_cols = [r[0] for r in con.execute("DESCRIBE criteo").fetchall()]
    log(f"Criteo rows={criteo_n:,} cols={criteo_cols}")
    log(f"Hillstrom rows={hill_n:,}")
    if abs(criteo_n - CRITEO_EXPECTED_ROWS) / CRITEO_EXPECTED_ROWS > 0.05:
        log(
            f"WARNING: Criteo row count {criteo_n:,} differs from "
            f"documented {CRITEO_EXPECTED_ROWS:,}"
        )
    if hill_n != HILLSTROM_EXPECTED_ROWS:
        log(
            f"WARNING: Hillstrom row count {hill_n:,} differs from "
            f"documented {HILLSTROM_EXPECTED_ROWS:,}"
        )

    manifest = {
        "criteo": {
            "source": CRITEO_SOURCE,
            "path": str(CRITEO_PATH),
            "rows": criteo_n,
            "expected_rows": CRITEO_EXPECTED_ROWS,
            "bytes": CRITEO_PATH.stat().st_size,
        },
        "hillstrom": {
            "source": HILLSTROM_SOURCE,
            "path": str(HILLSTROM_PATH),
            "rows": hill_n,
            "expected_rows": HILLSTROM_EXPECTED_ROWS,
            "bytes": HILLSTROM_PATH.stat().st_size,
        },
        "duckdb": str(DB_PATH),
    }
    man_path = DATA_PROC / "sources.json"
    man_path.write_text(json.dumps(manifest, indent=2))
    log(f"wrote {man_path}")
    con.close()
    return manifest


def main() -> None:
    load_tables()


if __name__ == "__main__":
    main()
