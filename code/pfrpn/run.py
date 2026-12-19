"""Run the study analysis using external data."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def main() -> None:
    if not __debug__:
        raise RuntimeError("Run without -O so assertions remain active.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["tables", "grids", "full"])
    parser.add_argument("--archive", required=True, type=Path, help="Working copy of the reproduction archive")
    parser.add_argument("--source", type=Path, help="Processed source archive for the full stage")
    args = parser.parse_args()

    archive = args.archive.resolve()
    if not (archive / "10_review_decisions.csv").is_file():
        parser.error("--archive must contain the numbered reference tables at its root")
    if args.stage == "full" and args.source is None:
        parser.error("full requires --source")

    env = os.environ.copy()
    env["DAM_ARCHIVE"] = str(archive)

    def run(script: Path, *arguments: str) -> None:
        subprocess.run([sys.executable, "-X", "utf8", str(script), *arguments], env=env, check=True)

    if args.stage == "full":
        source = str(args.source.resolve())
        run(HERE.parent / "validation" / "check_source.py", source)
        env["DAM_PROJECT"] = source
        env["DAM_REBUILD"] = "1"
        run(HERE / "calc" / "inversion.py", "--workers", "3")
        run(HERE / "calc" / "quality.py")
    if args.stage == "grids":
        run(HERE / "calc" / "background.py")
    if args.stage != "tables":
        run(HERE / "calc" / "periods.py")
        run(HERE / "calc" / "challenge.py")
    run(HERE / "verify.py", str(archive))
    run(HERE / "calc" / "audit.py")
    run(HERE / "calc" / "check_results.py")
    if args.stage != "tables":
        run(HERE / "calc" / "replay.py")


if __name__ == "__main__":
    main()
