"""Portable entry point for the complete Person 2 Lasso experiment."""

from __future__ import annotations

import argparse
import importlib
import subprocess
import sys
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEFAULT_ZIP = ROOT / "data" / "intraday.zip"
PREP = ROOT / "intraday_prep_v3.py"
RUNNER = ROOT / "run_person2_lasso.py"
DEFAULT_OUTPUT = ROOT / "results_reproduced"
DEFAULT_CACHE = ROOT / "cache" / "person2_panel.feather"
REQUIRED_MODULES = ("numpy", "pandas", "scipy", "sklearn", "pyarrow")


def check_environment(zip_path: Path) -> None:
    missing_modules: list[str] = []
    for module in REQUIRED_MODULES:
        try:
            importlib.import_module(module)
        except ImportError:
            missing_modules.append(module)

    missing_files = [path for path in (zip_path, PREP, RUNNER) if not path.exists()]
    if missing_modules or missing_files:
        if missing_modules:
            print("Missing Python modules:", ", ".join(missing_modules))
            print("Install them with: python -m pip install -r requirements.txt")
        if missing_files:
            print("Missing required files:")
            for path in missing_files:
                print(" -", path)
        raise SystemExit(1)

    with zipfile.ZipFile(zip_path) as archive:
        csv_files = [name for name in archive.namelist() if name.lower().endswith(".csv")]
    if len(csv_files) != 17:
        raise SystemExit(f"Expected 17 asset CSV files in {zip_path}, found {len(csv_files)}")

    print("Environment check passed.")
    print(f"Python: {sys.version.split()[0]}")
    print(f"Data: {zip_path}")
    print(f"Asset CSV files: {len(csv_files)}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the complete Person 2 Lasso analysis from this folder."
    )
    parser.add_argument("--zip", type=Path, default=DEFAULT_ZIP, help="Path to intraday.zip")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Directory for reproduced CSV and JSON results",
    )
    parser.add_argument("--check", action="store_true", help="Check files and dependencies only")
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Do not save or reuse the processed Feather panel",
    )
    args = parser.parse_args()

    zip_path = args.zip.expanduser().resolve()
    output = args.output.expanduser().resolve()
    check_environment(zip_path)
    if args.check:
        return

    output.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        str(RUNNER),
        "--zip",
        str(zip_path),
        "--prep",
        str(PREP),
        "--outdir",
        str(output),
    ]
    if not args.no_cache:
        DEFAULT_CACHE.parent.mkdir(parents=True, exist_ok=True)
        command.extend(["--cache", str(DEFAULT_CACHE)])

    print("Starting the complete Person 2 experiment.")
    print("Results will be written to:", output)
    subprocess.run(command, check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
