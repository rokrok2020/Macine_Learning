"""Build Group_61.zip for the Part B submission (see the appendix of the assignment).

    python make_submission.py --report "path/to/report.pdf"

Takes only files tracked by git, so local leftovers (test/, predictions.csv, .venv)
never get in. Then checks the zip against the submission table.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import zipfile
from pathlib import Path

GROUP = 61
BASE_DIR = Path(__file__).resolve().parent
ZIP_PATH = BASE_DIR / f"Group_{GROUP}.zip"
REPORT_NAME = f"report_group_{GROUP}.pdf"

# Tracked files that are not part of the submission
EXCLUDE_PREFIXES = ("report_drafts/", "hourly_experiment/")  # working drafts; the notebook re-creates the figures folder itself
EXCLUDE_FILES = {
    ".gitignore",
    "make_submission.py",
    "data/raw_json_bundle.zip",  # Part A copy of data/raw, which is included as files
}

# Must be in the zip (the submission table), relative to its root
REQUIRED = [
    REPORT_NAME,
    "final_dataset.csv",
    "model_training.ipynb",
    "predict.py",
    "models/model_evening.joblib",
    "models/model.joblib",
    "models/city_medians.csv",
    "requirements.txt",
    "README.md",
    # imported by predict.py / the notebook
    "data_collection.py",
    "sensing.py",
    "features.py",
    "ensemble.py",
    "training_common.py",
]
FORBIDDEN_PREFIXES = (".venv/", "venv/", "test/", "predictions")


def tracked_files() -> list[str]:
    out = subprocess.run(["git", "ls-files"], cwd=BASE_DIR, capture_output=True, text=True, check=True)
    files = []
    for name in out.stdout.splitlines():
        if name in EXCLUDE_FILES or name.startswith(EXCLUDE_PREFIXES):
            continue
        files.append(name)
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description=f"Build Group_{GROUP}.zip")
    parser.add_argument("--report", required=True, help="the final report PDF (saved in the zip as " + REPORT_NAME + ")")
    args = parser.parse_args()

    report = Path(args.report)
    if not report.is_file():
        sys.exit(f"Report not found: {report}")

    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=BASE_DIR,
                           capture_output=True, text=True, check=True).stdout.strip()
    if dirty:
        print("WARNING: uncommitted changes; the zip takes the files as they are on disk:\n" + dirty)

    files = tracked_files()
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in files:
            zf.write(BASE_DIR / name, name)
        # The submission table lists final_dataset.csv as a file of its own
        zf.write(BASE_DIR / "data/processed/final_dataset.csv", "final_dataset.csv")
        zf.write(report, REPORT_NAME)

    with zipfile.ZipFile(ZIP_PATH) as zf:
        names = zf.namelist()
    missing = [n for n in REQUIRED if n not in names]
    forbidden = [n for n in names if n.startswith(FORBIDDEN_PREFIXES)]
    size_mb = ZIP_PATH.stat().st_size / 1e6
    print(f"Wrote {ZIP_PATH.name}: {len(names)} files, {size_mb:.1f} MB")
    if missing or forbidden:
        sys.exit(f"PROBLEM - missing: {missing}, should not be there: {forbidden}")
    print("All required files present; no .venv, test/ or predictions.")


if __name__ == "__main__":
    main()
