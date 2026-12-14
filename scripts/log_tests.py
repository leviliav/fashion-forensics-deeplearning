"""Run pytest and append the real results to reports/test_log.csv.

Run from the repo root:  python scripts/log_tests.py
"""
import csv
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

LOG = Path("reports/test_log.csv")
FIELDS = ["date", "commit", "run_by", "level", "test", "result"]


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()


def main():
    if git("status", "--porcelain", "--untracked-files=no"):
        sys.exit("Commit your changes first, so the logged commit matches the tested code.")
    commit, who = git("rev-parse", "--short", "HEAD"), git("config", "user.name")
    now = datetime.now().isoformat(timespec="minutes")

    with tempfile.TemporaryDirectory() as tmp:
        report = Path(tmp) / "junit.xml"
        code = subprocess.run([sys.executable, "-m", "pytest", f"--junitxml={report}"]).returncode
        cases = list(ET.parse(report).iter("testcase"))

    LOG.parent.mkdir(exist_ok=True)
    new = not LOG.exists()
    with LOG.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, FIELDS)
        if new:
            writer.writeheader()
        for case in cases:
            tags = {child.tag for child in case}
            result = ("fail" if tags & {"failure", "error"}
                      else "skipped" if "skipped" in tags else "pass")
            writer.writerow({
                "date": now, "commit": commit, "run_by": who, "level": "unit",
                "test": f"{case.get('classname')}::{case.get('name')}", "result": result,
            })
    print(f"Logged {len(cases)} results to {LOG}")
    sys.exit(code)


if __name__ == "__main__":
    main()
