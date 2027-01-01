#!/usr/bin/env python3
"""Fails unless pytest ran something from every test file on disk.

    python3 scripts/check_tests_ran.py <junit report>

Renovate merges pytest updates on a green run, and a run that finds fewer
files is green too.
"""

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def missing(report: Path, root: Path) -> list[str]:
    """The test files with no test in the report."""
    # A test in a class has the class's name after the module's.
    ran = {f"{case.get('classname')}." for case in ET.parse(report).iter("testcase")}
    return [
        str(path)
        for path in sorted(file.relative_to(root) for file in root.glob("tests/**/test_*.py"))
        if not any(name.startswith(f"{'.'.join(path.with_suffix('').parts)}.") for name in ran)
    ]


if __name__ == "__main__":
    if unseen := missing(Path(sys.argv[1]), ROOT):
        sys.exit("No test ran from:\n" + "\n".join(f"  {path}" for path in unseen))
    print("Every test file ran.")
