"""The tests run on the Python that the image ships."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_the_image_runs_the_python_the_tests_do() -> None:
    version = (ROOT / ".python-version").read_text().strip()
    images = re.findall(r"^FROM python:(\S+?)-alpine", (ROOT / "Dockerfile").read_text(), re.M)
    assert images == [version, version]
