"""scripts/check_tests_ran.py names the test files a pytest report lacks."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from check_tests_ran import missing

REPORT = """<testsuites><testsuite>
<testcase classname="tests.test_one" name="test_a"/>
<testcase classname="tests.test_two.TestIt" name="test_b"/>
</testsuite></testsuites>"""


def test_names_each_file_without_a_test_in_the_report(tmp_path: Path) -> None:
    (tmp_path / "tests" / "deep").mkdir(parents=True)
    # test_on is a prefix of a file that ran, and did not run itself.
    for name in ("test_one", "test_two", "test_on", "deep/test_one", "conftest"):
        (tmp_path / "tests" / f"{name}.py").touch()
    report = tmp_path / "report.xml"
    report.write_text(REPORT)
    assert missing(report, tmp_path) == ["tests/deep/test_one.py", "tests/test_on.py"]
