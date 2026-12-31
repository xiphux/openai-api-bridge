"""The dependency audit's script, and the workflow that runs it.

CI fails a change only for vulnerabilities it adds over a baseline commit, so
what counts as added (scripts/audit_new_advisories.py) and how the workflow
hands it the baseline are the whole of the gate here; xiphux/workflows finds
the baseline, and tests that. An earlier version read a pip-audit report of
the wrong shape as clean, which let a vulnerability through, and is pinned
below.

The script runs for real against throwaway repositories, with a fake `uv` and
`uvx` first on PATH: `uv export` writes the requirements.txt committed in
whichever tree it runs in (empty if there is none), and `uvx pip-audit` writes
that tree's audit-report.json and exits as pip-audit would -- so the
baseline's worktree reports its own. Both log their arguments.

Every child process gets an environment with no GITHUB_*, GIT_* or AUDIT_*
variables and no global git config, so neither a CI runner nor a developer's
shell (or a git hook's GIT_DIR) can change what these find.
"""

from __future__ import annotations

import json
import os
import re
import stat
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "scripts" / "audit_new_advisories.py"
WORKFLOWS = ROOT / ".github" / "workflows"

FAKES = {
    # uv export ... -o <file>: this tree's requirements.txt, if it has one.
    "uv": "\n".join(
        [
            'echo "uv $*" >> "${FAKE_LOG:-/dev/null}"',
            'for a; do [ "$prev" = -o ] && out=$a; prev=$a; done',
            'if [ -f requirements.txt ]; then cp requirements.txt "$out"; else : > "$out"; fi',
        ]
    ),
    # uvx pip-audit ... --output <file>: this tree's report, exit 1 if it
    # holds a vulnerability; FAKE_RC overrides the exit status.
    "uvx": "\n".join(
        [
            'echo "uvx $*" >> "${FAKE_LOG:-/dev/null}"',
            'for a; do [ "$prev" = --output ] && out=$a; [ "$prev" = -r ] && req=$a; prev=$a; done',
            '[ -n "${FAKE_REQS:-}" ] && { cat "$req"; echo "--- end of pass"; } >> "$FAKE_REQS"',
            'cp audit-report.json "$out"',
            'if [ -n "${FAKE_RC:-}" ]; then exit "$FAKE_RC"; fi',
            "grep -q '\"id\"' audit-report.json && exit 1",
            "exit 0",
        ]
    ),
}


def clean_env(fake_bin: Path, **extra: str) -> dict[str, str]:
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("GITHUB_", "GIT_", "AUDIT_"))
    }
    return {
        **environment,
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
        **extra,
    }


@pytest.fixture(scope="module")
def fake_bin(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("bin")
    for name, body in FAKES.items():
        path = directory / name
        path.write_text(f"#!/usr/bin/env bash\n{body}\n")
        path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return directory


def report(
    *vulns: str, packages: tuple[str, ...] = ("pkg",), skipped: str | None = None
) -> dict[str, Any]:
    """A pip-audit report: each of `packages` -- `name`, at 1.0, or
    `name==version` -- with each of `vulns`."""
    dependencies: list[dict[str, Any]] = [
        {
            "name": package.split("==")[0],
            "version": package.split("==")[1] if "==" in package else "1.0",
            "vulns": [
                {"id": v, "fix_versions": ["2.0"], "description": f"{v} desc"} for v in vulns
            ],
        }
        for package in packages
    ]
    if skipped:
        dependencies.append({"name": skipped, "skip_reason": "not on PyPI"})
    return {"dependencies": dependencies}


class Repo:
    def __init__(self, path: Path, fake_bin: Path, *, init: bool = True) -> None:
        self.path = path
        self.env = clean_env(fake_bin)
        if init:
            self.git("init", "-q", "-b", "main")
            self.git("config", "user.email", "test@example.com")
            self.git("config", "user.name", "test")
            self.git("config", "commit.gpgsign", "false")

    def git(self, *args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=self.path, env=self.env, check=True, text=True, capture_output=True
        ).stdout.strip()

    def commit(self, content: dict[str, Any], message: str, requirements: str | None = None) -> str:
        (self.path / "audit-report.json").write_text(json.dumps(content))
        (self.path / "uv.lock").write_text(f"# {message}\n")
        if requirements is not None:
            (self.path / "requirements.txt").write_text(requirements)
        self.git("add", "-A")
        self.git("commit", "-q", "-m", message)
        return self.git("rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path: Path, fake_bin: Path) -> Repo:
    (tmp_path / "repo").mkdir()
    return Repo(tmp_path / "repo", fake_bin)


def run_audit(repo: Repo, fake_bin: Path, *args: str, **env: str) -> tuple[int, str]:
    result = subprocess.run(
        ["python3", str(AUDIT), *args],
        cwd=repo.path,
        env=clean_env(fake_bin, PIP_AUDIT="pip-audit@test", **env),
        text=True,
        capture_output=True,
        check=False,
    )
    return result.returncode, result.stdout + result.stderr


class TestAudit:
    def test_fails_on_a_vulnerability_the_change_adds(self, repo: Repo, fake_bin: Path) -> None:
        repo.commit(report(), "base")
        repo.commit(report("PYSEC-new"), "adds one")
        status, out = run_audit(repo, fake_bin)
        assert status == 1
        assert "::error title=New advisory::PYSEC-new" in out

    def test_only_warns_on_one_the_baseline_had(self, repo: Repo, fake_bin: Path) -> None:
        repo.commit(report("PYSEC-old"), "base")
        repo.commit(report("PYSEC-old"), "unrelated")
        status, out = run_audit(repo, fake_bin)
        assert status == 0
        assert "::warning title=Existing advisory::PYSEC-old" in out

    def test_counts_one_as_new_once_it_reaches_another_package(
        self, repo: Repo, fake_bin: Path
    ) -> None:
        repo.commit(report("GHSA-shared", packages=("one",)), "base")
        repo.commit(report("GHSA-shared", packages=("one", "two")), "reaches a second package")
        status, out = run_audit(repo, fake_bin)
        assert status == 1
        assert "::error title=New advisory::GHSA-shared two 1.0" in out
        assert "::warning title=Existing advisory::GHSA-shared one 1.0" in out

    def test_compares_against_audit_base_when_set(self, repo: Repo, fake_bin: Path) -> None:
        green = repo.commit(report(), "green")
        repo.commit(report("PYSEC-early"), "adds one")
        repo.commit(report("PYSEC-early"), "unrelated tip")
        assert run_audit(repo, fake_bin)[0] == 0  # Against the parent it only warns.
        status, out = run_audit(repo, fake_bin, AUDIT_BASE=green)
        assert status == 1
        assert "::error title=New advisory::PYSEC-early" in out

    def test_counts_everything_as_new_without_a_baseline(self, repo: Repo, fake_bin: Path) -> None:
        repo.commit(report("PYSEC-old"), "base")
        repo.commit(report("PYSEC-old"), "tip")
        status, out = run_audit(repo, fake_bin, AUDIT_BASE="")
        assert status == 1
        assert "::error title=New advisory::PYSEC-old" in out

    def test_refuses_to_fall_back_to_the_parent_in_ci(self, repo: Repo, fake_bin: Path) -> None:
        repo.commit(report(), "base")
        repo.commit(report(), "tip")
        status, out = run_audit(repo, fake_bin, GITHUB_ACTIONS="true")
        assert status == 1
        assert "::error title=Audit failed::AUDIT_BASE is not set" in out

    def test_warns_about_dependencies_it_could_not_audit(self, repo: Repo, fake_bin: Path) -> None:
        repo.commit(report(), "base")
        repo.commit(report(skipped="private-pkg"), "tip")
        status, out = run_audit(repo, fake_bin)
        assert status == 0
        assert "::warning title=Not audited::private-pkg: not on PyPI" in out

    def test_audits_the_exported_lock_hash_pinned_and_unresolved(
        self, repo: Repo, fake_bin: Path, tmp_path: Path
    ) -> None:
        repo.commit(report(), "base")
        repo.commit(report(), "tip")
        log = tmp_path / "calls.log"
        assert run_audit(repo, fake_bin, "--ignore-vuln", "X", FAKE_LOG=str(log))[0] == 0
        calls = log.read_text().splitlines()
        exports = [c for c in calls if c.startswith("uv ")]
        audits = [c for c in calls if c.startswith("uvx ")]
        assert len(exports) == len(audits) == 2  # HEAD's and the baseline's.
        for export in exports:
            assert export.startswith("uv export --frozen --no-dev --no-emit-project ")
        for audit in audits:
            assert audit.startswith("uvx pip-audit@test -r ")
            assert "--require-hashes --disable-pip" in audit
            # The caller's arguments first, so the report's format and place,
            # last, win.
            assert re.search(r"--ignore-vuln X --format json --output \S+$", audit), audit

    def test_fails_closed_on_a_report_that_leaves_out_a_requirement(
        self, repo: Repo, fake_bin: Path
    ) -> None:
        requirements = (
            "pkg==1.0 \\\n    --hash=sha256:aa\n"
            "Left_Out==2.0 \\\n    --hash=sha256:bb\n"
            "colorama==0.4.6 ; sys_platform == 'win32' \\\n    --hash=sha256:cc\n"
        )
        repo.commit(report(), "base", requirements)
        repo.commit(report(), "tip")
        status, out = run_audit(repo, fake_bin)
        assert status == 1
        # Markers are stripped, so the win32-only one must be audited too.
        assert "leaves out 2 exported requirement(s): colorama==0.4.6, left-out==2.0" in out

    def test_audits_every_locked_package_whatever_its_marker(
        self, repo: Repo, fake_bin: Path, tmp_path: Path
    ) -> None:
        # pip-audit drops a requirement whose marker is false where it runs:
        # on the runner's Python and architecture, not the image's.
        requirements = (
            "pkg==1.0 ; python_full_version >= '3.13' \\\n    --hash=sha256:aa\n"
            "other==2.0 ; platform_machine == 'aarch64'\n"
        )
        repo.commit(report(packages=("pkg", "other==2.0")), "base", requirements)
        repo.commit(report(packages=("pkg", "other==2.0")), "tip")
        seen = tmp_path / "requirements.txt"
        assert run_audit(repo, fake_bin, FAKE_REQS=str(seen))[0] == 0
        head = seen.read_text().split("--- end of pass\n")[0]
        assert head == "pkg==1.0 \\\n    --hash=sha256:aa\nother==2.0\n"

    def test_audits_a_package_locked_at_two_versions_in_separate_passes(
        self, repo: Repo, fake_bin: Path, tmp_path: Path
    ) -> None:
        # uv locks a package twice when the lock forks by Python version; with
        # the markers gone, pip-audit refuses a file that names it twice.
        requirements = (
            "urllib3==1.26.0 ; python_full_version < '3.13' \\\n    --hash=sha256:aa\n"
            "urllib3==2.6.3 ; python_full_version >= '3.13' \\\n    --hash=sha256:bb\n"
            "pkg==1.0\n"
        )
        both = report(packages=("urllib3==1.26.0", "urllib3==2.6.3", "pkg"))
        repo.commit(both, "base", requirements)
        repo.commit(both, "tip")
        seen = tmp_path / "requirements.txt"
        assert run_audit(repo, fake_bin, FAKE_REQS=str(seen))[0] == 0
        first, second = seen.read_text().split("--- end of pass\n")[:2]
        assert first == "urllib3==1.26.0 \\\n    --hash=sha256:aa\npkg==1.0\n"
        assert second == "urllib3==2.6.3 \\\n    --hash=sha256:bb\n"

    def test_requires_each_version_of_a_package_to_be_covered(
        self, repo: Repo, fake_bin: Path
    ) -> None:
        requirements = "urllib3==1.26.0 ; python_full_version < '3.13'\nurllib3==2.6.3\n"
        one = report(packages=("urllib3==2.6.3",))
        repo.commit(one, "base", requirements)
        repo.commit(one, "tip")
        status, out = run_audit(repo, fake_bin)
        assert status == 1
        assert "leaves out 1 exported requirement(s): urllib3==1.26.0" in out

    def test_counts_a_requirement_pinned_by_url(self, repo: Repo, fake_bin: Path) -> None:
        # pip-audit cannot audit one, but has to say so: left out, it fails.
        requirements = "pkg @ https://example.test/pkg-1.0.tar.gz ; sys_platform == 'win32'\n"
        repo.commit(report(packages=()), "base", requirements)
        repo.commit(report(packages=()), "tip")
        status, out = run_audit(repo, fake_bin)
        assert status == 1
        assert "leaves out 1 exported requirement(s): pkg" in out
        repo.commit(report(packages=(), skipped="pkg"), "now reported as skipped")
        status, out = run_audit(repo, fake_bin, AUDIT_BASE="")
        assert status == 0, out
        assert "::warning title=Not audited::pkg: not on PyPI" in out

    def test_fails_closed_on_a_requirement_it_cannot_read(self, repo: Repo, fake_bin: Path) -> None:
        repo.commit(report(), "base", "@@ not a requirement\n")
        repo.commit(report(), "tip")
        status, out = run_audit(repo, fake_bin)
        assert status == 1
        assert "cannot read the exported requirement '@@ not a requirement'" in out

    def test_escapes_what_it_prints_into_workflow_commands(
        self, repo: Repo, fake_bin: Path
    ) -> None:
        repo.commit(report(), "base")
        repo.commit(report("PYSEC-100%\r\n::error::forged"), "adds one")
        status, out = run_audit(repo, fake_bin)
        assert status == 1
        assert "::error title=New advisory::PYSEC-100%25%0D%0A::error::forged" in out

    def test_covers_a_package_pip_audit_skipped_without_a_version(
        self, repo: Repo, fake_bin: Path
    ) -> None:
        # One not on PyPI -- a private index -- is reported skipped, with no
        # version: its name alone has to cover it, or it fails for good.
        requirements = "private-pkg==1.0 \\\n    --hash=sha256:aa\n"
        repo.commit(report(packages=(), skipped="private-pkg"), "base", requirements)
        repo.commit(report(packages=(), skipped="private-pkg"), "tip")
        status, out = run_audit(repo, fake_bin)
        assert status == 0, out
        assert "::warning title=Not audited::private-pkg: not on PyPI" in out

    def test_reports_an_editable_member_as_not_audited(self, repo: Repo, fake_bin: Path) -> None:
        requirements = "-e ./member\npkg==1.0\n"
        repo.commit(report(), "base", requirements)
        repo.commit(report(), "tip")
        status, out = run_audit(repo, fake_bin)
        assert status == 0, out
        assert "::warning title=Not audited::-e ./member: an editable local package" in out

    def test_reads_pins_with_extras_and_arbitrary_equality(
        self, repo: Repo, fake_bin: Path
    ) -> None:
        requirements = "pkg[extra]==1.0\nother===2.0.post1\n"
        both = report(packages=("pkg", "other==2.0.post1"))
        repo.commit(both, "base", requirements)
        repo.commit(both, "tip")
        status, out = run_audit(repo, fake_bin)
        assert status == 0, out

    def test_accepts_a_report_that_covers_every_requirement(
        self, repo: Repo, fake_bin: Path
    ) -> None:
        requirements = "pkg==1.0 \\\n    --hash=sha256:aa\nother==2.0\n"
        repo.commit(report(packages=("pkg", "other==2.0")), "base", requirements)
        repo.commit(report(packages=("pkg", "other==2.0")), "tip")
        assert run_audit(repo, fake_bin)[0] == 0

    @pytest.mark.parametrize(
        "content",
        [{}, {"deps": []}, {"dependencies": {}}, {"dependencies": [{"name": "x", "version": "1"}]}],
        ids=["empty", "renamed key", "not a list", "entry without vulns"],
    )
    def test_fails_closed_on_a_report_of_the_wrong_shape(
        self, repo: Repo, fake_bin: Path, content: dict[str, Any]
    ) -> None:
        repo.commit(content, "base")
        repo.commit(content, "tip")
        status, out = run_audit(repo, fake_bin, FAKE_RC="0")
        assert status == 1
        assert "::error title=Audit failed::" in out

    def test_fails_closed_when_the_exit_status_disagrees(self, repo: Repo, fake_bin: Path) -> None:
        repo.commit(report(), "base")
        repo.commit(report(), "tip")
        # pip-audit said it found something; the report says nothing: unread.
        for rc in ("1", "2"):
            status, out = run_audit(repo, fake_bin, FAKE_RC=rc)
            assert status == 1
            assert f"pip-audit exited {rc}" in out

    @pytest.mark.parametrize(
        "flag", ["--format", "--format=markdown", "-f", "--output=x", "-o", "--dry-run", "-d"]
    )
    def test_refuses_flags_that_would_move_reshape_or_empty_the_report(
        self, repo: Repo, fake_bin: Path, flag: str
    ) -> None:
        repo.commit(report(), "base")
        repo.commit(report(), "tip")
        status, out = run_audit(repo, fake_bin, flag)
        assert status == 1
        assert f"refusing {flag}" in out

    def test_fails_closed_on_a_baseline_it_cannot_find(self, repo: Repo, fake_bin: Path) -> None:
        repo.commit(report(), "base")
        repo.commit(report(), "tip")
        status, out = run_audit(repo, fake_bin, AUDIT_BASE="deadbeef")
        assert status == 1
        assert "::error title=Audit failed::" in out


class TestWiring:
    """What the workflow has to keep for the audit to mean anything.

    The audit fails without a baseline, and xiphux/workflows tests how one is
    found. What would let changes through unaudited is skipping the audit, or
    letting it fail softly. Unlike the other checks, it does not skip when
    `gate` finds that the content already passed: advisories are published
    while content stands still.
    """

    job: dict[str, Any] = yaml.safe_load((WORKFLOWS / "ci.yml").read_text())["jobs"]["checks"]
    steps: list[dict[str, Any]] = job["steps"]
    baseline = next(step for step in steps if step.get("id") == "audit-baseline")
    audit = next(step for step in steps if step.get("name") == "pip-audit")

    def test_reports_under_the_name_branch_protection_requires(self) -> None:
        # Branch protection requires the audit by this name for a red audit to
        # block a merge, and a rename has to be matched there: a required check
        # that is never reported blocks every merge until it is.
        assert self.job["name"] == "Checks"

    def test_never_skips_and_never_fails_quietly(self) -> None:
        for key in ("if", "needs", "continue-on-error"):
            assert key not in self.job, key
        for step in (self.baseline, self.audit):
            assert "if" not in step, step["name"]
            assert "continue-on-error" not in step, step["name"]

    def test_hands_the_audit_the_baseline_and_runs_it_as_written(self) -> None:
        assert self.baseline["uses"].startswith("xiphux/workflows/audit-baseline@")
        assert self.steps.index(self.baseline) < self.steps.index(self.audit)
        assert self.audit["env"]["AUDIT_BASE"] == "${{ steps.audit-baseline.outputs.sha }}"
        assert self.audit["run"].strip() == "python3 scripts/audit_new_advisories.py"
