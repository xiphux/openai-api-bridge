"""The CI gate cannot report a pass it did not earn.

On `main` and on release tags, ci.yml's check jobs may skip: `gate` asks the
shared `earlier-pass` action whether the same files already passed, in an
earlier run of this commit or of the pull request it merged. So `gate` is the
only thing standing between a commit and an image nothing verified, beyond
docker.yml's own smoke test of it -- `build-and-push` runs behind
`needs: tests`, and nothing else re-checks.

Two properties keep that honest, and both are asserted here rather than left
to the comments.

First, nothing but `gate` decides to skip: every check job's condition defers
to it and says nothing of its own about refs, events or paths.

Second, a red check must stop the publish. `needs: tests` does that -- any job
in the called workflow going red fails it, including one nobody remembered to
wire up. But a workflow is not failed by a job that SKIPS, nor by one that
goes red under `continue-on-error`, so a check of either shape would sail
straight past that guarantee.
"""

from pathlib import Path
from typing import Any

import pytest
import yaml

WORKFLOWS = Path(__file__).resolve().parents[1] / ".github" / "workflows"

# The one condition a check job may carry: skip iff the gate reported a pass.
GATE_SKIP = "${{ !cancelled() && needs.gate.outputs.passed != 'true' }}"


def load(name: str) -> dict[str, Any]:
    jobs: dict[str, Any] = yaml.safe_load((WORKFLOWS / name).read_text())["jobs"]
    return jobs


CI_JOBS = load("ci.yml")
# The one exception runs the other way: the `checks` job, which carries the
# dependency audit, never skips, because an audit's answer changes while the
# content stands still. It carries no condition at all, and that is pinned too
# (see ci.yml).
NEVER_SKIPS = ["checks"]
CHECKS = [name for name in CI_JOBS if name != "gate" and name not in NEVER_SKIPS]
GATE = CI_JOBS["gate"]
EARLIER = next(s for s in GATE["steps"] if s.get("id") == "earlier")


def test_has_check_jobs_to_guard() -> None:
    # Without this the suite passes vacuously if the jobs are renamed or the
    # `jobs:` key changes shape -- green from a rule matching nothing.
    assert CHECKS


@pytest.mark.parametrize("name", NEVER_SKIPS)
def test_always_runs(name: str) -> None:
    assert "if" not in CI_JOBS[name]
    assert CI_JOBS[name].get("continue-on-error", False) is False


@pytest.mark.parametrize("name", CHECKS)
def test_check_cannot_pass_without_running(name: str) -> None:
    assert CI_JOBS[name].get("if") == GATE_SKIP
    assert CI_JOBS[name].get("continue-on-error", False) is False


@pytest.mark.parametrize("name", CHECKS)
def test_no_step_fails_quietly(name: str) -> None:
    # The job-level key is the obvious way to report an unearned pass; a
    # step-level one is the easy way, and leaves the job green over a red
    # check. `gate` is the one legitimate use here, and is outside CHECKS.
    offenders = [
        step.get("name") or step.get("uses") or f"step {i}"
        for i, step in enumerate(CI_JOBS[name].get("steps") or [])
        if step.get("continue-on-error")
    ]
    assert offenders == []


def test_gate_runs_on_main_and_tags_only() -> None:
    # Both refs matter and for different reasons: `main` is the merge case, a
    # tag is the release case. Dropping the tag clause would silently make
    # every publish pay for a full re-run of checks it already has.
    assert GATE["if"] == "github.ref == 'refs/heads/main' || startsWith(github.ref, 'refs/tags/')"


def test_gate_is_only_asked_about_pull_requests_to_main() -> None:
    # One to another branch is tested together with that branch, and nothing
    # records which one a run was for. YAML 1.1 reads the key `on` as True.
    triggers = yaml.safe_load((WORKFLOWS / "ci.yml").read_text())[True]
    assert triggers["pull_request"] == {"branches": ["main"]}


def test_gate_looks_at_both_workflows_that_run_the_checks() -> None:
    # ci.yml has no run of its own on main or a tag: docker.yml calls it, and a
    # called workflow runs inside the caller's run. So a pull request's run is
    # ci.yml's and main's is docker.yml's, and leaving either out would make
    # the merge or the release pay for every check, with nothing red.
    assert EARLIER["uses"].startswith("xiphux/workflows/earlier-pass@")
    assert EARLIER["with"] == {"workflows": "ci.yml docker.yml"}


def test_gate_output_has_one_source() -> None:
    # Never a literal, and never a fallback whose default is "passed".
    assert GATE["outputs"] == {"passed": "${{ steps.earlier.outputs.passed }}"}


def test_checks_still_run_when_the_gate_breaks() -> None:
    assert GATE.get("continue-on-error") is True


def test_gate_is_granted_the_scope_its_lookups_need() -> None:
    # The one failure here that is invisible rather than loud: without
    # `actions: read` the lookups fail, nothing counts as passed, and every
    # merge and every tag quietly pays full price with nothing red.
    assert GATE["permissions"]["actions"] == "read"


def test_publish_is_gated_on_checks_concluding_success() -> None:
    # Deliberately bare. A called workflow whose jobs ALL skip concludes
    # `skipped`, not success, so skipping the publish is the correct response
    # to the checks having verified nothing -- adding `!cancelled()` or
    # `always()` here would push an image whose checks went red.
    #
    # That cannot arise while `gate` runs on main and tags: it is itself a job
    # that concluded, so the called workflow resolves to success rather than
    # skipped even when every check skips.
    docker = load("docker.yml")
    assert docker["build-and-push"]["needs"] == "tests"
    assert "if" not in docker["build-and-push"]


def test_caller_grants_the_scope_the_gate_declares() -> None:
    # A called workflow is CAPPED by the calling job, and declaring a
    # permission the caller withholds is a hard validation error that rejects
    # the whole file before any job runs -- not a quiet downgrade. Both halves
    # must agree, and only this asserts the caller's half.
    assert load("docker.yml")["tests"]["permissions"]["actions"] == "read"


class TestTagCheckBeforePush:
    """The tag check in docker.yml is the only thing standing between a bad tag
    and GHCR, and it is the one guard `gate` can never cover: gate takes the
    pass of the same commit, which can be tagged anything.

    foundry pins its equivalent hand edit with a test. These assertions are the
    same idea -- that the step still exists in the job that pushes, and still
    runs before anything reaches the registry.
    """

    def _find(self, action: str) -> tuple[int, dict[str, Any]]:
        jobs: dict[str, Any] = yaml.safe_load((WORKFLOWS / "docker.yml").read_text())["jobs"]
        steps: list[dict[str, Any]] = jobs["build-and-push"]["steps"]
        return next((i, s) for i, s in enumerate(steps) if action in (s.get("uses") or ""))

    def test_the_pushing_job_checks_the_tag(self) -> None:
        _, check = self._find("xiphux/workflows/changelog@")
        assert check["if"] == "startsWith(github.ref, 'refs/tags/v')"
        assert "continue-on-error" not in check
        assert check["with"] == {"manifests": "pyproject.toml", "tag": "${{ github.ref_name }}"}

    def test_the_check_runs_before_the_push_and_the_login(self) -> None:
        check, _ = self._find("xiphux/workflows/changelog@")
        assert check < self._find("docker/build-push-action")[0]
        assert check < self._find("docker/login-action")[0]


def test_every_test_file_is_proven_to_have_run() -> None:
    job = next(
        job
        for job in load("ci.yml").values()
        if any("pytest -v" in step.get("run", "") for step in job.get("steps", []))
    )
    runs = [step.get("run", "") for step in job["steps"]]
    pytest_step = next(i for i, run in enumerate(runs) if "pytest -v" in run)
    assert '--junitxml="$RUNNER_TEMP/tests.xml"' in runs[pytest_step]
    assert 'check_tests_ran.py "$RUNNER_TEMP/tests.xml"' in runs[pytest_step + 1]


def test_only_a_commit_on_main_is_released() -> None:
    jobs = load("docker.yml")
    steps: list[dict[str, Any]] = jobs["build-and-push"]["steps"]
    checkout, ancestry = steps[:2]
    # Without the whole history, origin/main is missing and nothing passes.
    assert checkout["with"]["fetch-depth"] == 0
    assert 'git merge-base --is-ancestor "$GITHUB_SHA" origin/main' in ancestry["run"]
    assert ancestry["if"] == "startsWith(github.ref, 'refs/tags/v')"
    assert "continue-on-error" not in ancestry


def test_a_publish_that_has_started_is_never_cancelled() -> None:
    concurrency = yaml.safe_load((WORKFLOWS / "docker.yml").read_text())["concurrency"]
    assert concurrency == {"group": "docker-${{ github.ref }}", "cancel-in-progress": False}


def test_the_image_is_tagged_only_once_it_has_been_tested() -> None:
    """A tag is what people pull, so none may point at an untested image."""
    jobs: dict[str, Any] = yaml.safe_load((WORKFLOWS / "docker.yml").read_text())["jobs"]
    steps: list[dict[str, Any]] = jobs["build-and-push"]["steps"]

    def index(key: str, text: str) -> int:
        return next(i for i, s in enumerate(steps) if text in (s.get(key) or ""))

    push = index("uses", "build-push-action")
    assert "tags" not in steps[push]["with"]
    assert "push-by-digest=true" in steps[push]["with"]["outputs"]
    assert push < index("run", "image-smoke/run.sh") < index("run", "imagetools create")
