"""The commit-subject grouping that a changelog entry is condensed from by hand.

It is worth pinning. A miscategorised or dropped commit is invisible —
nothing else reports it — and a draft that quietly omits a feature is a
changelog entry that quietly omits it too.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import draft_changelog
from draft_changelog import OTHER, classify, render_draft


@pytest.mark.parametrize(
    ("subject", "heading", "text"),
    [
        ("feat(fal): add video", "🚀 Features", "**fal**: add video"),
        ("fix: stop a crash", "🐛 Bug fixes", "stop a crash"),
        ("perf(eviction): bound the scan", "⚡ Performance", "**eviction**: bound the scan"),
        ("docs: say why", "📝 Documentation", "say why"),
        ("test(comfyui): cover it", "🧪 Tests", "**comfyui**: cover it"),
        ("refactor: split it", "🏗️ Internals", "split it"),
        ("types: annotate", "🏗️ Internals", "annotate"),
        ("ci: pin actions", "⚙️ CI & build", "pin actions"),
        ("deps: raise the floor", "📦 Dependencies", "raise the floor"),
        # Dependabot commits every ecosystem as `ci:`; they belong with deps.
        (
            "ci: bump httpx2 from 2.10.0 to 2.12.0",
            "📦 Dependencies",
            "bump httpx2 from 2.10.0 to 2.12.0",
        ),
        # An unknown type, and the older unprefixed style, keep their subject.
        ("wibble: something", OTHER, "wibble: something"),
        ("Add docker image CI", OTHER, "Add docker image CI"),
        ("WIP", OTHER, "WIP"),
    ],
)
def test_classify(subject: str, heading: str, text: str) -> None:
    assert classify(subject) == (heading, text)


def test_a_breaking_change_is_marked() -> None:
    heading, text = classify("feat(api)!: drop the legacy field")
    assert heading == "🚀 Features"
    assert text.startswith("**Breaking** — ")


def test_draft_groups_in_section_order_and_keeps_every_commit() -> None:
    commits = [
        "Version 0.6.0",  # dropped: the tag says this
        "ci: pin actions",
        "feat: one",
        "Older style commit",
        "fix: two",
        "feat(scope): three",
    ]
    body = render_draft("v0.6.0", "v0.5.1", commits)

    assert body.index("🚀 Features") < body.index("🐛 Bug fixes") < body.index("⚙️ CI & build")
    assert body.index("⚙️ CI & build") < body.index(OTHER)
    assert "* one" in body and "* **scope**: three" in body
    assert "* two" in body
    assert "* Older style commit" in body
    assert "Version 0.6.0" not in body
    # No empty headings for sections nothing landed in.
    assert "📝 Documentation" not in body


def test_draft_names_the_range_it_covers() -> None:
    body = render_draft("v0.6.0", "v0.5.1", ["feat: one"])
    assert "v0.5.1..v0.6.0" in body


def test_draft_names_the_tag_alone_for_a_first_release() -> None:
    body = render_draft("v0.1.0", None, ["Initial commit"])
    assert "DRAFT for v0.1.0." in body


def test_draft_is_marked_as_something_to_condense_by_hand() -> None:
    """The draft is scaffolding. Published verbatim it would reintroduce
    exactly the noise the changelog exists to keep out, so the instruction
    travels with the output rather than living only in CLAUDE.md."""
    body = render_draft("v0.6.0", "v0.5.1", ["feat: one"])
    assert body.startswith("<!-- DRAFT")
    assert "condense" in body.lower()
    assert "same unreleased version" in body


def test_draft_says_so_when_a_range_carries_nothing() -> None:
    """A retag with no new commits still needs output; an empty one reads as
    a generation failure."""
    body = render_draft("v0.6.1", "v0.6.0", ["Version 0.6.1"])
    assert "No commits found for this range." in body


class TestCommand:
    """Run against a repository of its own, since CI's checkout has no tags."""

    @pytest.fixture(autouse=True)
    def repository(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(draft_changelog, "ROOT", tmp_path)
        monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
        for role in ("AUTHOR", "COMMITTER"):
            monkeypatch.setenv(f"GIT_{role}_NAME", "t")
            monkeypatch.setenv(f"GIT_{role}_EMAIL", "t@example.com")
        draft_changelog.git("init", "-q")
        for subject, tag in (("feat: one", "v0.1.0"), ("feat: two", "v0.2.0"), ("fix: three", "")):
            draft_changelog.git("commit", "-q", "--allow-empty", "-m", subject)
            if tag:
                draft_changelog.git("tag", tag)

    @pytest.mark.parametrize(
        ("args", "span", "entry"),
        [
            ([], "v0.2.0..HEAD", "three"),
            (["v0.2.0"], "v0.1.0..v0.2.0", "two"),
            (["v0.1.0"], "v0.1.0", "one"),
        ],
    )
    def test_covers_the_commits_since_the_release_before(
        self, args: list[str], span: str, entry: str, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert draft_changelog.main(args) == 0
        out = capsys.readouterr().out
        assert f"DRAFT for {span}. " in out
        assert [line for line in out.splitlines() if line.startswith("* ")] == [f"* {entry}"]

    def test_says_why_it_cannot_read_a_tag(self, capsys: pytest.CaptureFixture[str]) -> None:
        assert draft_changelog.main(["v9.9.9"]) == 1
        assert "v9.9.9" in capsys.readouterr().err
