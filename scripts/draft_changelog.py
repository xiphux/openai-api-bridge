"""Commits since the last release, grouped as a draft of a CHANGELOG.md entry.

    python scripts/draft_changelog.py            # what has not been released yet
    python scripts/draft_changelog.py v0.7.0     # what went into that release

Groups commit subjects by their conventional-commit prefix. It is scaffolding
for writing an entry by hand, never the entry, because commit subjects cannot
say what a release actually delivered. v0.5.0's grouping listed 17 separate
``fal``-scoped commits -- schema introspection, retry cooldowns, key rejection --
for what a user experienced as one thing: a new fal.ai backend. Commits within a
release also net out against each other, so a fix to a bug introduced two
commits earlier describes something no release ever carried.

Standard library only, so it runs with no ``uv sync``.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class GitError(RuntimeError):
    """A git command failed, carrying what git said about it."""


def git(*args: str) -> str:
    # In this repository, not whichever one the caller is standing in.
    result = subprocess.run(["git", *args], capture_output=True, text=True, cwd=ROOT)
    if result.returncode != 0:
        raise GitError(f"git {' '.join(args)}: {result.stderr.strip() or result.returncode}")
    return result.stdout.strip()


# Conventional-commit type → heading, in the order sections appear. Types not
# listed here fall into "Other changes" along with the older unprefixed
# commits, so nothing is dropped just because its subject doesn't parse.
SECTIONS: list[tuple[str, tuple[str, ...]]] = [
    ("🚀 Features", ("feat",)),
    ("🐛 Bug fixes", ("fix",)),
    ("⚡ Performance", ("perf",)),
    ("📝 Documentation", ("docs",)),
    ("🧪 Tests", ("test", "tests")),
    ("🏗️ Internals", ("refactor", "style", "types", "chore")),
    ("⚙️ CI & build", ("ci", "build")),
    ("📦 Dependencies", ("deps",)),
]
OTHER = "Other changes"

# "type(scope)!: subject"
_SUBJECT = re.compile(
    r"^(?P<type>[a-z]+)(?:\((?P<scope>[^)]*)\))?(?P<breaking>!)?:\s*(?P<rest>.+)$"
)
# Release chores ("Version 0.6.0"): the tag already says this.
_VERSION_BUMP = re.compile(r"^Version\s+\d+\.\d+", re.IGNORECASE)
# A Dependabot bump is filed under Dependencies whatever prefix it carries: it
# commits as `ci:` for every ecosystem, which would bury it under CI & build.
_BUMP = re.compile(r"^bump\s+\S+\s+from\s+\S+\s+to\s+\S+", re.IGNORECASE)


def previous_release(head: str) -> str | None:
    """The nearest version tag below ``head``, or None before the first one.

    A tag's own release is not below it, so its search starts at its parent.
    """
    start = head if head == "HEAD" else f"{head}^"
    try:
        return git("describe", "--tags", "--abbrev=0", "--match", "v[0-9]*", start)
    except GitError:
        return None


def subjects(previous: str | None, head: str) -> list[str]:
    """Commit subjects in ``head`` and not in ``previous``, newest first.

    Merge commits are left out: a dependency merge repeats the bump commit
    already listed, and says nothing the branch's own commits don't.
    """
    span = f"{previous}..{head}" if previous else head
    # --end-of-options: `head` is typed by hand, and `git log` takes
    # option-shaped operands (--output=<file> writes a file).
    log = git("log", "--no-merges", "--format=%s", "--end-of-options", span)
    return [subject for subject in log.splitlines() if subject]


def classify(subject: str) -> tuple[str, str]:
    """(section heading, text to show) for one commit subject."""
    match = _SUBJECT.match(subject)
    if not match:
        return OTHER, subject
    kind = match.group("type")
    rest = match.group("rest")
    scope = match.group("scope")
    text = f"**{scope}**: {rest}" if scope else rest
    if match.group("breaking"):
        text = f"**Breaking** — {text}"
    if _BUMP.match(rest):
        return "📦 Dependencies", text
    for heading, types in SECTIONS:
        if kind in types:
            return heading, text
    return OTHER, subject


def render_draft(head: str, previous: str | None, commits: list[str]) -> str:
    """A starting point for a hand-written changelog entry, not release notes."""
    grouped: dict[str, list[str]] = {}
    for subject in commits:
        if _VERSION_BUMP.match(subject):
            continue
        heading, text = classify(subject)
        grouped.setdefault(heading, []).append(text)

    span = f"{previous}..{head}" if previous else head
    lines = [
        f"<!-- DRAFT for {span}. Condense into CHANGELOG.md by hand: one entry per",
        "     user-visible outcome, nothing for work a user cannot perceive, and no",
        "     entry for a fix to a bug introduced in this same unreleased version. -->",
        "",
    ]
    for heading, _ in [*SECTIONS, (OTHER, ())]:
        entries = grouped.get(heading)
        if not entries:
            continue
        lines.append(f"### {heading}")
        lines.extend(f"* {e}" for e in entries)
        lines.append("")
    if not grouped:
        lines.append("No commits found for this range.")
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Draft a CHANGELOG.md entry from commits.")
    parser.add_argument(
        "tag", nargs="?", default="HEAD", help="a released tag, instead of what is unreleased"
    )
    head = parser.parse_args(argv).tag
    previous = previous_release(head)
    try:
        commits = subjects(previous, head)
    except GitError as e:
        print(str(e), file=sys.stderr)
        return 1
    sys.stdout.write(render_draft(head, previous, commits))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
