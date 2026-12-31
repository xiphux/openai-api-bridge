# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

An OpenAI-compatible HTTP gateway (FastAPI) that aggregates multiple generation
backends behind one endpoint. Clients speak standard OpenAI endpoints; the bridge
dispatches each request to the configured upstream, translating where the upstream
isn't OpenAI-compatible (ComfyUI, Venice, ImageRouter, OpenRouter image) and
passing through where it is (any OpenAI-compatible chat/embedding server).

The README is the authoritative reference for the API surface, provider matrix,
config layers, and deployment (Docker/systemd) — consult it before changing
public behavior.

## Commands

```bash
uv sync                      # install (creates .venv); add --frozen --no-dev for prod
uv run openai-api-bridge     # run the server (needs BRIDGE_API_KEY in env)

uv run pytest                # full suite
uv run pytest --cov          # with branch coverage + the floor CI enforces
uv run pytest -m live        # opt-in live tests against real backends (marker only; not yet wired)
uv run pytest tests/test_video_lifecycle.py::test_name   # single test
uv run ruff check .          # lint
uv run ruff format .         # format
uv run mypy src tests        # type-check (strict mode is on, tests/ included)
uv run deptry .              # unused/undeclared dependencies (CI gates on it)
uv run prek run --all-files         # gitleaks (staged) + file hygiene + ruff from uv.lock
tests/image-smoke/run.sh <image>    # boot-test a built runtime image, as CI does
```

The commit hooks run under prek (a Rust pre-commit); `uv run prek install`
once per clone (`--force` over an old pre-commit hook, or prek keeps it as
`pre-commit.legacy`, runs it, and every commit fails). prek runs the
`pre-commit-hooks` checks (whitespace, EOF, YAML/TOML, large files) as its own
Rust builtins, not the pinned Python ones.

Local dev run: `cp config.toml.example config.toml`, `cp .env.example .env` (set
`BRIDGE_API_KEY`), then `set -a && source .env && set +a && uv run openai-api-bridge`.

Python 3.12+. mypy is **strict** and ruff lint includes bugbear/simplify/pyupgrade —
new code must pass both clean.

## Architecture

Request flow: client → FastAPI router (`api/`) → `BackendDispatcher` → `Backend`
adapter (`backends/<name>/`) → upstream HTTP.

- **Model IDs are `{provider_id}/{model_slug}`.** `config.parse_model_id` splits
  them; the dispatcher maps `provider_id` → the `Backend` instance built for that
  `[[providers]]` block. A single backend *type* can be configured multiple times
  (e.g. two ComfyUI boxes) — each gets its own `id`.

- **`Backend` ABC (`backends/base.py`)** is one union of all capabilities
  (image/video generation+edit, chat, embeddings). Every method defaults to
  raising `UnsupportedOperation`; adapters override only what they support. This
  is deliberate — don't split it into per-capability protocols.

- **Adding a backend** = a new `*ProviderConfig` (discriminated-union member keyed
  on `backend` literal in `config.py`), a new `backends/<name>/` adapter+client,
  and a branch in `dispatcher._build_backend`. No router changes needed.

- **Two config layers (`config.py`):** infra/secrets via env (`BridgeSettings`,
  pydantic-settings, `BRIDGE_*` aliases) loaded once at startup; provider
  definitions via TOML (`ProvidersFile`). Secrets in TOML are stored as the
  *name* of an env var (any field ending in `_env`) and read from `os.environ`
  at point of use — never copied into pydantic state. Don't break this.

- **Lifespan resource graph (`main.py`)** builds and tears down in a fixed order
  (settings → providers → db → migrations → stores → dispatcher → scheduler →
  eviction). Single uvicorn worker only — SQLite + in-memory job state don't
  survive forking. The built graph is installed as one frozen `BridgeResources`
  (`resources.py`) and routes reach it via `resources(request)` — don't read
  `request.app.state` directly, that's an untyped cast the checker can't verify.

### Video jobs (the one async/stateful path)

Images/chat/embeddings are synchronous. Video is async to match OpenAI's Sora
lifecycle: `POST /v1/videos` returns `{id, status: "queued"}`; clients poll
`GET /v1/videos/{id}` and fetch `GET /v1/videos/{id}/content` once completed.

- `TaskScheduler` (`infra/tasks.py`) is a bounded asyncio pool — **not** FastAPI
  `BackgroundTasks` (those die on client disconnect; video must outlive the request).
  It keeps strong task refs (GC footgun) and indexes by name for `DELETE` cancel.
- `_videos_runner.run_video_job` drives queued→in_progress→completed/failed and
  persists every transition to the `video_jobs` table via `JobStore`.
- On startup, `JobStore.mark_stale_failed` fails any job left mid-flight by a
  restart (in-memory `input_reference` bytes are gone).

### File store & eviction

`FileStore` (`infra/filestore.py`) caches generated assets on disk
(`${FILES_DIR}/{id[:2]}/{id[2:4]}/{id}{ext}`) with SQLite metadata. Writes are
atomic (`.tmp` → `Path.replace`, row inserted after rename). Returned to clients
as bridge-internal `/v1/files/{id}/content` URLs. `EvictionLoop` (`infra/eviction.py`)
runs periodically, deleting by retention TTL and LRU past `MAX_CACHE_GB`.

### ComfyUI specifics

ComfyUI has no OpenAI surface, so a "model" is a workflow file pair on disk in
`workflows_dir`: `{slug}.json` (API-format graph) + `{slug}.meta.json` (declarative
metadata — which node receives the prompt/images, dimension/length nodes, output
type). `backends/comfyui/workflows.py` scans and prepares these; the meta schema
is documented in the README.

## CI and dependency updates

`ci.yml` is the one definition of the checks (lint, mypy, deptry, pytest,
pip-audit, actionlint/zizmor/hadolint, gitleaks, Docker image boot smoke); `docker.yml`
calls it before publishing. Renovate PRs (`.github/renovate.json5`) auto-merge
when CI is green and every update is semver-safe — so a green CI run is a merge
decision, and a gate that silently stops checking something lets updates through
unreviewed. Keep that in mind when touching CI:

- deptry answers the other half of dependency hygiene from pip-audit: a package
  declared but unused still installs and still ships in the image, and an
  import missing from the declarations works only until whatever pulled it in
  stops. Its exceptions are in `[tool.deptry]` in pyproject.toml, each with its
  reason: `scripts/` is excluded (it is run outside this project's
  environment, so project dependencies do not govern it), and
  python-multipart is ignored for DEP002 (FastAPI parses multipart with it but
  nothing imports the name).
- pip-audit runs through `scripts/audit_new_advisories.py`, which audits the
  commit and a baseline — the last commit of the target branch whose audit
  passed, found by `audit-baseline` in
  [`xiphux/workflows`](https://github.com/xiphux/workflows), which also has
  the job's linters and secret scan — and fails only on an advisory the
  commit adds (by package and id, so one the baseline had against another
  package does not vouch for it); one already on the baseline is a warning.
  Failing on those blocked every PR, related or not, and deadlocked two that
  each fixed one. That job checks out with `fetch-depth: 0`, has
  `actions: read` for the lookup, and never defers to `gate`: an audit's
  answer changes while the content stands still. Markers are stripped from
  the export, and a package locked at several versions is audited in
  separate passes, so every locked package is audited whatever platform it
  is for; the report must cover each one, so a `--dry-run` or a report that
  skips packages fails rather than reading as clean. A reviewed, unreachable
  advisory is an `--ignore-vuln <ID>` argument to the script, with its
  reason.
- Actions are pinned to full commit SHAs with a `# vX.Y.Z` comment; images run
  via `docker run` are pinned by digest. zizmor/hadolint exceptions go in
  `.github/zizmor.yml` / `.hadolint.yaml` with a reason, never silenced inline.
- A 0.x package joins the 0.x-minor allowlist in `renovate.json5` only with the
  test that would catch its breaking minor named beside it. Majors are never
  auto-merged; Renovate raises them as their own PRs, alongside a package's
  routine updates rather than in place of them — and they are not rebased while
  they sit, since nothing will merge them until someone decides.
  `upgrade-check.yml` and `dependabot-automerge.yml` did those jobs before and
  are now deleted, with `scripts/major_upgrade_issues.py`: the weekly issues
  existed only because Dependabot could not offer a major without displacing a
  package's routine updates. Security fixes come from Renovate too
  (`osvVulnerabilityAlerts` and `vulnerabilityAlerts`, in the shared preset),
  as PRs that never auto-merge; Dependabot's own security PRs are switched off
  in the repository settings, and its alerts stay on.
- `renovate.json5` extends the shared presets in
  [xiphux/renovate-config](https://github.com/xiphux/renovate-config) —
  `default.json5` and `python.json5`, the latter setting `rangeStrategy:
  update-lockfile` for pep621 — and keeps only what is this repository's own,
  among it opting the `pre-commit` manager in. Those two are load-bearing: the
  default strategy changes nothing when an update already satisfies an
  open-ended floor like `ruff>=0.16.2`, so almost nothing would be proposed,
  and the pre-commit manager is off by default, so `.pre-commit-config.yaml`'s
  `rev:` pins would quietly stop moving. The hooks run under prek, not
  pre-commit, but the manager reads the YAML file itself, whichever tool runs
  it — which is also why the config stays `.pre-commit-config.yaml` rather than prek's own
  `prek.toml`, a file Renovate does not parse.
- Updates come on a weekly timetable, each group in a slot on its own day (see
  `schedule` in the shared `default.json5`); nothing wakes Renovate between its
  four-hourly runs, so a rebase after a merge waits for the next one.
- `release-due.yml` keeps a "Release due" issue open while the released image
  lacks something `main` has: at once for a fixed vulnerability rated high or
  critical (or not rated, in a locked Python package), and after 30 days for any
  other change to the locked packages or the base image's tag, or for entries
  waiting under `## Unreleased`. Lesser fixes that a rebuild brings in (Alpine
  packages, a Python patch release) don't count. It runs on Mondays and after
  each release; the check lives in
  [xiphux/workflows](https://github.com/xiphux/workflows).
- A new runtime dependency with a native extension should get real work in
  `tests/image-smoke/smoke.py` — that's the only check of the `--no-dev`
  Alpine install.

## Conventions

- All errors derive from `BridgeError` (`errors.py`) with `status_code` /
  `error_type` / `code`; handlers in `main.py` render the OpenAI error envelope.
  Raise a `BridgeError` subclass rather than returning ad-hoc JSON.
- Non-standard `/v1/models` fields (`owned_by`, `display_name`, `kind`,
  `supports_tools`) come from `ModelEntry`; standard clients ignore them. See the
  README "Model metadata extensions" table before changing them.
- Tests stub upstream HTTP with `respx`; `pytest-asyncio` is in auto mode. The
  `client` fixture (`conftest.py`) runs the full app with an empty provider config
  for auth/validation/404 paths; infra fixtures use a fresh sqlite + tmp dir per test.
- **The runtime speaks `httpx2`, but tests author respx mocks in `httpx` v1.**
  respx patches httpcore, so `conftest.py` points its default mocker at
  `httpcore2` to intercept httpx2 traffic — but `return_value=` still type
  checks against `httpx.Response` and rejects an `httpx2.Response`
  (lundberg/respx#324). Rule of thumb: objects handed to **respx** are `httpx`,
  objects handed to **bridge code** are `httpx2`. Only `httpx` is a dev dep,
  kept purely so respx has something to build mocks with; `httpx2` is a
  production dependency in `[project.dependencies]` that every backend imports.
- **`CHANGELOG.md` is part of the change, not part of the release.** A commit
  that adds, changes or fixes something an operator or an API client can notice
  edits `## Unreleased` in the *same commit*. GitHub release notes are generated
  from that file and nothing else (the shared `changelog` action, in
  docker.yml), so an entry written later is an entry that was forgotten — and a
  version with no section fails the release outright.

  What earns a line: endpoint and payload changes, new or changed backends,
  behaviour changes, bug fixes, and anything that changes what an operator
  configures or how the image runs. What does not: refactors, tests, deps
  (below), CI, docs, and internal work nobody can perceive. Nor **fixes to problems
  introduced earlier in the same unreleased version** — no release carried the
  bug, so to a user the fix is not a change. A feature built over twenty commits
  gets *one* entry, written from the caller's side: v0.5.0's fal.ai backend was
  17 commits and is one line here.

  Dependency updates get their entry at release instead, since Renovate merges
  them without one. If what the image ships changed since the last tag, the
  version commit adds a single line for all of it, naming only the serious
  vulnerabilities fixed: `- Updated dependencies, fixing a critical
  vulnerability in Python.` That line alone is enough for a release.

  Keep entries to a line or two — the changelog says what arrived, the README
  says how it works. Subheadings are `### Added`, `### Changed`, `### Fixed`,
  `### Security`.

  At release, a `## vX.Y.Z` heading is inserted directly BELOW `## Unreleased`,
  taking the entries that were under it, in the same commit that bumps the
  version in `pyproject.toml`. `## Unreleased` stays, now empty, so there is
  always somewhere to add the next entry:

  ```
  ## Unreleased

  ## v0.8.0

  ### Added
  - the thing this release shipped

  ## v0.7.0
  ```

  Don't name the version any earlier — whether a release ends up a patch or a
  minor depends on what lands before it. And note the corollary of the
  no-empty-released-section rule: a release with nothing to say cannot be cut,
  because the new section would be empty. That is deliberate. A release of
  dependency updates alone does have something to say: the line described above.

  `python scripts/draft_changelog.py` prints the commits since the last
  release grouped by prefix. That is scaffolding to condense by hand, never the entry
  itself.
