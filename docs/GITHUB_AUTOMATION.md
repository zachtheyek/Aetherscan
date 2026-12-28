# GitHub Automation

This document catalogs every workflow in
[`.github/workflows/`](../.github/workflows) — trigger, behavior, and the deterministic
dedup guards several of them rely on — plus the issue/PR lifecycle they collectively
implement and the rules for (not) invoking the assistant. The human-side contribution
process is [`CONTRIBUTING.md`](../CONTRIBUTING.md); this is the machine side.

## TL;DR — the lifecycle

```
Discussion → Issue ──────────────► PR ─────────────► merge to master ──► weekly upkeep
             │ auto-assign-author   │ auto-assign      │ claude-release-notes   │ claude-dependency-check
             │ claude-issue-triage  │ sync-pr-labels   │ claude-style-check     │ claude-flaky-test-tracker
             │ claude-contribution- │ claude-code-                              │ claude-update-docs
             │   check              │   review
                                    │ pre-commit + tests (required checks)
```

Two workflow families: **deterministic** (pre-commit, tests, publish-image, auto-assign,
label sync) and **assistant-driven** (`claude-*.yml` — each wraps
`anthropics/claude-code-action` with a task-specific prompt, authenticated via the
`CLAUDE_CODE_OAUTH_TOKEN` secret).

## The assistant handle — read this before writing issue/PR text

The general assistant workflow ([`claude.yml`](../.github/workflows/claude.yml)) triggers on
a `contains(...)` match of the assistant handle — an `@` immediately followed by `claude` —
anywhere in the title or body of an issue, PR, or Discussion (or a comment/review on one).
A `contains` match has no notion of quoting or context: *any* occurrence fires a real
assistant run and, typically, a follow-up PR.

- Write the handle **only when you intend to summon the assistant**.
- To mention it as plain text, write it as `"@ claude"` — a space after the `@`, double
  quotes around it — so the substring can never match. This convention is prescribed in
  [`CLAUDE.md`](../CLAUDE.md); an accidental tag
  is what spawned the spurious run around issue #83.
- The workflow also triggers on **assignment** to the `claude` user and on the `claude`
  **label** — treat those as invocations too.

## Deterministic workflows

### `pre-commit.yml`

**Trigger:** every push and PR to any branch, plus `workflow_dispatch`.
Runs the full [`.pre-commit-config.yaml`](../.pre-commit-config.yaml) suite (ruff lint +
format, hygiene hooks, gitleaks) on Python 3.10 with pip/ruff caches. On master it skips the
`no-commit-to-branch` hook (branch protection already restricts master to merge commits).
This is a required check — the same hooks you run locally, so a green local
`pre-commit run --all-files` predicts a green check.

### `tests.yml`

**Trigger:** every PR, pushes to master, `workflow_dispatch`, `workflow_call` (reusable —
invoked by `release.yml`).
Runs `pytest -m "not gpu and not cluster and not integration" -q` on Python 3.10, 3.11, **and** 3.12 (the full
`requires-python` range — 3.10 and 3.12 are the conda and NGC container runtimes;
`fail-fast: false`), with `tensorflow-cpu==2.17.*` standing in for the
container's GPU build. Details in [`TESTING.md`](TESTING.md). Its run history is the data
source for the flaky-test tracker below.

### `publish-image.yml`

**Trigger:** `workflow_call` (reusable — invoked by `release.yml`'s `image` job) and
`workflow_dispatch` (backfill an older release's image, e.g.
`-f version=1.0.0 -f ref=v1.0.0`).
Builds the OCI image from the root [`Dockerfile`](../Dockerfile) and pushes
`ghcr.io/zachtheyek/aetherscan:vX.Y.Z` — the container half of the release contract, and the
4th version-synchronized release object. Auth is the built-in `GITHUB_TOKEN`
(`packages: write`); no PAT or stored secret. It fingerprints its inputs (`Dockerfile` +
`requirements-container.txt` — the source is bind-mounted, not baked in) as a `fp-<hash>` tag
and **retags that existing digest** instead of rebuilding when the inputs are unchanged, so a
code-only release reuses the published image. On the release dry run it is invoked with
`push: false` and stops after validating its inputs. `release.yml`'s `publish` job `needs` it,
so a real release can never reach PyPI without the image. Full contract (tag scheme, licensing,
backfills) in [`RELEASE.md`](RELEASE.md).

### `auto-assign-author.yml`

**Trigger:** issue or PR opened.
Assigns the author to their own issue/PR via `github-script` — keeps the "assignee" field
meaningful without manual bookkeeping.

### `sync-pr-labels.yml`

**Trigger:** PR opened/edited; issue labeled.
Copies labels from the issues a PR formally links (GraphQL `closingIssuesReferences` — i.e.
`Closes #N` / the Development sidebar) onto the PR, and re-syncs when a linked issue is
labeled later (e.g. by triage). `needs-issue`, `needs-discussion`, and `good first issue`
are excluded (they describe issues, not PRs). This is why PRs must link their issue with a
closing keyword: label sync and the contribution check both key on the formal link.

## Assistant-driven workflows

All of these run `anthropics/claude-code-action` (version-pinned by commit SHA) with a
scoped prompt and a `timeout-minutes` cap. Where they create issues/comments, a
**deterministic dedup guard** runs first — a plain shell step that searches for a hidden
HTML marker and skips the assistant step entirely when found, so re-runs can never
double-post.

| Workflow | Trigger | What it does | Dedup marker |
| --- | --- | --- | --- |
| [`claude.yml`](../.github/workflows/claude.yml) | Handle mention / assignment / `claude` label on issues, PRs, Discussions, comments, reviews | The general-purpose assistant: answers, implements, opens PRs on `claude/*` branches. `allowed_bots: "claude,claude[bot]"` — deliberately, so issues *filed by* the other workflows (as the `claude` bot) can invoke it for follow-up PRs. | — |
| [`claude-code-review.yml`](../.github/workflows/claude-code-review.yml) | PR opened / ready_for_review | Automated first-pass code review with inline comments. Every PR gets one on open; address the actionable notes and resolve the conversations before human review. | — |
| [`claude-issue-triage.yml`](../.github/workflows/claude-issue-triage.yml) | Issue opened | Triage: applies labels (type/area/priority) so label sync can propagate them to the eventual PR. | — |
| [`claude-contribution-check.yml`](../.github/workflows/claude-contribution-check.yml) | Issue or PR opened | Verifies workflow compliance (issue linkage, branch-prefix conventions, template use) and comments when something's missing. **Never runs for bot authors, nor on maintainer-authored issues or PRs** — see the gotcha below. | — |
| [`claude-release-notes.yml`](../.github/workflows/claude-release-notes.yml) | PR **merged** to master | Drafts a release-note entry as a PR comment — the curated raw material for release bodies (see [`RELEASE.md`](RELEASE.md)). | `<!-- claude-release-notes -->` first line of the comment |
| [`claude-style-check.yml`](../.github/workflows/claude-style-check.yml) | PR merged to master | Scans the merged diff's *added* lines against the project style rules ruff can't express (docstring prose style, canonical comment markers, logging idioms); files one consolidated issue when violations exist. | `<!-- aetherscan-style-check pr=<N> -->` |
| [`claude-update-docs.yml`](../.github/workflows/claude-update-docs.yml) | Weekly (Mon 03:00 UTC, #413 stagger) + `workflow_dispatch` (#374 — was per-PR-merge) | Scans **every PR merged since the previous successful scheduled run** (8-day fallback) and reconciles the aggregate end state against the doc set; files at most ONE issue per week covering all gaps. The filed issue contains an intentional handle mention, which triggers `claude.yml` to open the actual docs PR. | `<!-- aetherscan-update-docs week=<WEEK> -->` (legacy per-merge issues carry `pr=<N>`) |
| [`claude-dependency-check.yml`](../.github/workflows/claude-dependency-check.yml) | Weekly (Mon 01:00 UTC, #413 stagger) + `workflow_dispatch` | Audits `environment.yml` / `requirements-container.txt` / `aetherscan.def` / `Dockerfile` / `pyproject.toml` against registries and advisories under [`SECURITY.md`](../SECURITY.md)'s version-selection policy; also flags base-image drift when `Dockerfile`'s `FROM ...@sha256:<digest>` diverges from `aetherscan.def`'s `From:` (base-provided packages — `tf_keras`, `h5py`, etc. — are intentionally absent from `requirements-container.txt` and are not drift). Files a weekly report issue. Job limit: 45 minutes (#508). | `<!-- aetherscan-dependency-check week=<WEEK> -->` |
| [`claude-flaky-test-tracker.yml`](../.github/workflows/claude-flaky-test-tracker.yml) | Weekly (Mon 02:00 UTC, #413 stagger) + `workflow_dispatch` | Reads the week's `tests.yml` runs, identifies flaky/failing tests, diagnoses the worst offender, files a weekly report issue. | `<!-- aetherscan-flaky-test-tracker week=<WEEK> -->` |

The dedup-marker pattern is a convention to preserve in any new workflow that posts content:
the guard step greps existing issues/comments for the marker (`gh ... --json body --jq` +
`grep`), and the prompt instructs the assistant to put the marker as the **first line** of
anything it posts — deterministic idempotence without trusting the model to check.

Each weekly audit puts its entire report in one issue body. The dependency and flaky-test
prompts prohibit comments and edits after filing, even though their `gh api` access can
perform both. The docs audit's allow-list permits issue creation and has no tool for
posting comments or editing issues. Keep the body under 60,000 characters (GitHub allows
65,536). If detail exceeds that budget, retain full detail for required changes, give one
line per remaining finding, and say what detail was left out.
The docs audit also asks the follow-up assistant to comment on the issue with its blocker
if it cannot open the requested PR.

After a weekly run, check the job summary for refused actions. Unless the job was canceled,
the reporter runs whenever the assistant step ran, including after a failure or when the
execution path is missing. It reads an execution file of two or more JSON documents (JSON
Lines) as the list of them.
It merges refusal lists from all result messages and counts each action once by tool use
ID, or by the whole entry when an ID is unavailable.
The summary lists tool names with input key names or a one-line Bash command. Commands
cut at 200 characters end with `[truncated]`. The run annotation gives the count.
If the count is unknown, the annotation reads `Refused actions unknown. See the job summary.`
The summary gives the reason and, when the JSON has an unexpected shape or lacks a result
with a refusal list, describes its structure without printing the transcript. With zero
refusals, the summary gets one line, `no refused actions`.

The reporter needs `jq` and `gh`, which GitHub's runners carry. The script's unit tests
skip without `jq`.

The reporter is a script in the checked-out tree and runs after the assistant step, with the
workflow token. Three things make that acceptable, and the unit tests pin each of them:

- Each weekly workflow sets `--permission-mode default`, so a call outside its allow-list is
  refused whatever the action's default is. Newer versions of the action default to auto
  mode, where file edits in the workspace run without asking (#571).
- None of the three allow-lists has a way to write a file: no `Edit`, `Write`, `MultiEdit`
  or `NotebookEdit`, no unrestricted `Bash`, and no Bash rule whose command writes files
  (such as `gh run download`, `gh pr checkout` or `git checkout`). A rule like
  `Bash(gh api:*)` does not allow redirecting the command's output either: with the pinned
  CLI (2.1.220) in this mode, `echo x > file`, `echo x >> file`, `echo x | tee file` and
  `echo $(echo x > file)` under `Bash(echo:*)` were each refused and wrote nothing (tried on
  2026-12-28). Try that again when the action's pin moves.
- A step before the assistant records a digest of the reporter's two files in a step
  output, and a step after it compares them; the reporter runs only if they are unchanged,
  and the job fails if they are not. The comparison uses no git, because git would read
  the checkout's own configuration. It protects the reporter's files and nothing else: an
  assistant that could write files could do other harm, which is why the first two points
  are the boundary and this one is a check on them.

If the count is known and the week's issue is open, its footer gives the count, flags
potentially incomplete coverage, and links to the run. The reporter must use `GITHUB_TOKEN`
because GitHub suppresses workflow runs caused by issue edits with that token, and an
app or personal token would summon the assistant again by editing a documentation issue
whose body contains the assistant's handle. On 2026-12-28, the dependency, flaky-test, and
docs runs succeeded with 13, 12, and 26 refusals respectively, and their logs showed only
the counts. The reporter leaves the run's result alone for one more weekly run so
maintainers can see which actions were refused before making refusals fail a run.

Two more conventions ride on the weekly trio (#413). **Staggered crons**: the three weeklies
run an hour apart (dependency-check 01:00 → flaky-test-tracker 02:00 → update-docs 03:00 UTC
Mondays) so they don't wake simultaneously and compete for runners/API capacity; keep any new
scheduled workflow off the taken hours, keep exactly ONE `cron:` entry per workflow, and keep
them on Monday UTC (the `%G-W%V` dedup week key rolls at Monday 00:00 UTC). The job limits
ride on the stagger too: the dependency check's is 45 minutes (#508: at the original 20, 9 of
its 13 scheduled runs between July and October 2026 were cancelled before filing a report,
and two of the four that finished took 16.5 and 19 minutes), which leaves 15 minutes before
the flaky-test tracker's hour, so a delayed start can overlap it. An overlap costs runner
and API capacity, not correctness; weigh it when either value changes. The hours
themselves are safe to move: update-docs — the only one with a time-anchored window — anchors
on the previous successful *scheduled* run's `createdAt` (event type + conclusion, never the
cron string), so a stagger changes one window's length once, with no gap. **Concurrency
groups**: every scheduled workflow carries `concurrency: group: ${{ github.workflow }}` with
`cancel-in-progress: false` (matching `release.yml`), so a scheduler-delayed weekly and a
manual dispatch of the same workflow queue instead of racing — while distinct workflows never
share a group. (GitHub keeps at most ONE pending run per group — a third entry replaces the
queued one rather than stacking; benign here, since each run's ISO-week dedup guard makes a
dropped duplicate a no-op.) Keep cancel-in-progress false (house style): a run in progress
finishes, and each run's own dedup guard makes a queued second run a cheap no-op.

### The `allowed_bots` gotchas

`claude-code-action` refuses to run for non-human actors unless the triggering actor is in
its `allowed_bots` list. Three configurations coexist here, each deliberate:

- **`claude.yml`: `allowed_bots: "claude,claude[bot]"`** — bot-authored content *can* summon
  the assistant. Required for the update-docs pipeline: the doc issue is filed by the
  `claude` bot and must still trigger the follow-up PR.
- **`claude-code-review.yml` / `claude-issue-triage.yml`: `allowed_bots: "claude[bot]"`** —
  assistant-opened PRs get reviewed and assistant-filed issues get triaged like anyone
  else's.
- **`claude-contribution-check.yml`: `allowed_bots` unset, plus a job-level `if:` that
  excludes bot actors entirely.** Without the `if:`, every bot-filed issue would spin up a
  runner just for the action to abort with a "non-human actor" error — a red ✗ on every
  automated issue (this is the other half of the issue #83 story). Skipping the job at the
  `if:` level avoids both the comment and the noisy failure. The same guard also skips
  **maintainer-authored issues and PRs** (#373, extended by #383) — the compliance
  reminders target incoming contributions, so the maintainer's own issues/PRs don't spend a
  runner on them. Each login clause is inert on the other event type: that event's context
  object is empty, so the comparison can't match.

When adding a workflow, decide explicitly which side of this each trigger actor falls on.

## Issue and PR conventions the automation assumes

- **Issue templates**: [`bug_report.md`](../.github/ISSUE_TEMPLATE/bug_report.md) and
  [`feature_request.md`](../.github/ISSUE_TEMPLATE/feature_request.md). Triage expects
  template-shaped issues; drive-by issues may be closed per
  [`CONTRIBUTING.md`](../CONTRIBUTING.md).
- **Every PR links an existing issue** (`Closes #N`) — label sync, the contribution check,
  and the release-notes context all read the formal link.
- **Branch prefixes** `feature/` / `hotfix/` / `misc/` / `claude/` (the last reserved for
  assistant-authored branches).
- **Required checks**: pre-commit + tests (Python 3.10, 3.11, and 3.12) must pass; commits
  need verified GPG signatures; branches rebase (never merge) onto master.
- **Merges fan out**: expect a release-notes comment on your merged PR, and possibly a
  style-check issue referencing it — these are normal post-merge automation, not review
  feedback. The weekly update-docs scan may additionally cover your merge in its
  once-a-week issue (keyed to the ISO week, not your PR).

## Secrets and permissions

Assistant workflows authenticate with the `CLAUDE_CODE_OAUTH_TOKEN` repository secret and
request `id-token: write` plus the minimal `contents`/`issues`/`pull-requests` permissions
each task needs; deterministic workflows use the default `GITHUB_TOKEN`. Scheduled workflows
only fire from the default branch — after editing one, remember it runs master's copy until
your change merges (use `workflow_dispatch` to test).
