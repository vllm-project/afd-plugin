# Review Execution, Safety, and Verification

Use this reference on every review to freeze inputs, enforce fork trust
boundaries, run bounded validation, and handle re-reviews safely.

## Freeze the review surface

### GitHub PR

Read base and head SHAs before and after fetching PR metadata and diff:

```bash
gh api "repos/vllm-project/afd-plugin/pulls/<PR>" \
  --jq '{base_sha: .base.sha, head_sha: .head.sha}'
REVIEW_FIELDS="number,url,title,body,isDraft,baseRefName,headRefName,mergeable,mergeStateStatus,statusCheckRollup,files"
gh pr view <PR> --repo vllm-project/afd-plugin --json "${REVIEW_FIELDS}"
gh pr diff <PR> --repo vllm-project/afd-plugin
gh api "repos/vllm-project/afd-plugin/pulls/<PR>" \
  --jq '{base_sha: .base.sha, head_sha: .head.sha}'
```

If either SHA changed during fetch, discard the snapshot and retry once; if it
changes again, report the churn and wait for a stable head.

For a **trusted** head, materialize `head_sha` in an isolated detached worktree
and run all reads, searches, and checks from that worktree (not the caller's
checkout). Before the first source read, record a pristine snapshot fingerprint
outside the reviewed worktree covering `HEAD`, NUL-delimited index entries and
blob IDs, and a NUL-safe manifest of every non-Git worktree entry (tracked,
untracked, and ignored) with file type, mode, symlink target, and content hash.
Before each validation group and before delivery, assert `HEAD == head_sha` and
byte-compare the recomputed fingerprint; if any entry changed or was created,
discard affected evidence and recreate a pristine snapshot rather than relying
on `HEAD` and `git status` alone or cleaning in place. If an exact snapshot
cannot be created, use SHA-addressed reads and report filesystem-dependent
validation as a gap.

### Fork and untrusted-code boundary

A detached worktree freezes identity, not security. Treat fork heads as untrusted
unless the user and environment policy explicitly establish trust:

- Never execute untrusted imports, pytest runs, builds, pre-commit hooks,
  `setup.py`, or repo-configurable linters on the reviewer host.
- Execute untrusted heads only inside a disposable, secret-free sandbox with
  restricted filesystem, network, and resource limits; destroy it afterward.
- Without a sandbox, keep the review strictly static (`gh pr diff`,
  `git show <head_sha>:<path>`, and existing CI evidence) and report executable
  validation as a gap.

### Local branch or worktree

Resolve the target base ref from the user, active PR, or configured upstream
(never guess from the branch name). Capture committed, staged, unstaged, and
in-scope untracked changes without mutating the checkout:

```bash
git status --porcelain=v2 -z
git rev-parse HEAD
git rev-parse <target-ref>
git merge-base <target-base-sha> HEAD
git diff --stat <comparison-commit>
git diff --name-status <comparison-commit>
git diff --binary <comparison-commit>
git diff --cached --binary <comparison-commit>
git diff --binary
git ls-files --others --exclude-standard -z
```

Freeze the exact bytes of every in-scope untracked file from the NUL-delimited
list plus a NUL-safe path, file-type, mode, and content-hash manifest; also
fingerprint `HEAD`, target/merge-base SHAs, porcelain status, and both staged
(`--cached`) and unstaged worktree binary patches. Recording only untracked
names is insufficient. Keep these snapshots outside the reviewed checkout and
never mutate it during a read-only review.

If no PR, branch, or usable worktree can be identified, ask for a PR URL/number
or explicit base and head.

## Status update (within 60 seconds)

Before deep source inspection or running tests, send this brief update in the
host conversation (never post it to GitHub):

```text
Pinned head: <SHA>
Base/comparison: <ref and SHA>
CI: <pre-commit / Buildkite status: pass/fail/pending/not applicable>
Mergeability: <state or not applicable>
Preliminary findings: <brief early signal or none yet>
```

## CI gate interpretation

- Report draft/WIP state, DCO (`Signed-off-by`), pre-commit, required Buildkite
  status, and mergeability; pending checks do not block source review.
- Treat pre-commit lint/formatting output as gate status, not new findings.
- Inspect CI logs only for the first failing step overlapping the frozen diff or
  blocking the verdict (start at the first error, not the last cascade).
- Check `.buildkite/` and `.buildkite/common/scripts/skip_ci.py` on the frozen
  head before trusting a green pipeline: docs-only or skip-mark-only diffs
  suppress default CI, and NPU has no in-repo CI pipeline.

## Validation ladder

Every command must run against the verified `head_sha` plus matching snapshot
fingerprint (or a recreated pristine snapshot); otherwise its output is not
evidence. Run from cheapest to most expensive on a trusted frozen snapshot and
bind each record to `repo`, `head_sha`, `snapshot_fingerprint`, `command`,
`result`, `Python/platform`, and `dependency/runtime revisions`:

1. **Import preflight (CPU):** verify `python -c "import afd_plugin"` and
   changed modules import without `torch`, `torch_npu`, or vLLM installed.
2. **Docs & contract checks** (when docs, production paths, unit test paths, or
   `CODEOWNERS` change):
   `python tools/pre_commit/check_docs.py` and
   `pytest tests/unit/package/test_docs_contracts.py`.
3. **Narrowest CPU unit tests:**
   `pytest tests/unit/<area> -m "not gpu and not vllm_runtime"` (mirror the full
   CI CPU selection defined in `.buildkite/cuda/test-ready.yml` for broad
   changes).
4. **Device tests (only when trusted + free hardware exists):** run the narrowest
   affected GPU/NPU suite, or invoke `run-e2e` for a single relevant E2E
   scenario when active hardware evidence is genuinely required. Never turn a
   missing prerequisite or gate failure into a skip, and never fabricate device
   evidence.

Classify any failure before reporting: environment/setup failure (not product
evidence), product regression on the changed path (finding), or pre-existing
failure (context, verified against base when relevant).

## Re-review safely

1. Re-freeze the new head and inspect `git diff <old_head>..<new_head>`.
2. Re-verify only findings whose lines or dependencies changed; carry unresolved
   findings forward.
3. Re-run only validation groups whose inputs changed, and re-check CI/merge
   state.
4. Deliver as a concise delta without repasting the earlier review; prior
   accepted findings do not widen the comment budget.
