# Submission CI plan (design only — no workflow executed or pushed)

> **Status: DESIGN.** This describes the intended CI layering for the submission branch. It does
> not assert that any job has run. No workflow was pushed or triggered.

---

## 1. Current workflows (audited)

Four definitions exist: `evidence-integrity.yml`, `publication.yml`, `scientific-regression.yml`,
`software-quality.yml`.

- All declare `permissions: contents: read` (least privilege — good).
- Triggers: `push` and `pull_request`.
- Actions used: `actions/checkout@v4`, `actions/setup-python@v5`, `actions/cache@v4`,
  `actions/upload-artifact@v4` (all first-party, pinned to major tags).
- `software-quality.yml` runs `ruff check . || true` — **lint failures do not fail the job**
  (soft gate); and `check_repo_audit.py --allow-branch`.
- `publication.yml` runs `scripts/check_r15_tai_submission.py` and bibliography checks.

## 2. Target CI layering

| Layer | Job | Must NOT do |
|---|---|---|
| L1 Static | syntax, import smoke (CPU torch), ruff | regenerate artifacts |
| L2 Unit | isolated tests with synthetic fixtures | touch `runs/`, `data/` |
| L3 Scientific assertions | read-only checks on stored JSON | re-run training |
| L4 Evidence integrity | frozen hashes, artifact presence | rewrite manifests |
| L5 Publication checks | source/reference consistency | build/regenerate PDFs, figures, tables, manifests |

## 3. Safety requirements

- Least-privilege `permissions` (keep `contents: read`).
- Pin third-party actions; prefer first-party.
- No secrets exposed to pull_request from forks.
- No automatic publishing, no evidence modification, no training commands.
- Publication workflows must not regenerate protected PDFs/figures/tables/manifests.

## 4. Honest reporting rule

The repository must state which jobs passed, which were skipped, and what was not run. A partial
result must never be described as "all tests passed." No run has been recorded for the frozen
candidate `5ee2390` (statuses 0, check-runs 0).

## 5. Recommended concrete changes (to apply later, not now)

- Change `ruff check . || true` to a hard gate (or a scoped ratchet) so lint actually fails the job.
- Add an explicit CPU-torch install step so the suite is collectable without a GPU.
- Add a job that verifies the submission source has no author-identifying strings before any build
  (double-anonymity guard).
- Keep publication jobs read-only w.r.t. generated artifacts.