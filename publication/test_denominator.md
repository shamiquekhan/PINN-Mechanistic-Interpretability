# Test denominator and receipt

**Status:** current test-count reconciliation, 2026-12-11.
**Current suite:** **345 tests** (CPU-only).

This note defines the test denominator used by the release receipt. It exists
because an older v3.5 receipt records 171 tests, and because the suite has two
legitimate pass counts depending on whether CUDA is visible.

## 1. Collected counts

The four collection scopes below were verified on 2026-12-11. Each scoped test
file runs in exactly one verification layer, so the three layers are disjoint
and their union is the full suite.

| Scope | Collection command | Tests | SHA-256 of sorted node IDs |
| --- | --- | ---: | --- |
| Full suite | `python -m pytest tests/ -q --collect-only` | 345 | `3ac1dfc0f66aab3b87b41f0f7c44d85968e13dc8c397fa106532917773e13e28` |
| Layer 1: config | `python -m pytest tests/unit/test_config.py -q --collect-only` | 6 | `c842a7791dea9a7c9acd8fc240baa31c8944ca1577ce89f206bb9708d807c5e5` |
| Layer 2: scientific | `python -m pytest tests/ -q --collect-only --ignore=tests/unit/test_config.py --ignore=tests/unit/test_audit_safety.py` | 326 | `2a1e6431e6bb165e322adca16298d62ce26a9bfa20417e3611cc394b4d45adde` |
| Layer 3: audit safety | `python -m pytest tests/unit/test_audit_safety.py -q --collect-only` | 13 | `8cbd602b957679b4762a151b41a8cbf0136801de89c90d8e147d558f138f7299` |

The layer counts sum to 345, the three scopes are pairwise disjoint, and their
union equals the full-suite collection. This is the partition used by
[`scripts/verify_all.sh`](../scripts/verify_all.sh) and the four CI workflows.

## 2. Pass counts

| Environment | Command | Result |
| --- | --- | --- |
| CPU-only | `CUDA_VISIBLE_DEVICES="" python -m pytest tests/ -q` | **345 passed** |
| CUDA available | `python -m pytest tests/ -q` | **344 passed, 1 skipped** |

The skipped test is `tests/unit/test_external_review_fixes.py:242`, which is
CUDA-specific. CI runs CPU-only and therefore reports 345. The release manifest
and README use the CPU-only figure.

## 3. Historical receipts

`runs/release_test_receipt.txt` is a **historical v3.5 receipt** at commit
`4df7c0c5376c64abcf2efea3d80984e9152484f6` with a dirty working tree. It
records 171 passed, 1 skipped. `runs/release_environment.txt` records the same
commit and the `v3.5-research-freeze-13-g4df7c0c-dirty` describe string. Those
files are frozen evidence: they are preserved unchanged and are **not** the
current test count.

| Count | Date / context | Status |
| ---: | --- | --- |
| 171 passed, 1 skipped | v3.5 release receipt at `4df7c0c` (dirty) | frozen historical receipt |
| 196 | v4.2/v4.3 documentation | historical manuscript/package count |
| 201 passed | 2026-10-25 validation rerun | historical rerun record |
| 296 passed, 1 skipped | R15.4 receipt, 2026-12-08 | historical release receipt |
| **345 passed** | **current CPU-only suite** | **current denominator** |

Older campaign documents (`RESULTS.md`, `CHANGELOG.md`, `REVIEW_RESPONSE.md`,
`docs/guide_v3.md` and the frozen v4.3 supplementary appendix
`paper/supplementary/appendix_reproducibility.md`) also record 171, 195/196 or
201 tests at earlier stages. Those are historical counts tied to the v4.3
freeze; they are not updated because doing so would change the frozen
manuscript package. The current repository suite is 345 tests.

## 4. Reproduce the denominator

```bash
CUDA_VISIBLE_DEVICES="" python -m pytest tests/ -q --collect-only
CUDA_VISIBLE_DEVICES="" python -m pytest tests/unit/test_config.py -q --collect-only
CUDA_VISIBLE_DEVICES="" python -m pytest tests/ -q --collect-only \
  --ignore=tests/unit/test_config.py \
  --ignore=tests/unit/test_audit_safety.py
CUDA_VISIBLE_DEVICES="" python -m pytest tests/unit/test_audit_safety.py -q --collect-only
```

To compare node-ID sets rather than counts, write each collection to a file and
check that the three layer sets are disjoint and their union equals the full
set. The hashes above are SHA-256 over the newline-joined, lexicographically
sorted node IDs.
