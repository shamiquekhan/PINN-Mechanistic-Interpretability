# Third-party redistribution register (R15.5.3)

**Status:** audit complete; two items remain **UNRESOLVED** for a human release
decision. This is a provenance register, not legal advice.

**Scope:** every third-party asset tracked in the repository that is not a
Python package installed at runtime. Runtime packages are recorded in
[`dependency_licences.md`](dependency_licences.md). The repository's own
content is CC BY 4.0; that licence does **not** cover the assets below.

## Register

| Asset | Path | Origin / version | Licence or terms | Evidence | Status |
| --- | --- | --- | --- | --- | --- |
| IEEE TAI class | `paper/r15_fidelity/IEEEtai.cls`; duplicate `ieee/IEEEtai.cls` | IEEE TAI V1.0 (2020-07-27), based on IEEEtran V1.7a, by Aptara/IEEE | LPPL 1.3; may be used, distributed and modified with notices retained | Header lines 67-70 state LPPL 1.3; SHA-256 `e46d339b…` | **CLEARED** (retain header) |
| IEEE bibliography style | `paper/r15_fidelity/IEEEtran.bst`; duplicate `paper/r11_focused/IEEEtran.bst` | IEEEtran.bst | LPPL 1.3 | Header lines 39-42; SHA-256 `314f0ece…` | **CLEARED** (retain header) |
| IEEEtran class (historical paper) | `paper/r11_focused/IEEEtran.cls` | IEEEtran V1.8b (2015-08-26) | LPPL 1.3 | Header lines 53-56; SHA-256 `da751920…` | **CLEARED** (retain header) |
| IEEEtran HOWTO | `ieee/IEEEtran_HOWTO.pdf` | Michael Shell, 2015 | LPPL 1.3 | PDF text: "distributed under the LaTeX Project Public License … version 1.3"; SHA-256 `462b4d99…` | **CLEARED** (retain notice) |
| IEEE TAI sample manuscript | `ieee/TAI_template.pdf` | IEEE TAI template example | No reuse licence found in the file; IEEE copyright terms not confirmed | PDF has no licence grant; SHA-256 `fb454675…` | **UNRESOLVED** — remove from the release archive or obtain/record IEEE permission |
| IEEE title list | `ieee/IEEE-Title-List-August-2026-Hybrid.xlsx` | IEEE publication title list, August 2026 | No licence found; likely IEEE-compiled data | No notice in file; SHA-256 `c8a9eea9…` | **UNRESOLVED** — remove from the release archive or obtain/record IEEE permission |
| bignumber.js API documentation | `ieee/API.html` | bignumber.js API docs (MikeMcl/bignumber.js) | MIT upstream | Upstream `LICENCE.md` is MIT; no version or licence text in the bundled HTML; SHA-256 `74c2f96a…` | **CLEARED with notice action** — keep upstream MIT notice or remove |
| `ieee754` package | `ieee/ieee754/` | Feross Aboukhadijeh / Fair Oaks Labs, package 1.2.1 | BSD-3-Clause | Bundled `LICENSE`; `package.json` declares BSD-3-Clause; SHA-256 of LICENSE `18d45466…` | **CLEARED** |
| JavaScript licence notices | `ieee/main.js.LICENSE.txt`, `ieee/iconv-lite-umd.js.LICENSE.txt` | ts-async 0.5.4, ts-utils 0.11.6, ieee754 (BSD-3-Clause), buffer/safe-buffer (MIT) | MIT / BSD-3-Clause notices | The files themselves are notices; the corresponding bundles are not all present | **CLEARED as notices** — keep if the notices are retained |
| Project skills | `.agents/skills/{executing-plans,planning-with-files,scientific-writing,systematic-debugging,test-driven-development,using-git-worktrees,verification-before-completion}/` | `sickn33/agentic-awesome-skills` tag `v21.12.0`, commit `4f10067` | MIT for tooling; CC BY 4.0 for original written content; `scientific-writing` declares MIT (K-Dense Inc.) | `ATTRIBUTION.md`, `LICENSE`, `LICENSE-CONTENT`; all seven trees are byte-identical to upstream `v21.12.0` by recursive diff | **CLEARED** (retain attribution and licences) |
| Python runtime packages | installed environment, not vendored | See [`dependency_licences.md`](dependency_licences.md) | BSD/MIT/PSF-style permissive | `dependency_versions.csv`; metadata inspection | **CLEARED** (no package code redistributed) |
| LaTeX packages and fonts | TeX Live, not vendored | LPPL 1.3c or compatible free licences | Not redistributed in the repository | Standard TeX Live installation | **CLEARED** |
| Manuscript text, figures, tables, checkpoints, synthetic data | `paper/`, `runs/`, `data/` | This project | CC BY 4.0 | `LICENSE`; generated figures/tables; manifests | **CLEARED** |

## What the audit established

- The three class/style files used to build the manuscript are LPPL 1.3 and
  their notices are intact.
- The seven skill directories are verbatim copies from the pinned upstream
  release; attribution and both upstream licence files are present.
- The `ieee754` package carries its BSD-3-Clause licence.
- No third-party dataset, figure, font or pretrained model is bundled.
- The unresolved items are **reference material**, not manuscript build inputs:
  `TAI_template.pdf`, the IEEE title-list XLSX and the bignumber.js HTML are
  not referenced by any build or analysis command. The manuscript builds from
  `paper/r15_fidelity/IEEEtai.cls` and `IEEEtran.bst`.

## Human decision required before public release

1. **`ieee/TAI_template.pdf` and `ieee/IEEE-Title-List-August-2026-Hybrid.xlsx`:**
   either remove them from the public release/archive, or obtain and record
   IEEE's redistribution terms. Do not describe CC BY 4.0 as covering them.
2. **`ieee/API.html`:** keep only with the upstream MIT notice, or remove it.
3. **`ieee/` bundle generally:** the cleanest release is to keep the LPPL
   class/bst files needed to build the manuscript and drop the unreferenced
   reference bundle. This is a release-owner decision; R15.5.3 does not delete
   tracked user material.
4. **`requirements.lock`:** it is the historical v3 lock, not the R15
   environment record; decide whether to add a separate R15 lock or document
   the CSV as authoritative.
