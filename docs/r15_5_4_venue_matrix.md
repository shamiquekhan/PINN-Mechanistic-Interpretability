# R15.5.4 venue decision matrix

**Status:** decision recorded. **IEEE TAI selected 2026-12-12.** The anonymized
conversion master is [`paper/r15_tai_submission/`](../paper/r15_tai_submission/).
No manuscript has been submitted.
**Prepared:** 2026-12-11; updated 2026-12-12.
**Public base:** `83ff04c` (PR #5 merge); the venue branch merged at `d286f1a`
(PR #6, 2026-12-12); the repo-wide humanization merged at `57bf10b` (PR #8,
2026-12-12); the citation audit and correction merged at `89c34d5` and
`7593bc9` (PRs #11–#12); the variant archive merged at `6dbcae9` (PR #13).
**Manuscript:** `paper/r15_fidelity/main.pdf` (9 pages, IEEE TAI class).

> R15.5.4 venue selection and conversion are complete for IEEE TAI. This file
> records the comparison and the decision; the submission master is
> [`paper/r15_tai_submission/`](../paper/r15_tai_submission/). Submission,
> external review remain separate.
> The Phase 2 bibliography/wheel workstream merged at `2df38ad` (PR #10); it
> does not change the venue decision.

**Record note.** `publication/release_manifest.md` records `6dbcae9` (PR #13,
the variant archive merge) as the last verified public merge. The R15.5.4
conversion merged earlier at `d286f1a` (PR #6). The live tip can always be
checked with `git ls-remote origin main`.

## 1. Decision to make

Select the venue for the R15 manuscript, then convert the manuscript to that
venue's anonymized submission format. The choice is between:

1. **IEEE Transactions on Artificial Intelligence (TAI)**: the current
   template; broad AI audience; fastest conversion.
2. **IEEE Transactions on Neural Networks and Learning Systems (TNNLS)**: the
   strongest IEEE transactions brand in neural networks; higher significance
   bar.
3. **Transactions on Machine Learning Research (TMLR)**: the best fit for a
   rigorous trade-off/negative-result study; no fees; submissions reopen
   2027-01-04 after the December break.

IEEE TAI was selected on 2026-12-12. §9 preserves the original TMLR
recommendation and records why TAI was chosen as the speed/conversion route.

## 2. Manuscript profile

| Item | Value | Source |
| --- | --- | --- |
| Title | Physical and Counterfactual Fidelity of Distributed Causal Interventions in Physics-Informed Neural Networks | `main.tex` |
| Title length | 12 words | word count |
| Length | 9 pages | `pdfinfo` |
| Abstract | 183 words | `abstract.tex` (comments stripped; `\%` not treated as a comment) |
| Impact statement | 118 words | `impact.tex` |
| Keywords | 6 | `main.tex` |
| Figures | 6 | `figures/*.pdf` |
| Tables | 9 | `tables/*.tex` |
| Cited references | 9 (14 entries in `references.bib`) | `main.bbl`, `references.bib` |
| Current class | `IEEEtai.cls` | `main.tex` |
| Double-anonymous ready | **No** — author name and public GitHub URL are in the author block | `main.tex` |
| R15 preprint on arXiv | **No R15 posting found** | repository search |

The scientific profile is a pre-registered, artifact-heavy evaluation study:
three PDE families, six checkpoints per family, 108 aligners, a Burgers success,
a Poisson trade-off, an Allen--Cahn neutral result, and a derivative-aware
failure of field non-inferiority. The paper is rigorous and deliberately
does not claim universal superiority. That profile matters more than the
9-page length when judging venue fit.

## 3. Non-negotiable constraints

- No new experiments, endpoints, margins, seeds or cohorts. N=6 and seed 123
  remain primary; no Poisson expansion.
- No change to a claim, table, figure or frozen artifact. Conversion is
  formatting, anonymization and related-work expansion only.
- Keep `runs/` and `data/` untouched.
- The converted master must still be traceable to the same evidence matrix and
  the same verification receipt.
- No submission, author-account creation or fee payment without explicit
  approval.

## 4. Candidate screening

| Venue | Status | Reason |
| --- | --- | --- |
| IEEE TAI | **Shortlist** | Current template; broad AI scope; 10-page regular limit fits 9 pages; rolling submission. |
| IEEE TNNLS | **Shortlist** | Neural networks/learning systems scope; 10-page full-paper limit fits 9 pages; strongest IEEE brand on the shortlist. |
| TMLR | **Shortlist** | Explicitly correctness-over-significance; analysis/understanding papers in scope; no length limit or fees; fit for a trade-off result. |
| Neural Networks (Elsevier) | Backup, not verified | Plausible scope fit, but the current ScienceDirect author guide could not be accessed in this pass (HTTP 400/bot block). Do not score until verified. |
| Journal of Computational Physics | Screened out | Would require reframing as a numerical/physics contribution; reviewers would likely ask for a larger physics cohort than N=6. |
| SIAM Journal on Scientific Computing | Screened out | Numerical-analysis audience; the contribution is interpretability/evaluation, not a new discretization or solver. |
| Nature Machine Intelligence / Nature Communications | Screened out | Broad-significance bar and review time are mismatched to a focused N=6 trade-off study. |
| ICML / NeurIPS / ICLR | Screened out for this cycle | Conference cycles and page/rebuttal formats do not fit a 9-page journal study with 9 tables and extensive controls; TMLR is the better journal-style ML venue. |
| JMLR | Screened out | TMLR is the better fit for this length/profile; JMLR's bar and review queue add risk without a clear benefit. |

## 5. Verified requirements

All requirements below were read from the official pages listed in §13 on
2026-12-11. "Traditional" means the non-OA option; IEEE page charges are
voluntary except for mandatory over-length pages.

| Requirement | IEEE TAI | IEEE TNNLS | TMLR |
| --- | --- | --- | --- |
| Scope | Multidisciplinary AI theories, methodologies and applications | Theory, design and applications of neural networks and related learning systems | Understanding of computational/mathematical principles of learning; analysis and understanding of learning systems |
| Regular/full paper pages | 10 normal; +5 extra; max 15 | 10 normal; +5 extra; max 15 | Any length; justify unusual length |
| Over-length charge | US$200/page over 10 | US$200/page over 10 | None |
| Abstract | ≤250 words | Not stated on the author page | Not stated |
| Title | ≤15 words | Not stated | Not stated |
| Keywords | 3–6 | 4–5 recommended | Not stated |
| Impact statement | 100–150 words, mandatory | Not required | Broader Impact Statement only if significant harm risk |
| Review model | Double-anonymous; at least 2 reviewers; 3–4 usually assigned | Double-anonymous; at least 2 independent reviewers | Double-blind, open review on OpenReview; at least 3 reviewers |
| First-decision time | ~12 weeks average (official) | Not stated; no official average found | No fixed time; at least 3 reviews plus a 2-week recommendation period |
| APC (2027 submissions) | US$2,995 optional OA; traditional option | US$2,995 optional OA; traditional option | None |
| Other charges | US$110/page voluntary; US$200/page over 10 | US$110/page voluntary; US$200/page over 10 | None |
| ORCID / profiles | ORCID required | ORCID required | Active OpenReview profiles for all authors |
| Preprint policy | IEEE policy; check at submission | IEEE policy; check at submission | arXiv explicitly acceptable; submission must remain anonymized and must not link the named version |
| AI-text disclosure | Required in acknowledgements | Required in acknowledgements | LLM use allowed with author responsibility; no authorship |
| Current-manuscript compliance | 9/10 pages; 183/250 abstract; 12/15 title; 6/6 keywords; 118/150 impact | 9/10 pages; keywords need trimming from 6 to 5 | Length unconstrained; needs style conversion and anonymization |

**TMLR calendar constraint.** The official TMLR home page states that TMLR is on
its annual December break and submissions reopen on **2027-01-04**. A TMLR
submission cannot happen before then.

## 6. Fit evidence

The scores in §7 rest on the venues' own wording.

**IEEE TAI.** The scope is "a multidisciplinary journal publishing papers on
theories and methodologies of Artificial Intelligence. Applications of
Artificial Intelligence are also considered." The author instructions also say
the impact statement is "taken seriously" and a thin or abstract-copying
statement "may get returned to you without review." This is a reasonable home
for an interpretability/evaluation paper, but the broad-readership and
impact-statement requirements raise the desk-rejection risk for a technically
dense, single-author N=6 study.

**IEEE TNNLS.** The scope is "the theory, design, and applications of neural
networks and related learning systems." Full papers must be "novel
contributions of archival nature" and "not of incremental nature," with a
"well-founded and conclusive treatment of a problem." The paper is a
well-founded treatment of a narrow question, but the contribution is an
evaluation/insight, not a new learning system. That is the main fit risk.

**TMLR.** The scope explicitly includes "experimental and/or theoretical
studies yielding new insight into the design and behavior of learning in
intelligent systems" and "new approaches for analysis, visualization, and
understanding of artificial or biological learning systems." The acceptance
criteria say papers should be accepted if they meet the criteria "even if the
contribution or significance of the work is modest," and that significance
"should not be used as a reason to reject work that isn't considered
'significant' or 'impactful'." This is the closest match to the R15 paper's
actual contribution: a careful, pre-registered dissociation result with a
trade-off and artifact evidence.

## 7. Weighted comparison

Scores are 1 (poor) to 5 (excellent). Weights reflect this project's stated
priorities: fit and review culture first, then prestige, time and cost.

| Criterion | Weight | IEEE TAI | IEEE TNNLS | TMLR |
| --- | ---: | ---: | ---: | ---: |
| Fit to contribution and audience | 25% | 4 | 4 | 5 |
| Review culture / acceptance risk | 20% | 3 | 4 | 5 |
| Conversion effort (higher = easier) | 10% | 5 | 4 | 4 |
| Cost (higher = cheaper) | 10% | 4 | 4 | 5 |
| Time to decision (higher = faster) | 15% | 4 | 3 | 3 |
| Prestige / recognition | 20% | 4 | 5 | 4 |
| **Weighted total** | **100%** | **3.90** | **4.05** | **4.40** |

**Sensitivity.** TMLR leads under the default weights. If prestige is weighted
at about 40% of the total and fit at 10%, TNNLS ties TMLR at 4.30; above that,
TNNLS overtakes it. TAI never leads under these scores because its fit and
review-culture scores are lower, but it is the fastest and lowest-conversion
option.

## 8. Venue narratives

### IEEE TAI

**Strengths.** The manuscript is already in `IEEEtai.cls`; it meets the title,
abstract, keyword and impact-statement limits; 9 pages is under the 10-page
normal limit; submissions are rolling; the IEEE brand is broadly recognized.
The impact statement already exists and is 118 words.

**Risks.** TAI's editors explicitly evaluate the impact statement and
broad-readership accessibility. The current abstract is dense with PDE,
derivative-error, non-inferiority and sign-test language; the abstract, impact
statement, introduction and conclusion would need an accessibility pass. The double-anonymous conversion is
mandatory and the public GitHub link must be removed. An optional OA APC of
US$2,995 applies only if OA is chosen.

**When to choose it.** The author wants an IEEE-branded journal, wants to
submit before the end of 2026, and is willing to rewrite the abstract,
introduction and conclusion for a broader AI readership.

### IEEE TNNLS

**Strengths.** The strongest IEEE transactions brand on the shortlist; the
scope explicitly covers neural networks and learning systems; 9 pages fits the
10-page full-paper limit; double-anonymous review with at least two
independent reviewers.

**Risks.** The full-paper bar emphasizes archival, non-incremental novelty and
a conclusive treatment. The paper's contribution is an evaluation and a
dissociation finding, not a new architecture or training method. A TNNLS
submission would benefit from a sharper "what this teaches us about learning
systems" framing and a fuller related-work section. The review is likely
slower and less predictable than TAI's stated 12-week average.

**When to choose it.** The author prioritizes the strongest IEEE transactions
brand and is willing to reframe the introduction and wait for a tougher review.

### TMLR

**Strengths.** The best scope and acceptance-criteria match: analysis and
understanding of learning systems, correctness over subjective significance,
and explicit acceptance of modest-significance work. No page limit or fees;
CC BY 4.0 matches the repository licence; flexible length allows the related
work to grow without page charges; artifacts and code fit TMLR's reproducibility
culture.

**Risks.** Submissions are closed until 2027-01-04. Review is public on
OpenReview and requires at least three reviewers plus a two-week recommendation
period, so the timeline is less predictable. The submission becomes publicly
visible on OpenReview once review begins, even if it is later rejected; that is
a real difference from IEEE's confidential review. Double-blind compliance is
strict: the PDF and supplementary material must be anonymized, and the named
GitHub repository or a named arXiv version must not be linked. A rejection is
public, which may matter if the author later submits elsewhere.

**When to choose it.** The author wants the best fit for a rigorous trade-off
result, values open review and zero cost, and can wait until January 2027.

## 9. Recommendation and decision

**Decision (2026-12-12): IEEE TAI.** The author selected TAI, the
speed/conversion option, to use the existing class and a rolling submission
instead of waiting for TMLR's 2027-01-04 reopening. The anonymized master is at
[`paper/r15_tai_submission/`](../paper/r15_tai_submission/). The TMLR
recommendation below is retained as the scientific-fit record; it was not
overridden on the merits.

**Primary recommendation (2026-12-11): TMLR.** It is the only shortlisted venue whose official acceptance
criteria explicitly say that modest significance should not be a rejection
reason. The paper's value is the dissociation between physical consistency and
counterfactual fidelity, not a new state of the art; TMLR is built to evaluate
exactly that kind of claim. The absence of fees and page
limits also lets the related work grow from 9 cited references to a
journal-appropriate set without a financial penalty.

**Fallback: IEEE TAI.** If the author wants to submit before 2027-01-04, wants
an IEEE-branded journal, or prefers a traditional subscription option, TAI is
the lowest-conversion path: the class is already correct and the title,
abstract, keywords and impact statement are within the stated limits. The
required work is anonymization plus an accessibility rewrite, not a scientific
change.

**Stretch: IEEE TNNLS.** Choose TNNLS only if the IEEE transactions brand is
the dominant criterion and the author is willing to sharpen the learning-systems
framing and accept a higher significance bar. Do not choose it merely because
it is the most prestigious option on the list; the fit risk is real.

**Not recommended for this cycle:** Journal of Computational Physics, SIAM
Journal on Scientific Computing, Nature Machine Intelligence/Nature
Communications, and the major ML conferences. Each would require either a
different contribution or a timeline/format that does not match the frozen
manuscript.

## 10. Conversion checklist

**Conversion status (2026-12-12).** The IEEE TAI master is at
[`paper/r15_tai_submission/`](../paper/r15_tai_submission/). Completed:
scientific freeze, anonymization, accessibility rewrite, related-work expansion
to 31 verified cited references, citation audit, class and limit checks,
bibliography metadata correction, and the evidence-invariance check. Open:
anonymous artifact route, AI-text disclosure, external similarity check,
ORCID, business model, portal upload and the IEEE sample-manuscript question.

### Common to all venues

- [x] Freeze scientific content: no claim, endpoint, margin, seed, cohort,
      table, figure or evidence change.
- [x] Anonymize the PDF: remove the author name, thanks, affiliation and the
      public GitHub URL; use third-person self-citations; remove identifying
      metadata from figures and supplementary files.
- [ ] Provide an anonymized artifact route (for example an anonymous mirror) or
      state that code/artifacts will be released upon acceptance. Do not link
      the named repository in the anonymized submission.
- [x] Expand the related work from 9 cited references to 31 verified cited
      references (all 31 bibliography entries are now cited and audited).
      This is manuscript refinement, not a claim change.
- [ ] Confirm the AI-text disclosure position and add the required statement if
      applicable.
- [ ] Run a similarity check against the public repository, the v4.3 manuscript
      and any preprint.
- [x] Re-run the R15 build and grounding checks after conversion.
- [ ] Keep the R15-specific environment lock on the R15.6 checklist; it is not
      a venue-selection blocker.

### IEEE TAI

- [x] Keep `IEEEtai.cls`.
- [x] Check the source manuscript at 12/15 title, 183/250 abstract, 118/150
      impact, 6/6 keywords and 9/10 pages; check the converted master at
      12/15 title, 209/250 abstract, 122/150 impact, 6/6 keywords and 10/10
      pages.
- [x] Rewrite the abstract, impact statement, introduction and conclusion for
      broad AI accessibility without changing claims or numbers.
- [ ] Keep the similarity index under 20%; TAI applies a straight-reject
      threshold above 20%.
- [ ] Choose traditional or OA; if OA, budget US$2,995 (2027) and check
      discounts.
- [ ] Submit via the IEEE Author Portal; prepare separate figure files.
- [ ] Confirm the IEEE TAI sample-manuscript redistribution question before any
      public release announcement (it is not a submission blocker).

### IEEE TNNLS

- [ ] Switch to the IEEE transactions/journal template.
- [ ] Check pages 9/10 and trim keywords from 6 to 5.
- [ ] Reframe the introduction for a neural networks/learning systems audience;
      make the "what this teaches us about learning systems" contribution
      explicit.
- [ ] Double-anonymous conversion and ORCID for all authors.
- [ ] Choose traditional or OA; if OA, budget US$2,995 (2027).

### TMLR

- [ ] Switch to the TMLR style file.
- [ ] Anonymize the PDF and the supplementary ZIP; remove the named GitHub link
      and any named arXiv link.
- [ ] Create/complete OpenReview profiles for all authors.
- [ ] Submit on or after 2027-01-04.
- [ ] No APC; CC BY 4.0; include a short Broader Impact Statement only if the
      work carries a significant risk of harm (it does not appear to).
- [ ] Confirm the TMLR originality/reuse policy against the v4.3 manuscript and
      any preprint, including whether the v4.3 manuscript is under review at an
      archival venue with overlapping text, figures or results. The R15 study
      is separate; the R14/R11 evidence is unpublished; arXiv overlap is
      explicitly acceptable if the TMLR submission stays anonymized.

## 11. Timeline scenarios

These are estimates, not guarantees. The only official number is TAI's ~12-week
average to first decision.

| Venue | Earliest submission | Likely first decision | Notes |
| --- | --- | --- | --- |
| IEEE TAI | Now (rolling) | ~March 2027 at the official average | 15/30-day revision windows; possible acceptance mid-2027. |
| IEEE TNNLS | Now (rolling) | Likely later than TAI; no official average found | Higher significance bar; possible acceptance late 2027. |
| TMLR | 2027-01-04 | ~April–June 2027 | At least 3 reviews plus a 2-week recommendation period; publication rolling after acceptance. |

If the priority is a decision in the first half of 2027, TAI is the safest
schedule. If the priority is the best scientific home, TMLR is worth the extra
three weeks before submission and the less predictable review. The 2026-12-12
decision selects the TAI row.

## 12. Open decisions

1. **Primary venue — resolved 2026-12-12: IEEE TAI.** TMLR and TNNLS remain
   fallback alternatives only if TAI is rejected before submission.
2. **Submission timing — open.** TAI is rolling. Choose a target date; the TMLR
   2027-01-04 reopening is no longer a gating constraint.
3. **IEEE business model — open.** Traditional (no APC, voluntary page charges)
   or OA (US$2,995 in 2027; check institutional discounts).
4. **Preprint strategy — open.** The R15 paper is not currently on arXiv. All
   three venues permit preprint overlap in principle, but the anonymized
   submission must not link a named version. Decide whether to post before or
   after the first decision.
5. **Related-work expansion — resolved for the master.** 31 verified cited
   references, with a per-entry audit in `publication/citation_audit.csv` and a
   claim-to-citation map in `publication/citation_claim_map.md`. Further
   expansion is optional and must not change claims or results.
6. **IEEE TAI asset question — open.** The sample-manuscript redistribution
   issue from R15.5.3 remains unresolved; resolve it before a public release
   announcement, not necessarily before submission.
7. **R15 environment lock — open.** The R15-specific lock from R15.5.3 remains
   open; close it before R15.5.5 external review and R15.6.
8. **External review — next.** R15.5.5 follows the conversion in the plan;
   decide whether to run a mock review before portal upload.

## 13. Verification log

Official pages accessed 2026-12-11:

| Source | What was verified |
| --- | --- |
| `https://cis.ieee.org/publications/ieee-transactions-on-artificial-intelligence/information-for-authors-tai` | TAI scope, double-anonymous policy, page limits, abstract/title/keyword/impact limits, APC, page charges, submission requirements |
| `https://cis.ieee.org/publications/ieee-transactions-on-artificial-intelligence/review-process` | TAI reviewer count, ~12-week average first decision, revision windows, 20% similarity threshold |
| `https://cis.ieee.org/publications/t-neural-networks-and-learning-systems/tnnls` | TNNLS scope, double-anonymous policy, ORCID, format, APC, page charges |
| `https://cis.ieee.org/publications/t-neural-networks-and-learning-systems/tnnls-types-of-contributions` | TNNLS full-paper vs. brief-paper criteria and minimum two-reviewer process |
| `https://cis.ieee.org/publications/t-neural-networks-and-learning-systems/tnnls-page-charges` | TNNLS 10-page normal limit, 15-page maximum, US$200/page over-length charge |
| `https://jmlr.org/tmlr/` | TMLR scope, December break, submissions reopen 2027-01-04 |
| `https://jmlr.org/tmlr/author-guide.html` | TMLR any-length policy, double-blind review, CC BY 4.0, supplementary rules, arXiv policy |
| `https://jmlr.org/tmlr/acceptance-criteria.html` | TMLR correctness-over-significance criteria and "interest" standard |
| `https://jmlr.org/tmlr/editorial-policies.html` | TMLR scope, originality/reuse policy, at least three reviewers, no fees, quotas |

Search limitations: the web-search endpoint returned HTTP 402 and the
ScienceDirect author guides for Neural Networks and the Journal of
Computational Physics returned HTTP 400/bot blocks. Those two venues are
therefore listed as unverified backups/screen-outs, not scored.

Local counts: title/abstract/impact word counts and section word counts were
computed from the `83ff04c` tree; page count from `pdfinfo`; cited-reference
count from `main.bbl`; bibliography-entry count from `references.bib`. The
source abstract is **183** words, not 171: an earlier count stripped the rest of
a line at `\%`, which is an escaped percent sign, not a LaTeX comment. The
converted master was checked on 2026-12-12 with
`scripts/check_r15_tai_submission.py`: 10 pages, 12/15 title, 209/250 abstract,
122/150 impact, 6/6 keywords, anonymized sources and PDF, byte-identical
tables, figures, supplementary files, evidence matrix and run inventory, and
unchanged numeric tokens and source citations. The 31 references were audited
against publisher, proceedings, JMLR or arXiv records; see
`publication/citation_audit.csv`. A prose humanization pass on
2026-12-12 removed AI-style staging and inflated phrasing; it did not change
claims, numbers or citations.

## 14. What this document does not do

- It does not submit, create an author account, or pay a fee.
- It does not change `paper/r15_fidelity/` prose, claims, tables, figures or
  evidence.
- It records the 2026-12-12 IEEE TAI selection and the conversion master; it
  does not claim that the manuscript was submitted, reviewed or accepted.
- It does not change the frozen v4.3 manuscript, the Phase 2 branch, or any
  `runs/` or `data/` artifact.
