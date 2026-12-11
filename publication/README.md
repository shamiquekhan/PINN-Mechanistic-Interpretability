# Publication evidence package

This directory is the release and provenance bridge for the repository's two
separate manuscripts: the frozen v4.3 SAE/PCA campaign and the R15
fidelity/DAS study. It contains no hand-entered result numbers: every
quantitative value must be regenerated from a committed artifact. The
repository-wide claim map is [`docs/paper_repository_map.md`](../docs/paper_repository_map.md).

Files:

- `release_manifest.md` — canonical identity, environment, verification
  receipt and open release decisions.
- `test_denominator.md` — test collection scopes, disjoint-layer union and
  CPU/CUDA pass counts; explains the historical 171-test receipt.
- `evidence_ledger.csv` — claim -> experiment -> artifact -> status.
- `claim_to_artifact.csv` — manuscript section -> claim -> artifact.
- `frozen_commit.txt` — frozen baseline and R11 code commit.
- `statistical_decisions.md` — preregistered analysis choices.
- `reproduction_instructions.md` — exact commands.
- `dependency_licences.md`, `dependency_versions.csv` — runtime dependency
  and licence provenance.
- `third_party_assets.md` — third-party redistribution register (R15.5.3).

The frozen v4.3 numbers remain authoritative for the historical campaign.
R11 is a new registered extension; its results do not silently replace
Stage 5/8/R7 artifacts. The R15 manuscript is a separate study and is not the
evidence base for the v4.3 paper, or vice versa.
