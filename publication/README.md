# Publication evidence package

This directory is the bridge between the frozen v4.3 campaign and the R11
causal-alignment extension. It contains no hand-entered result numbers:
every quantitative value must be regenerated from a committed artifact.

Files:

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
Stage 5/8/R7 artifacts.
