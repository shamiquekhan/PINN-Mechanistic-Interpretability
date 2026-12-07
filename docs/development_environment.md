# Research development environment

This document records the optional Repowise + gstack + Agentic Awesome Skills
(AAS) setup for this repository. It does not replace `AGENTS.md`; the research
protocol remains authoritative.

## Current status (2026-12-08)

| Component | Status |
| --- | --- |
| git | installed (2.53.0) |
| python3 | installed (3.14.4); research interpreter is `/home/shamique/anaconda3/bin/python` |
| gh | installed (2.46.0); this version has no `gh skill` command |
| node | installed (v24.16.0) |
| uv | installed (0.13.13) |
| bun | installed (1.4.5) |
| repowise | installed (0.63.0) |
| gstack | installed for OpenCode (1.109.0.0, experimental tier) |
| AAS | 7 curated skills copied from `v21.12.0` |
| Repowise index | 735 files, 1,404 symbols, 166 code-generated pages |
| `.agents/skills` | populated; see `ATTRIBUTION.md` |
| OpenCode skill links | `~/.config/opencode/skills/aas-*` symlink the seven AAS skills |

`scripts/check_research_env.sh` reports the same information without changing
anything.

## Optional setup commands

These are the documented commands from the setup guide. Run them only after
reviewing the side effects.

```bash
# uv
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc

# Repowise (minimal, no model/editor/hook side effects)
uv tool install repowise
repowise init --yes --no-prose --no-editor-setup --no-hook
repowise config set mcp.tools standard

# gstack (after installing Bun)
curl -fsSL https://bun.sh/install | bash
source ~/.bashrc
git clone --single-branch --depth 1 https://github.com/garrytan/gstack.git ~/src/gstack
cd ~/src/gstack && ./setup --host codex
./setup --host codex --add-include build-check
```

AAS was installed by cloning `sickn33/agentic-awesome-skills` at tag
`v21.12.0` and copying the seven reviewed skill folders into `.agents/skills/`.
The installed `gh` 2.46.0 does not provide `gh skill`. Attribution and licenses
are in `.agents/skills/ATTRIBUTION.md`, `LICENSE` and `LICENSE-CONTENT`.

## MCP / agent note

Repowise is wired for OpenCode through `opencode.jsonc` (standard MCP
profile, 10 tools). The config uses `repowise mcp` in the workspace root,
so it is portable; if the host starts MCP outside the repo root, replace
with the absolute repo path. The MCP server was started before the index was
built, so the current host session reports no index; restart the host or
reconnect the MCP server to pick it up. The CLI already works:
`repowise ask`, `repowise context`, `repowise doctor`.

## Worktrees

For independent R13 streams, prefer a worktree from the frozen R12 commit:

```bash
git worktree add ../pinn-r13-autograd -b r13/autograd-audit 83e54e5
```

Do not let multiple agents write to the same `runs/` directory.

## Verification

```bash
bash scripts/check_research_env.sh
python scripts/check_r13_grounded.py
python scripts/final_repo_audit.py
```

## Captured scientific environment (2026-12-07)

Machine-readable record:
`runs/r13_physics_fidelity/manifests/environment.json`.

| Item | Value |
| --- | --- |
| Python | 3.13.9 (Anaconda) |
| PyTorch | 2.6.0+cu124 |
| CUDA | 12.4 |
| cuDNN | 90100 |
| NumPy / SciPy / scikit-learn | 2.5.3 / 1.18.1 / 1.7.2 |
| GPU | NVIDIA GeForce GTX 1650, 4 GB, driver 595.99.02 |
| OpenCode | v2.4.5 |
| Repowise | 0.63.0 |
| uv / Bun | 0.13.13 / 1.4.5 |
| gstack source | commit `197eb19` |
| AAS source | commit `4f10067` (tag `v21.12.0`) |

The scientific interpreter is `/home/shamique/anaconda3/bin/python`; the
repository `.venv` does not contain PyTorch. The environment capture is
regenerated with `python scripts/capture_environment.py`.
