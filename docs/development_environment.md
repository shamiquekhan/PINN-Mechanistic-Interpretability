# Research development environment

This document records the optional Repowise + gstack + Agentic Awesome Skills
(AAS) setup for this repository. It does not replace `AGENTS.md`; the research
protocol remains authoritative.

## Current status (2026-12-07)

| Component | Status |
| --- | --- |
| git | installed (2.53.0) |
| python3 | installed (3.14.4); research interpreter is `/home/shamique/anaconda3/bin/python` |
| gh | installed (2.46.0); this version has no `gh skill` command |
| node | installed (v24.16.0) |
| uv | not installed |
| bun | not installed |
| repowise | not installed |
| `.agents/skills` | not yet populated |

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

AAS installation on this machine requires either a newer `gh` with
`gh skill`, or a manual clone of
`sickn33/agentic-awesome-skills` at a pinned release. The recommended
project-scope skills are listed in `.agents/skills/README.md`.

## MCP / agent note

Repowise's documented integrations target Codex and Claude Code. This session
is not one of those hosts. Use Repowise through its CLI (`repowise overview`,
`repowise context`, etc.) unless a compatible MCP transport is configured.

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
