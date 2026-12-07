#!/usr/bin/env bash
# Non-destructive research-environment check.
# Reports what is installed and what the optional setup guide still needs.
set -u
export PATH="$HOME/.local/bin:$HOME/.bun/bin:$PATH"
echo "== core =="
for cmd in git python3 gh node npm uv bun repowise; do
  if command -v "$cmd" >/dev/null 2>&1; then
    printf "%-12s %s\n" "$cmd" "$("$cmd" --version 2>&1 | head -1)"
  else
    printf "%-12s MISSING\n" "$cmd"
  fi
done
echo
printf "%-12s %s\n" "gstack" "$([ -x "$HOME/src/gstack/bin/gstack-doctor" ] && echo "installed ($HOME/src/gstack)" || echo MISSING)"
echo
echo "== agent integration =="
if command -v repowise >/dev/null 2>&1; then
  repowise agents 2>/dev/null || true
else
  echo "repowise not installed; see docs/development_environment.md"
fi
echo
echo "== repowise index =="
if [ -d .repowise ]; then
  du -sh .repowise 2>/dev/null || true
else
  echo "no .repowise index; run repowise init --yes --no-prose --no-editor-setup --no-hook"
fi
echo
echo "== project skills =="
if [ -d .agents/skills ]; then
  find .agents/skills -maxdepth 2 -name SKILL.md -print
else
  echo "no .agents/skills directory"
fi
echo
echo "This script does not install or modify anything."
