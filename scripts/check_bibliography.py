#!/usr/bin/env python3
"""Bibliography integrity gate for the manuscript tree.

An active manuscript is any ``references.bib`` under ``paper/`` that sits next
to a ``main.tex``. For each manuscript the gate:

* fails on placeholder text in the ``.bib`` or a committed ``.bbl``;
* runs a fresh LaTeX + BibTeX pass in a temporary copy of ``paper/``;
* fails on BibTeX warnings, missing entries, or an empty bibliography;
* if the ``.bbl`` is tracked, fails when a freshly generated bibliography
  differs from the committed one (ignoring line wrapping and formatting).

R11's ``.bbl`` is intentionally untracked by ``paper/r11_focused/.gitignore``,
so only its ``.bib`` and generated bibliography are checked. Its tracked PDF is
rebuilt by the publication workflow through this same LaTeX + BibTeX pass.
"""
from __future__ import annotations

import difflib
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAPER = ROOT / "paper"

PLACEHOLDER_PATTERNS = (
    re.compile(r"\bPLACEHOLDER\b", re.IGNORECASE),
    re.compile(r"\bPhysSAE authors\b", re.IGNORECASE),
    re.compile(r"\bP\. authors\b", re.IGNORECASE),
    re.compile(r"\bunknown author\b", re.IGNORECASE),
    re.compile(r"author\s*=\s*\{\s*\}", re.IGNORECASE),
)

BIBTEX_FAILURES = (
    "Warning--",
    "I couldn't open database file",
    "I didn't find a database entry",
    "Illegal, another",
    "Repeated entry",
    "error message",
)


def placeholders(text: str) -> list[str]:
    return [pattern.pattern for pattern in PLACEHOLDER_PATTERNS if pattern.search(text)]


def semantic_bbl(text: str) -> str:
    """Reduce a bibliography to its words so formatting changes do not matter."""
    lines = [line for line in text.splitlines() if not line.lstrip().startswith("%")]
    text = "\n".join(lines)
    text = re.sub(r"\\[a-zA-Z@]+\*?(?:\[[^\]]*\])?", " ", text)
    text = text.replace("{", " ").replace("}", " ")
    text = re.sub(r"[^A-Za-z0-9]+", " ", text)
    return " ".join(text.lower().split())


def run(command: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, cwd=cwd, text=True, capture_output=True)


def tracked(relative: Path) -> bool:
    result = subprocess.run(
        ["git", "ls-files", "--error-unmatch", str(relative)],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    return result.returncode == 0


def check_manuscript(bib: Path, workdir: Path) -> list[str]:
    relative = bib.parent.relative_to(PAPER)
    label = "v4.3" if relative == Path(".") else relative.as_posix()
    errors: list[str] = []
    bib_text = bib.read_text(errors="replace")
    found = placeholders(bib_text)
    if found:
        errors.append(f"{label}: placeholder markers in {bib.relative_to(ROOT)}: {found}")

    committed_bbl = bib.with_name("main.bbl")
    if committed_bbl.exists():
        found = placeholders(committed_bbl.read_text(errors="replace"))
        if found:
            errors.append(
                f"{label}: placeholder markers in {committed_bbl.relative_to(ROOT)}: {found}"
            )

    for stale in ("main.aux", "main.bbl", "main.blg", "main.out"):
        (workdir / stale).unlink(missing_ok=True)

    latex = run(
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
        cwd=workdir,
    )
    if latex.returncode != 0:
        tail = "\n".join(latex.stdout.splitlines()[-25:])
        return errors + [f"{label}: pdflatex failed\n{tail}"]

    bibtex = run(["bibtex", "main"], cwd=workdir)
    output = bibtex.stdout + bibtex.stderr
    if bibtex.returncode != 0:
        errors.append(f"{label}: bibtex failed\n{output.strip()}")
    for marker in BIBTEX_FAILURES:
        if marker in output:
            errors.append(f"{label}: bibtex reported {marker!r}\n{output.strip()}")
            break

    generated = workdir / "main.bbl"
    if not generated.exists() or "\\bibitem" not in generated.read_text(errors="replace"):
        errors.append(f"{label}: generated bibliography is missing or empty")
    else:
        found = placeholders(generated.read_text(errors="replace"))
        if found:
            errors.append(f"{label}: placeholder markers in generated .bbl: {found}")

        relative_bbl = committed_bbl.relative_to(ROOT)
        if tracked(relative_bbl):
            committed = semantic_bbl(committed_bbl.read_text(errors="replace"))
            rebuilt = semantic_bbl(generated.read_text(errors="replace"))
            if committed != rebuilt:
                diff = "\n".join(
                    difflib.unified_diff(
                        committed_bbl.read_text(errors="replace").splitlines(),
                        generated.read_text(errors="replace").splitlines(),
                        fromfile=str(relative_bbl),
                        tofile="fresh bibtex output",
                        lineterm="",
                    )
                )
                errors.append(
                    f"{label}: committed .bbl is stale; rebuild the manuscript\n{diff}"
                )

    if errors:
        return errors
    if tracked(committed_bbl.relative_to(ROOT)):
        print(f"OK   {label:<14} {committed_bbl.relative_to(ROOT)} is current")
    else:
        print(f"OK   {label:<14} {bib.relative_to(ROOT)} generates a valid bibliography (untracked .bbl)")
    return []


def main() -> int:
    manuscripts = sorted(
        bib
        for bib in PAPER.glob("**/references.bib")
        if (bib.parent / "main.tex").exists()
    )
    if not manuscripts:
        print("FAIL no active manuscripts found under paper/")
        return 1

    with tempfile.TemporaryDirectory(prefix="pinn-bibliography-") as tmp:
        copied = Path(tmp) / "paper"
        shutil.copytree(PAPER, copied)
        errors: list[str] = []
        for bib in manuscripts:
            relative = bib.parent.relative_to(PAPER)
            workdir = copied / relative
            errors.extend(check_manuscript(bib, workdir))

    if errors:
        print("\nBibliography integrity: FAIL")
        for error in errors:
            print(f"\n{error}")
        return 1
    print("\nBibliography integrity: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
