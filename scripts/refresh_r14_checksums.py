#!/usr/bin/env python3
"""Verify R14 checksums, or write an explicit candidate manifest.

Default (``--check``) hashes the current R14 files and compares them with the
committed checksum manifest.  Nothing is written.  ``--write`` requires an
explicit ``--output`` path and refuses to overwrite frozen evidence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from audit_io import ProtectedPathError, write_json, write_text

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs" / "r14_replication"
SKIP = {"checksums.sha256", "manifest.json"}


def _files(exclude=()) -> list[Path]:
    excluded = {Path(p).resolve() for p in exclude if p}
    return sorted(
        p for p in RUNS.rglob("*")
        if p.is_file() and p.name not in SKIP
        and "__pycache__" not in p.parts
        and p.resolve() not in excluded
    )


def _lines(files: list[Path]) -> str:
    return "\n".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  "
        f"{p.relative_to(ROOT).as_posix()}" for p in files) + "\n"


def _parse(path: Path) -> dict[str, str]:
    rows = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        digest, rel = line.split(None, 1)
        rows[rel.strip()] = digest
    return rows


def check() -> int:
    checksum_path = RUNS / "checksums.sha256"
    if not checksum_path.exists():
        print(f"FAIL missing checksum manifest: {checksum_path}")
        return 1
    expected = _parse(checksum_path)
    files = _files()
    actual = {
        p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in files
    }
    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    mismatched = sorted(
        rel for rel in set(expected) & set(actual) if expected[rel] != actual[rel])
    if missing or extra or mismatched:
        for rel in missing:
            print(f"MISSING {rel}")
        for rel in mismatched:
            print(f"MISMATCH {rel}")
        for rel in extra:
            print(f"EXTRA {rel}")
        print(f"FAIL R14 checksums: {len(missing)} missing, "
              f"{len(mismatched)} mismatched, {len(extra)} extra")
        return 1
    print(f"OK R14 checksums: {len(expected)} entries")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true",
                      help="verify existing checksums (default)")
    mode.add_argument("--write", action="store_true",
                      help="write a candidate checksum manifest")
    parser.add_argument("--output", help="candidate checksum manifest path")
    parser.add_argument("--manifest-output",
                        help="optional candidate JSON manifest path")
    parser.add_argument("--force", action="store_true",
                        help="allow overwriting an existing non-protected output")
    args = parser.parse_args(argv)

    if not args.write and (args.output or args.manifest_output):
        parser.error("--output/--manifest-output require --write")
    if args.write:
        if not args.output:
            parser.error("--write requires --output")
        def _rooted(value):
            if not value:
                return None
            path = Path(value).expanduser()
            return path if path.is_absolute() else ROOT / path
        files = _files(exclude=(_rooted(args.output), _rooted(args.manifest_output)))
        try:
            path = write_text(ROOT, args.output, _lines(files), force=args.force)
            if args.manifest_output:
                man_path = RUNS / "manifest.json"
                manifest = json.loads(man_path.read_text()) if man_path.exists() else {}
                rels = [p.relative_to(ROOT).as_posix() for p in files]
                manifest.update({
                    "campaign": "r14_replication",
                    "r14_2_status": "burgers independent-checkpoint campaign",
                    "files": rels,
                    "n_files": len(files),
                })
                write_json(ROOT, args.manifest_output, manifest, force=args.force)
        except (ProtectedPathError, FileExistsError) as exc:
            print(f"ERROR {exc}", file=sys.stderr)
            return 2
        print(f"wrote {len(files)} checksums to {path}")
        return 0

    return check()


if __name__ == "__main__":
    raise SystemExit(main())
