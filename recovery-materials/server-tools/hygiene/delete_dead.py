#!/usr/bin/env python3
"""Delete the verified-dead spans listed in plan.json from one source tree.

usage: delete_dead.py <source-root> <plan.json> [--dry-run]

plan.json: {"spans": [{"file": "src/...py", "start": a, "end": b, "what": "..."}],
            "files": ["src/...py"], "imports": [{"file": ..., "line": n, "names": [...]}]}
The blank gap left behind is the larger of the gaps around the span (the gap
before it when a comment header precedes it; none at end of file). Each file
must still parse.
"""
import ast
import json
import sys
from pathlib import Path


def drop_names(line, names):
    """Remove names from a one-line `from x import a, b` statement; None if nothing is left."""
    head, _, tail = line.partition(" import ")
    kept = [n.strip() for n in tail.strip("()\n ").split(",") if n.strip() and n.strip() not in names]
    return f"{head} import {', '.join(kept)}" if kept else None


def main():
    root, plan = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text())
    dry = "--dry-run" in sys.argv
    by_file = {}
    for span in plan["spans"]:
        by_file.setdefault(span["file"], []).append(span)
    removed = 0
    for rel, spans in sorted(by_file.items()):
        path = root / rel
        lines = path.read_text().splitlines(keepends=True)
        before = len(lines)
        for imp in plan.get("imports", []):
            if imp["file"] == rel:
                new = drop_names(lines[imp["line"] - 1], set(imp["names"]))
                lines[imp["line"] - 1] = "" if new is None else new + "\n"
        for span in sorted(spans, key=lambda s: -s["start"]):
            s, e = span["start"] - 1, span["end"]
            b = a = 0
            while s - b > 0 and not lines[s - b - 1].strip():
                b += 1
            while e + a < len(lines) and not lines[e + a].strip():
                a += 1
            if e + a == len(lines):
                gap = 0
            elif s - b > 0 and lines[s - b - 1].lstrip().startswith("#"):
                gap = b
            else:
                gap = max(a, b)
            lines[s - b:e + a] = ["\n"] * gap
        text = "".join(lines)
        ast.parse(text, rel)
        print(f"{rel}: {before} -> {len(lines)} lines (-{before - len(lines)})")
        removed += before - len(lines)
        if not dry:
            path.write_text(text)
    for rel in plan.get("files", []):
        count = len((root / rel).read_text().splitlines())
        print(f"{rel}: deleted ({count} lines)")
        removed += count
        if not dry:
            (root / rel).unlink()
            for cache in (root / rel).parent.glob(f"__pycache__/{Path(rel).stem}.*.pyc"):
                cache.unlink()
    print("total removed lines", removed)


if __name__ == "__main__":
    main()
