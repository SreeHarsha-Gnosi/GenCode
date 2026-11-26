from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Iterator

DEFAULT_IGNORES = [".git", "node_modules", "dist", "build", ".next", "coverage", ".venv", "__pycache__"]


def glob_to_regex(pattern: str) -> re.Pattern[str]:
    """Turn a glob (supports *, ?, **) into a regex for relative, forward-slash paths."""
    p = pattern.replace("\\", "/")
    out = ""
    i = 0
    while i < len(p):
        c = p[i]
        if c == "*":
            if p[i + 1 : i + 2] == "*":
                # "**" matches across path segments (including none)
                i += 1
                if p[i + 1 : i + 2] == "/":
                    i += 1
                out += "(?:.*/)?"
            else:
                out += "[^/]*"
        elif c == "?":
            out += "[^/]"
        else:
            out += re.escape(c)
        i += 1
    return re.compile(f"^{out}$")


@dataclass
class WalkEntry:
    abs_path: str
    rel_path: str
    is_directory: bool


def walk(
    root: str,
    max_depth: float = float("inf"),
    include_hidden: bool = False,
    ignores: list[str] | None = None,
) -> Iterator[WalkEntry]:
    """Depth-first walk yielding files and directories, sorted by name."""
    ignores = DEFAULT_IGNORES if ignores is None else ignores

    def recurse(directory: str, depth: int) -> Iterator[WalkEntry]:
        try:
            entries = sorted(os.scandir(directory), key=lambda e: e.name.lower())
        except OSError:
            return
        for entry in entries:
            if entry.name in ignores:
                continue
            if not include_hidden and entry.name.startswith("."):
                continue
            abs_path = os.path.join(directory, entry.name)
            rel_path = os.path.relpath(abs_path, root).replace(os.sep, "/")
            is_dir = entry.is_dir()
            yield WalkEntry(abs_path, rel_path, is_dir)
            if is_dir and depth < max_depth:
                yield from recurse(abs_path, depth + 1)

    yield from recurse(root, 1)


def resolve_path(p: object) -> str:
    return os.path.abspath(os.path.join(os.getcwd(), str(p)))
