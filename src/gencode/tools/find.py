from __future__ import annotations

import re

from ..types import Tool
from .fsutil import glob_to_regex, resolve_path, walk

LIMIT = 2000


def _execute(args: dict) -> str:
    name = str(args["name"]) if args.get("name") else None
    glob_pattern = str(args["glob"]) if args.get("glob") else None
    regex_pattern = str(args["regex"]) if args.get("regex") else None
    type_filter = str(args["type"]) if args.get("type") else None

    if not (name or glob_pattern or regex_pattern):
        return "error: provide at least one of 'name', 'glob', or 'regex'"

    glob_re = glob_to_regex(glob_pattern) if glob_pattern else None
    regex_re = None
    if regex_pattern:
        try:
            regex_re = re.compile(regex_pattern)
        except re.error as e:
            return f"invalid regex: {e}"

    root = resolve_path(args.get("path") or ".")
    results: list[str] = []
    for entry in walk(root, include_hidden=bool(args.get("includeHidden"))):
        if type_filter == "file" and entry.is_directory:
            continue
        if type_filter == "dir" and not entry.is_directory:
            continue
        base = entry.rel_path.split("/")[-1]
        if name and name.lower() not in base.lower():
            continue
        if glob_re and not glob_re.match(entry.rel_path):
            continue
        if regex_re and not regex_re.search(entry.rel_path):
            continue
        results.append(entry.rel_path + "/" if entry.is_directory else entry.rel_path)
        if len(results) >= LIMIT:
            results.append(f"[truncated at {LIMIT} results]")
            break
    return "\n".join(results) if results else "(no matches)"


find_tool = Tool(
    name="find",
    description=(
        "Find files/directories by name, matching a substring, glob pattern (e.g. '**/*.test.py') "
        "or regex, recursively under a path."
    ),
    parameters={
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "Substring to match against file/directory names"},
            "glob": {"type": "string", "description": "Glob pattern to match against the relative path, e.g. '**/*.py'"},
            "regex": {"type": "string", "description": "Regex to match against the relative path"},
            "path": {"type": "string", "description": "Directory to search under, relative to the current folder (default '.')"},
            "type": {"type": "string", "description": "Filter by 'file' or 'dir' (default: both)"},
            "includeHidden": {"type": "boolean", "description": "Include dotfiles/dot-directories (default false)"},
        },
    },
    execute=_execute,
    parallel_safe=True,
)
