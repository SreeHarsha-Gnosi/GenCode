from __future__ import annotations

import os
import re

from ..types import Tool
from .fsutil import glob_to_regex, resolve_path, walk

MAX_MATCHES = 200
MAX_FILE_BYTES = 5 * 1024 * 1024  # skip files bigger than 5MB
MAX_LINE_CHARS = 300  # minified/generated files have huge lines
MAX_OUTPUT_BYTES = 30 * 1024  # keep one search from flooding the context


def _execute(args: dict) -> str:
    root = resolve_path(args.get("path") or ".")
    max_matches = int(args["maxMatches"]) if isinstance(args.get("maxMatches"), (int, float)) else MAX_MATCHES
    files_only = args.get("filesOnly") is True
    glob_re = glob_to_regex(str(args["glob"])) if args.get("glob") else None
    try:
        regex = re.compile(str(args["pattern"]), re.IGNORECASE if args.get("ignoreCase") else 0)
    except re.error as e:
        return f"invalid regex: {e}"

    # a single file is searched directly
    if os.path.isfile(root):
        entries = [(root, os.path.basename(root))]
    else:
        entries = ((e.abs_path, e.rel_path) for e in walk(root) if not e.is_directory)

    results: list[str] = []
    size = 0
    for abs_path, rel_path in entries:
        if glob_re and not glob_re.match(rel_path):
            continue
        try:
            if os.path.getsize(abs_path) > MAX_FILE_BYTES:
                continue
            with open(abs_path, "rb") as f:
                data = f.read()
        except OSError:
            continue
        if b"\x00" in data:  # skip binary files
            continue
        for i, line in enumerate(data.decode("utf-8-sig", errors="replace").split("\n"), start=1):
            if not regex.search(line):
                continue
            if files_only:
                row = rel_path
            else:
                line = line.rstrip("\r")
                if len(line) > MAX_LINE_CHARS:
                    line = line[:MAX_LINE_CHARS] + " [line truncated]"
                row = f"{rel_path}:{i}:{line}"
            results.append(row)
            size += len(row.encode()) + 1
            if len(results) >= max_matches or size > MAX_OUTPUT_BYTES:
                what = "files" if files_only else "matches"
                results.append(f"[stopped after {len(results)} {what}; narrow the pattern, path or glob]")
                return "\n".join(results)
            if files_only:
                break  # one line per file is enough
    return "\n".join(results) if results else "(no matches)"


grep_tool = Tool(
    name="grep",
    description=(
        "Search for a regex pattern inside files under a directory (recursively). "
        "Returns matching file:line:text, like grep -rn. In a big project, start with filesOnly: true "
        "to see which files match, then search or read those files."
    ),
    parameters={
        "type": "object",
        "properties": {
            "pattern": {"type": "string", "description": "Regex pattern to search for"},
            "path": {"type": "string", "description": "Directory or file to search in, relative to the current folder (default '.')"},
            "glob": {"type": "string", "description": "Only search files whose relative path matches this glob, e.g. '**/*.py'"},
            "ignoreCase": {"type": "boolean", "description": "Case-insensitive search (default false)"},
            "filesOnly": {"type": "boolean", "description": "Return only the paths of files that match (default false)"},
            "maxMatches": {"type": "number", "description": f"Max number of results to return (default {MAX_MATCHES})"},
        },
        "required": ["pattern"],
    },
    execute=_execute,
    parallel_safe=True,
)
