from __future__ import annotations

from ..types import Tool
from .fsutil import resolve_path, walk

LIMIT = 5000


def _execute(args: dict) -> str:
    root = resolve_path(args.get("path") or ".")
    max_depth = args["maxDepth"] if isinstance(args.get("maxDepth"), (int, float)) else float("inf")
    include_hidden = bool(args.get("includeHidden"))
    dirs_only = bool(args.get("dirsOnly"))

    lines: list[str] = []
    for entry in walk(root, max_depth=max_depth, include_hidden=include_hidden):
        if dirs_only and not entry.is_directory:
            continue
        lines.append(entry.rel_path + "/" if entry.is_directory else entry.rel_path)
        if len(lines) >= LIMIT:
            lines.append(f"[truncated at {LIMIT} entries]")
            break
    return "\n".join(lines) if lines else "(empty)"


ls_tool = Tool(
    name="ls",
    description=(
        "List files and directories recursively under a path. "
        "Skips common noise dirs (.git, node_modules, dist, build, .venv) and hidden files by default."
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Directory to list, relative to the current folder (default '.')"},
            "maxDepth": {"type": "number", "description": "How many levels deep to recurse (default: unlimited)"},
            "includeHidden": {"type": "boolean", "description": "Include dotfiles/dot-directories (default false)"},
            "dirsOnly": {"type": "boolean", "description": "Only list directories (default false)"},
        },
    },
    execute=_execute,
    parallel_safe=True,
)
