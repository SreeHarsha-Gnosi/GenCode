from __future__ import annotations

import os
import stat as stat_mod
from datetime import datetime, timezone

from ..types import Tool
from .fsutil import resolve_path


def format_bytes(n: float) -> str:
    if n < 1024:
        return f"{int(n)} B"
    for unit in ("KB", "MB", "GB", "TB"):
        n /= 1024
        if n < 1024 or unit == "TB":
            return f"{n:.2f} {unit}"
    return f"{n:.2f} TB"


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()


def _execute(args: dict) -> str:
    target = resolve_path(args["path"])
    s = os.stat(target)
    kind = "directory" if stat_mod.S_ISDIR(s.st_mode) else "file" if stat_mod.S_ISREG(s.st_mode) else "other"
    return "\n".join(
        [
            f"path: {target}",
            f"type: {kind}",
            f"size: {s.st_size} bytes ({format_bytes(s.st_size)})",
            f"created: {_iso(s.st_ctime)}",
            f"modified: {_iso(s.st_mtime)}",
            f"accessed: {_iso(s.st_atime)}",
            f"mode: {oct(s.st_mode & 0o777)[2:]}",
        ]
    )


stat_tool = Tool(
    name="stat",
    description="Get metadata for a file or directory: size, type, created/modified times, permissions.",
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Path to the file or directory, relative to the current folder"},
        },
        "required": ["path"],
    },
    execute=_execute,
    parallel_safe=True,
)
