from __future__ import annotations

import os

from ..types import Tool, ToolOutput
from .diffview import render_diff
from .fsutil import resolve_path


def _execute(args: dict) -> ToolOutput:
    if "content" not in args:
        raise ValueError("missing 'content'")
    target = resolve_path(args["path"])
    previous = None
    if os.path.isfile(target):  # keep the old text, to show what an overwrite changed
        with open(target, encoding="utf-8-sig", errors="replace") as f:
            previous = f.read().replace("\r\n", "\n")
    os.makedirs(os.path.dirname(target), exist_ok=True)
    content = str(args["content"])
    with open(target, "w", encoding="utf-8", newline="\n") as f:
        f.write(content)
    display, added, removed = render_diff(str(args["path"]), previous, content)
    what = "created" if previous is None else "overwrote"
    return ToolOutput(
        f"{what} {args['path']}: {len(content.encode())} bytes (+{added} -{removed} lines)", display=display
    )


write_tool = Tool(
    name="write",
    description="Create or overwrite a text file with the given content. Parent folders are created automatically.",
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Path to the file, relative to the current folder"},
            "content": {"type": "string", "description": "The full file content"},
        },
        "required": ["path", "content"],
    },
    execute=_execute,
)
