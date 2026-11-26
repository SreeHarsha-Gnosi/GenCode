from __future__ import annotations

import json

from ..types import Tool, ToolOutput
from .diffview import render_diff
from .edit import apply_edit, load_text, save_text
from .fsutil import resolve_path


def _execute(args: dict) -> ToolOutput:
    edits = args.get("edits")
    if isinstance(edits, str):  # some models send the array as a JSON string
        try:
            edits = json.loads(edits)
        except json.JSONDecodeError:
            pass
    if not isinstance(edits, list) or not edits:
        raise ValueError("'edits' must be a non-empty list of {old_string, new_string, replace_all?}")

    path = resolve_path(args["path"])
    original, bom, crlf = load_text(path)
    text = original
    report: list[str] = []
    # apply in order on an in-memory copy; the file is written only if every edit succeeds
    for i, e in enumerate(edits, 1):
        if not isinstance(e, dict) or "old_string" not in e or "new_string" not in e:
            raise ValueError(f"edit {i} needs old_string and new_string; no changes were written")
        try:
            result = apply_edit(text, e["old_string"], e["new_string"], e.get("replace_all") is True)
        except ValueError as err:
            raise ValueError(f"edit {i} of {len(edits)} failed, so no changes were written: {err}") from None
        text = result.text
        line = f"  {i}. replaced {result.replaced} occurrence(s) at line {result.first_line}"
        report.append(f"{line} (note: {result.note})" if result.note else line)
    save_text(path, text, bom, crlf)
    display, added, removed = render_diff(str(args["path"]), original, text)
    summary = f"edited {args['path']}: applied {len(edits)} edits (+{added} -{removed} lines)\n" + "\n".join(report)
    return ToolOutput(summary, display=display)


multi_edit_tool = Tool(
    name="multi_edit",
    description=(
        "Make several changes to one existing file in a single call. Edits are applied in order, each to the result "
        "of the previous one, with the same matching rules as edit. If any edit fails, none are written."
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Path to the file, relative to the current folder"},
            "edits": {
                "type": "array",
                "description": "The changes to make, in order",
                "items": {
                    "type": "object",
                    "properties": {
                        "old_string": {"type": "string", "description": "The exact text to replace"},
                        "new_string": {"type": "string", "description": "The text to put in its place"},
                        "replace_all": {"type": "boolean", "description": "Replace every occurrence (default false)"},
                    },
                    "required": ["old_string", "new_string"],
                },
            },
        },
        "required": ["path", "edits"],
    },
    execute=_execute,
)
