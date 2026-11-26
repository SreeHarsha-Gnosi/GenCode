from __future__ import annotations

import json

from ..types import Tool

MARKS = {"pending": "[ ]", "in_progress": "[>]", "completed": "[x]"}

# one list per gencode session; each call replaces it
_items: list[dict[str, str]] = []


def render() -> str:
    if not _items:
        return "(todo list is empty)"
    done = sum(1 for it in _items if it["status"] == "completed")
    lines = [f"Todo ({done}/{len(_items)} done)"]
    lines += [f"  {MARKS[it['status']]} {it['content']}" for it in _items]
    return "\n".join(lines)


def _execute(args: dict) -> str:
    raw = args.get("items")
    if isinstance(raw, str):  # some models send the array as a JSON string
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            pass
    if not isinstance(raw, list):
        raise ValueError("'items' must be a list of {content, status}")

    items: list[dict[str, str]] = []
    for i, it in enumerate(raw, 1):
        if isinstance(it, str):
            it = {"content": it}
        if not isinstance(it, dict) or not str(it.get("content") or "").strip():
            raise ValueError(f"item {i} needs a non-empty 'content'")
        status = str(it.get("status") or "pending")
        if status not in MARKS:
            raise ValueError(f"item {i}: status must be one of {', '.join(MARKS)}")
        items.append({"content": str(it["content"]).strip(), "status": status})
    _items[:] = items
    return render()


todo_tool = Tool(
    name="todo",
    description=(
        "Keep a checklist for the current task, shown to the user. Use it for any task with three or more steps: "
        "write the plan first, keep exactly one item in_progress while you work on it, and mark items completed "
        "as soon as they are done. Each call replaces the whole list, so always send every item."
    ),
    parameters={
        "type": "object",
        "properties": {
            "items": {
                "type": "array",
                "description": "The full checklist",
                "items": {
                    "type": "object",
                    "properties": {
                        "content": {"type": "string", "description": "What this step does"},
                        "status": {"type": "string", "enum": list(MARKS), "description": "Default pending"},
                    },
                    "required": ["content"],
                },
            },
        },
        "required": ["items"],
    },
    execute=_execute,
)
