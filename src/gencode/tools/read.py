from __future__ import annotations

from ..images import sniff_media_type
from ..types import Tool
from .fsutil import resolve_path

DEFAULT_LIMIT = 400  # lines per call: a 2000-line file takes ~5 reads instead of one context-filling dump
MAX_BYTES = 40 * 1024
MAX_LINE_CHARS = 2000  # minified/generated files can have enormous lines


def _int_arg(args: dict, key: str, default: int) -> int:
    v = args.get(key)
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return default
    return int(v)


def _execute(args: dict) -> str:
    path = resolve_path(args["path"])
    with open(path, "rb") as f:
        head = f.read(8192)
    if sniff_media_type(head):
        raise ValueError("this is an image; use view_image to look at it")
    # UTF-16 files (some Windows tools write them) are full of zero bytes but are still text
    utf16 = head.startswith((b"\xff\xfe", b"\xfe\xff"))
    if not utf16 and b"\x00" in head:
        raise ValueError("this is a binary file, not text")
    # utf-8-sig drops a BOM (common in Visual Studio files) so it doesn't leak into line 1
    with open(path, encoding="utf-16" if utf16 else "utf-8-sig", errors="replace") as f:
        text = f.read()
    # split on "\n" only, so line numbers agree with grep's
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    total = len(lines)
    if total == 0:
        return "(empty file)"

    start = max(_int_arg(args, "offset", 1), 1)
    limit = max(_int_arg(args, "limit", DEFAULT_LIMIT), 1)
    if start > total:
        raise ValueError(f"offset {start} is past the end of the file ({total} lines)")

    out: list[str] = []
    size = 0
    end = start - 1
    for n in range(start, min(start + limit, total + 1)):
        line = lines[n - 1]
        if len(line) > MAX_LINE_CHARS:
            line = line[:MAX_LINE_CHARS] + " [line truncated]"
        row = f"{n:>6}\t{line}"
        size += len(row.encode()) + 1
        if out and size > MAX_BYTES:
            break
        out.append(row)
        end = n

    if start > 1 or end < total:
        more = f"; call read with offset={end + 1} to continue" if end < total else ""
        out.append(f"[lines {start}-{end} of {total}{more}]")
    return "\n".join(out)


read_tool = Tool(
    name="read",
    description=(
        "Read a text file. Each line is prefixed with its line number and a tab; the prefix is not part of the file. "
        f"Returns at most {DEFAULT_LIMIT} lines per call: for large files, use grep to find the lines you need, "
        "then read just that part with offset/limit."
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Path to the file, relative to the current folder"},
            "offset": {"type": "number", "description": "Line number to start from, 1-based (default 1)"},
            "limit": {"type": "number", "description": f"Maximum number of lines to return (default {DEFAULT_LIMIT})"},
        },
        "required": ["path"],
    },
    execute=_execute,
    parallel_safe=True,
)
