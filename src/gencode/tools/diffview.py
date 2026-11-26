"""Coloured diffs of file changes, shown to the user after edit / multi_edit / write."""

from __future__ import annotations

import difflib
import functools
import os
import sys

MAX_DIFF_LINES = 80  # longer diffs are cut; the change itself is not
NEW_FILE_PREVIEW = 15
CONTEXT_LINES = 2

GREEN, RED, CYAN, BOLD, DIM, RESET = "\033[32m", "\033[31m", "\033[36m", "\033[1m", "\033[2m", "\033[0m"


@functools.lru_cache(maxsize=1)
def use_color() -> bool:
    if os.environ.get("NO_COLOR") or not sys.stdout.isatty():
        return False
    if sys.platform != "win32":
        return True
    # older Windows consoles need ANSI colour codes switched on
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        handle = kernel32.GetStdHandle(-11)
        mode = ctypes.c_uint32()
        if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            return False
        return bool(mode.value & 0x0004 or kernel32.SetConsoleMode(handle, mode.value | 0x0004))
    except Exception:
        return False


def _paint(text: str, color: str) -> str:
    return f"{color}{text}{RESET}" if use_color() else text


def _line(prefix: str, body: str) -> str:
    color = {"+": GREEN, "-": RED, "@": CYAN}.get(prefix[:1], "")
    text = f"    {prefix}{body}"
    return _paint(text, color) if color else text


def render_diff(path: str, old: str | None, new: str) -> tuple[str, int, int]:
    """(text to show the user, lines added, lines removed). `old` is None for a new file."""
    new_lines = new.split("\n")
    if new_lines and new_lines[-1] == "":
        new_lines.pop()

    if old is None:
        out = [_paint(f"  {path}", BOLD) + f" (new file, {len(new_lines)} lines)"]
        out += [_line("+", line) for line in new_lines[:NEW_FILE_PREVIEW]]
        if len(new_lines) > NEW_FILE_PREVIEW:
            out.append(_paint(f"    ... {len(new_lines) - NEW_FILE_PREVIEW} more lines", DIM))
        return "\n".join(out), len(new_lines), 0

    old_lines = old.split("\n")
    if old_lines and old_lines[-1] == "":
        old_lines.pop()
    diff = list(difflib.unified_diff(old_lines, new_lines, lineterm="", n=CONTEXT_LINES))[2:]  # skip ---/+++
    added = sum(1 for d in diff if d.startswith("+"))
    removed = sum(1 for d in diff if d.startswith("-"))
    out = [_paint(f"  {path}", BOLD) + f" (+{added} -{removed})"]
    if not diff:
        out[0] += " no changes"
    for d in diff[:MAX_DIFF_LINES]:
        out.append(_line(d[:1], d[1:]) if d[:1] in "+-@" else _line(" ", d[1:]))
    if len(diff) > MAX_DIFF_LINES:
        out.append(_paint(f"    ... {len(diff) - MAX_DIFF_LINES} more diff lines", DIM))
    return "\n".join(out), added, removed
