"""Reading user input so that a pasted block of lines arrives as one message, not one message per line."""

from __future__ import annotations

import sys
import time

# pasted lines arrive back to back; nobody types the next line this fast after pressing Enter
PASTE_GAP_S = 0.05
FENCE = '"""'  # explicit multi-line mode: a line with just """ starts it, another one ends it


def _input_waiting(timeout: float) -> bool:
    """True if more input is already waiting in the terminal (or arrives within `timeout`)."""
    if sys.platform == "win32":
        import msvcrt

        deadline = time.monotonic() + timeout
        while True:
            if msvcrt.kbhit():
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.005)

    import select

    try:
        ready, _, _ = select.select([sys.stdin], [], [], timeout)
    except (OSError, ValueError):
        return False
    return bool(ready)


def _read_fenced() -> str:
    lines: list[str] = []
    while True:
        try:
            line = input()
        except EOFError:
            break
        if line.strip() == FENCE:
            break
        lines.append(line)
    return "\n".join(lines)


def read_prompt(label: str) -> str:
    """input(), except that lines pasted together come back as one string joined by newlines.

    Raises EOFError / KeyboardInterrupt like input() does.
    """
    first = input(label)
    if first.strip() == FENCE:
        return _read_fenced()
    if not sys.stdin.isatty():
        return first  # piped input (scripts, tests): one line per message, as before

    lines = [first]
    # a paste that doesn't end in a newline leaves its last line in the editor; input() then waits
    # for Enter, so the user can add to that line before sending
    while _input_waiting(PASTE_GAP_S):
        try:
            lines.append(input())
        except EOFError:
            break
    return "\n".join(lines)
