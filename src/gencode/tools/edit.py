from __future__ import annotations

import codecs
import difflib
import re
from dataclasses import dataclass

from ..types import Tool, ToolOutput
from .diffview import render_diff
from .fsutil import resolve_path

# what the read tool puts in front of each line ("  1200\t"); models often copy it into old_string
LINE_NUMBER_PREFIX = re.compile(r"^ *\d+\t")


@dataclass
class EditResult:
    text: str
    replaced: int
    first_line: int
    note: str = ""  # set when the text only matched after a forgiving fallback


def load_text(path: str) -> tuple[str, bool, bool]:
    """Read a file for editing: returns (text with \\n line endings, had_bom, was_crlf)."""
    with open(path, "rb") as f:
        raw = f.read()
    # remember the BOM and line endings so the saved file differs only where it was edited
    bom = raw.startswith(codecs.BOM_UTF8)
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError("file is not UTF-8; editing it could corrupt characters") from None
    crlf = "\r\n" in text
    if crlf:
        text = text.replace("\r\n", "\n")
    return text, bom, crlf


def save_text(path: str, text: str, bom: bool, crlf: bool) -> None:
    if crlf:
        text = text.replace("\n", "\r\n")
    with open(path, "wb") as f:
        f.write((codecs.BOM_UTF8 if bom else b"") + text.encode("utf-8"))


# ---- matching ----


def _norm(line: str) -> str:
    """A line with indentation, trailing spaces and runs of whitespace ignored."""
    return " ".join(line.split())


def _indent(line: str) -> str:
    return line[: len(line) - len(line.lstrip())]


def _strip_line_numbers(s: str) -> str | None:
    """old_string without read's line-number prefixes, if every non-blank line has one."""
    lines = s.split("\n")
    non_blank = [line for line in lines if line.strip()]
    if non_blank and all(LINE_NUMBER_PREFIX.match(line) for line in non_blank):
        return "\n".join(LINE_NUMBER_PREFIX.sub("", line, count=1) for line in lines)
    return None


def _trim_blank_edges(lines: list[str]) -> tuple[list[str], int, int]:
    lead = 0
    while lead < len(lines) and not lines[lead].strip():
        lead += 1
    trail = 0
    while trail < len(lines) - lead and not lines[len(lines) - 1 - trail].strip():
        trail += 1
    return lines[lead : len(lines) - trail], lead, trail


def _spaces_to_tabs(line: str, width: int = 4) -> str:
    ind = _indent(line)
    spaces = ind.replace("\t", "")
    return "\t" * (ind.count("\t") + len(spaces) // width) + " " * (len(spaces) % width) + line[len(ind) :]


def _reindent(new_lines: list[str], old_first: str, file_first: str) -> list[str]:
    """Shift new_lines from the indentation the model used to the indentation the file really has."""
    old_ind, file_ind = _indent(old_first), _indent(file_first)
    if old_ind == file_ind:
        return new_lines
    out = []
    for line in new_lines:
        if not line.strip():
            out.append("")
        elif line.startswith(old_ind):
            out.append(file_ind + line[len(old_ind) :])
        else:
            out.append(line)  # indented less than old_string's first line; keep it as written
    if file_ind and set(file_ind) == {"\t"} and "\t" not in old_ind:
        out = [_spaces_to_tabs(line) for line in out]  # the file indents with tabs
    return out


def _exact(text: str, old: str, new: str, replace_all: bool) -> EditResult | None:
    count = text.count(old)
    if count == 0:
        return None
    if count > 1 and not replace_all:
        raise ValueError(
            f"old_string appears {count} times; include more surrounding lines to make it unique, "
            "or set replace_all to true"
        )
    first_line = text[: text.index(old)].count("\n") + 1
    text = text.replace(old, new) if replace_all else text.replace(old, new, 1)
    return EditResult(text, count if replace_all else 1, first_line)


def _fuzzy(text: str, old: str, new: str, replace_all: bool) -> EditResult | None:
    """Match whole lines while ignoring indentation and whitespace differences. Used only when the exact
    text isn't there, and only when it identifies one place (or all of them, with replace_all)."""
    file_lines = text.split("\n")
    old_lines, lead, trail = _trim_blank_edges(old.split("\n"))
    if not old_lines:
        return None
    key = [_norm(line) for line in old_lines]
    normed = [_norm(line) for line in file_lines]
    n = len(key)
    spans: list[int] = []
    for i in range(len(file_lines) - n + 1):
        if normed[i : i + n] == key and (not spans or i >= spans[-1] + n):
            spans.append(i)
    if not spans:
        return None
    if len(spans) > 1 and not replace_all:
        where = ", ".join(str(s + 1) for s in spans[:10])
        raise ValueError(
            f"old_string matches {len(spans)} places when whitespace is ignored (lines {where}); "
            "include more surrounding lines to make it unique"
        )

    if new.strip():
        new_lines = new.split("\n")
        # old_string's blank first/last lines were not part of the match, so drop the same from new_string
        while lead and new_lines and not new_lines[0].strip():
            new_lines.pop(0)
            lead -= 1
        while trail and new_lines and not new_lines[-1].strip():
            new_lines.pop()
            trail -= 1
    else:
        new_lines = []  # deleting the lines

    reindented = False
    for s in reversed(spans):
        replacement = _reindent(new_lines, old_lines[0], file_lines[s])
        reindented |= replacement is not new_lines
        file_lines[s : s + n] = replacement
    note = "old_string matched only when ignoring whitespace differences"
    if reindented:
        note += "; the new text was re-indented to match the file"
    return EditResult("\n".join(file_lines), len(spans), spans[0] + 1, note)


def _closest_hint(text: str, old: str) -> str:
    target = next((_norm(line) for line in old.split("\n") if line.strip()), "")
    if len(target) < 8:
        return ""
    file_lines = text.split("\n")
    normed = [_norm(line) for line in file_lines]
    best = difflib.get_close_matches(target, normed, n=1, cutoff=0.6)
    if not best:
        return ""
    i = normed.index(best[0])
    lo, hi = max(i - 1, 0), min(i + old.count("\n") + 2, len(file_lines))
    shown = "\n".join(f"{n + 1:>6}\t{file_lines[n]}" for n in range(lo, hi))
    return f"\nThe most similar text in the file starts at line {i + 1}:\n{shown}"


def apply_edit(text: str, old_string: object, new_string: object, replace_all: bool) -> EditResult:
    """Replace old_string in text. Tries, in order: the exact text; the text without line-number
    prefixes copied from read; whole lines ignoring whitespace (re-indenting the replacement)."""
    old = str(old_string).replace("\r\n", "\n")
    new = str(new_string).replace("\r\n", "\n")
    if not old:
        raise ValueError("old_string is empty; use the write tool to create a new file")
    if old == new:
        raise ValueError("old_string and new_string are identical")

    result = _exact(text, old, new, replace_all)
    if result:
        return result

    unnumbered = _strip_line_numbers(old)
    if unnumbered is not None:
        new_unnumbered = _strip_line_numbers(new)
        new2 = new_unnumbered if new_unnumbered is not None else new
        result = _exact(text, unnumbered, new2, replace_all) or _fuzzy(text, unnumbered, new2, replace_all)
        if result:
            prefix = "removed the line-number prefixes (copied from read) from old_string"
            result.note = f"{prefix}; {result.note}" if result.note else prefix
            return result

    result = _fuzzy(text, old, new, replace_all)
    if result:
        return result
    raise ValueError(
        "old_string was not found. Read that part of the file again and copy the text exactly, "
        "including indentation, without the line-number prefix" + _closest_hint(text, unnumbered or old)
    )


def edit_summary(path: str, result: EditResult, added: int, removed: int) -> str:
    msg = f"edited {path}: replaced {result.replaced} occurrence(s), starting at line {result.first_line} (+{added} -{removed} lines)"
    return f"{msg}\nnote: {result.note}" if result.note else msg


def _execute(args: dict) -> ToolOutput:
    for key in ("old_string", "new_string"):
        if key not in args:
            raise ValueError(f"missing '{key}'")
    path = resolve_path(args["path"])
    text, bom, crlf = load_text(path)
    result = apply_edit(text, args["old_string"], args["new_string"], args.get("replace_all") is True)
    save_text(path, result.text, bom, crlf)
    display, added, removed = render_diff(str(args["path"]), text, result.text)
    return ToolOutput(edit_summary(str(args["path"]), result, added, removed), display=display)


edit_tool = Tool(
    name="edit",
    description=(
        "Change part of an existing file by replacing an exact piece of text. "
        "old_string should match the file exactly (indentation included, no line-number prefixes) and be unique; "
        "include a few surrounding lines if needed. If it doesn't match exactly, a match that ignores whitespace "
        "is tried, and the error shows the most similar text. Prefer this over write for existing files; "
        "for several changes to the same file use multi_edit."
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Path to the file, relative to the current folder"},
            "old_string": {"type": "string", "description": "The exact text to replace"},
            "new_string": {"type": "string", "description": "The text to put in its place"},
            "replace_all": {"type": "boolean", "description": "Replace every occurrence instead of exactly one (default false)"},
        },
        "required": ["path", "old_string", "new_string"],
    },
    execute=_execute,
)
