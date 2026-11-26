from __future__ import annotations

import os

from ..types import Tool
from .codeindex import LANGUAGES, CodeIndex, FileIndex, Symbol, find_references
from .fsutil import resolve_path

INDEX = CodeIndex()  # one per gencode session; files are re-indexed only when they change

MAX_DEFINITIONS = 50
BODY_FOR = 3  # show the code of the first few definitions, which usually saves a read
BODY_LINES = 60
MAX_RESULTS = 300
MAX_OUTPUT_BYTES = 30 * 1024


def _cap(text: str) -> str:
    data = text.encode()
    if len(data) <= MAX_OUTPUT_BYTES:
        return text
    cut = data[:MAX_OUTPUT_BYTES].decode(errors="ignore").rsplit("\n", 1)[0]
    return cut + "\n[output cut; narrow it with path or glob]"


def _split(name: str) -> tuple[str, str]:
    """'Order.save' / 'app::Order::save' -> ('Order', 'save')."""
    for sep in ("::", "."):
        if sep in name:
            container, _, base = name.rpartition(sep)
            return container.split(sep)[-1], base
    return "", name


def _label(s: Symbol) -> str:
    return f"{s.kind} {s.name}" + (f" (in {s.container})" if s.container else "")


def _snippet(fi: FileIndex, line: int) -> str:
    return fi.lines[line - 1].strip()[:160] if 0 < line <= len(fi.lines) else ""


def _root(args: dict) -> str:
    root = resolve_path(args.get("path") or ".")
    if not os.path.exists(root):
        raise ValueError(f"path not found: {args.get('path')}")
    return root


def _definition(args: dict) -> str:
    name = str(args.get("name") or "").strip()
    if not name:
        raise ValueError("definition needs 'name'")
    container, base = _split(name)
    root, glob = _root(args), args.get("glob")

    def matches(ignore_case: bool) -> list[tuple[str, FileIndex, Symbol]]:
        want = base.lower() if ignore_case else base
        found = []
        for rel, fi in INDEX.files(root, glob, contains=base, ignore_case=ignore_case):
            for s in fi.symbols:
                got = s.name.lower() if ignore_case else s.name
                if got == want and (not container or s.container.lower() == container.lower()):
                    found.append((rel, fi, s))
        return found

    found = matches(False) or matches(True)
    if not found:
        return (
            f"no definition of {name} found. It may come from an installed library (search .venv or "
            "node_modules with path), be generated, or be declared in a way the index doesn't recognise; "
            "try code_nav references or grep."
        )
    found.sort(key=lambda f: (f[0], f[2].line))
    show_body = args.get("body") is not False
    out = [f"{len(found)} definition(s) of {name}:"]
    for k, (rel, fi, s) in enumerate(found[:MAX_DEFINITIONS]):
        out.append(f"{rel}:{s.line}  {_label(s)}")
        if show_body and k < BODY_FOR:
            end = s.end_line if s.end_line > s.line else min(s.line + 14, len(fi.lines))
            stop = min(end, s.line + BODY_LINES - 1)
            out += [f"{n:>6}\t{fi.lines[n - 1]}" for n in range(s.line, stop + 1)]
            if stop < end:
                out.append(f"       [continues to line {end}; read with offset={stop + 1} for the rest]")
        else:
            out.append(f"        {_snippet(fi, s.line)}")
    if len(found) > MAX_DEFINITIONS:
        out.append(f"[{len(found) - MAX_DEFINITIONS} more; narrow with path/glob or use Container.name]")
    return _cap("\n".join(out))


def _references(args: dict) -> str:
    name = str(args.get("name") or "").strip()
    if not name:
        raise ValueError("references needs 'name'")
    _, base = _split(name)
    root, glob = _root(args), args.get("glob")
    out: list[str] = []
    total = files = 0
    for rel, fi in INDEX.files(root, glob, contains=base):
        lines = find_references(fi, base)
        if not lines:
            continue
        files += 1
        defs = {s.line for s in fi.symbols if s.name == base}
        out.append(rel)
        for ln in lines:
            total += 1
            if total <= MAX_RESULTS:
                mark = "   [definition]" if ln in defs else ""
                out.append(f"  {ln}: {_snippet(fi, ln)}{mark}")
    if not total:
        return f"no uses of {base} found (comments and strings are ignored)"
    head = f"{total} line(s) using {base} in {files} file(s), comments and strings ignored"
    if "." in name or "::" in name:
        head += f"; matched by name, so uses of other things called {base} are included"
    if total > MAX_RESULTS:
        out.append(f"[{total - MAX_RESULTS} more; narrow with path or glob]")
    return _cap(head + ":\n" + "\n".join(out))


def _outline(rel: str, fi: FileIndex) -> str:
    symbols = sorted(fi.symbols, key=lambda s: s.line)
    out = [f"{rel} ({len(symbols)} symbols)"]
    open_ends: list[int] = []
    for s in symbols:
        while open_ends and s.line > open_ends[-1]:
            open_ends.pop()
        out.append(f"{s.line:>6}  {'  ' * len(open_ends)}{_snippet(fi, s.line)}")
        if s.end_line > s.line:
            open_ends.append(s.end_line)
    return "\n".join(out) if symbols else f"{rel}: no classes or functions found"


def _symbols(args: dict) -> str:
    root = _root(args)
    query = str(args.get("query") or "").strip()
    if os.path.isfile(root) and not query:
        fi = INDEX.load(root)
        if fi is None:
            exts = " ".join(sorted(LANGUAGES))
            raise ValueError(f"not a supported source file (supported: {exts})")
        return _cap(_outline(os.path.relpath(root).replace(os.sep, "/"), fi))

    if query:  # symbols whose name contains the query, anywhere under path
        out: list[str] = []
        q = query.lower()
        for rel, fi in INDEX.files(root, args.get("glob"), contains=query, ignore_case=True):
            for s in sorted(fi.symbols, key=lambda s: s.line):
                if q in s.name.lower() and s.kind not in ("variable", "attribute"):
                    out.append(f"{rel}:{s.line}  {_label(s)}")
        if not out:
            return f"no symbols matching '{query}'"
        extra = f"\n[{len(out) - MAX_RESULTS} more; narrow the query or path]" if len(out) > MAX_RESULTS else ""
        return _cap(f"{len(out)} symbol(s) matching '{query}':\n" + "\n".join(out[:MAX_RESULTS]) + extra)

    # a project map: each file's top-level classes (with member counts) and functions
    out = []
    for rel, fi in INDEX.files(root, args.get("glob")):
        members: dict[str, int] = {}
        for s in fi.symbols:
            if s.container and s.kind in ("method", "constructor", "property", "function"):
                members[s.container] = members.get(s.container, 0) + 1
        parts = []
        for s in sorted(fi.symbols, key=lambda s: s.line):
            if s.container or s.kind in ("variable", "attribute", "macro", "namespace", "module"):
                continue
            n = members.get(s.name, 0)
            parts.append(f"{s.kind} {s.name}" + (f" ({n} member{'' if n == 1 else 's'})" if n else ""))
        if parts:
            out.append(f"{rel}: " + ", ".join(parts))
    return _cap("\n".join(out) if out else "no source files with classes or functions found")


def _execute(args: dict) -> str:
    action = str(args.get("action") or "")
    if action == "definition":
        return _definition(args)
    if action == "references":
        return _references(args)
    if action == "symbols":
        return _symbols(args)
    raise ValueError("action must be one of: definition, references, symbols")


code_nav_tool = Tool(
    name="code_nav",
    description=(
        "Navigate code by symbol rather than by text. Actions:\n"
        "- definition: where `name` is defined, with its code. name can be 'save' or 'Order.save'.\n"
        "- references: every line that uses `name`, with comments and strings ignored.\n"
        "- symbols: with `path` set to a file, an outline of its classes and functions with line numbers; "
        "with a folder (default: the whole project), a map of every file's classes and functions; "
        "with `query`, every symbol whose name contains it.\n"
        "Works offline: exact for Python; pattern-based for JS/TS, Java, C#, Go, Rust, C/C++, Kotlin, Swift, PHP, "
        "Ruby, Scala and Dart. It matches names, not types, so a name defined in several classes returns all."
    ),
    parameters={
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["definition", "references", "symbols"], "description": "What to look up"},
            "name": {"type": "string", "description": "Symbol name for definition/references, e.g. 'calculate_tax' or 'Order.save'"},
            "path": {"type": "string", "description": "File or folder to look in, relative to the current folder (default '.')"},
            "glob": {"type": "string", "description": "Only files whose path matches this glob, e.g. 'src/**/*.cs'"},
            "query": {"type": "string", "description": "For symbols: find symbols whose name contains this text"},
            "body": {"type": "boolean", "description": "For definition: include the code of the first matches (default true)"},
        },
        "required": ["action"],
    },
    execute=_execute,
    parallel_safe=True,
)
