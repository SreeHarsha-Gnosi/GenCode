"""A small offline code index: where symbols are defined, where they are used, and file outlines.

Python is parsed with the standard `ast` module, so definitions and name uses are exact. Other languages
use a lexer that blanks out comments and strings, then declaration patterns that only look where
declarations can appear (top level or directly inside a class, not inside function bodies). That is right
for ordinary code but can miss unusual declarations. Nothing here resolves types: a name defined in two
classes gives both.

Files are indexed on first use and cached until they change, so later lookups are fast.
"""

from __future__ import annotations

import ast
import functools
import os
import re
import threading
from dataclasses import dataclass
from typing import Iterator

from .fsutil import glob_to_regex, walk

MAX_FILE_BYTES = 2 * 1024 * 1024  # bigger source files are almost always generated
MAX_LINE_CHARS = 1000  # don't look for declarations in minified lines

LANGUAGES = {
    ".py": "python", ".pyi": "python",
    ".js": "js", ".jsx": "js", ".mjs": "js", ".cjs": "js", ".ts": "js", ".tsx": "js", ".mts": "js", ".cts": "js",
    ".java": "java", ".cs": "csharp", ".go": "go", ".rs": "rust",
    ".c": "c", ".h": "c", ".cpp": "c", ".cc": "c", ".cxx": "c", ".hpp": "c", ".hh": "c", ".hxx": "c",
    ".kt": "kotlin", ".kts": "kotlin", ".swift": "swift", ".php": "php", ".rb": "ruby",
    ".scala": "scala", ".dart": "dart",
}  # fmt: skip

TYPE_KINDS = {"class", "interface", "struct", "enum", "record", "trait", "protocol", "union", "object",
              "extension", "mixin", "impl"}  # fmt: skip


@dataclass
class Symbol:
    name: str
    kind: str  # class, interface, struct, enum, function, method, constructor, property, variable, ...
    line: int  # 1-based
    end_line: int  # last line of its body (same as `line` when unknown)
    container: str = ""  # enclosing class/struct/impl, "" at top level


class FileIndex:
    def __init__(self, lang: str, text: str, symbols: list[Symbol], code: list[str] | None = None,
                 idents: dict[str, list[int]] | None = None) -> None:  # fmt: skip
        self.lang = lang
        self.text = text
        self.symbols = symbols
        self.idents = idents  # Python only: name -> lines where it is used (exact, from the syntax tree)
        self._code = code
        self._lines: list[str] | None = None

    @property
    def lines(self) -> list[str]:
        if self._lines is None:
            self._lines = self.text.split("\n")
        return self._lines

    @property
    def code(self) -> list[str]:
        """The lines with comments and strings blanked out (same length and columns)."""
        if self._code is None:
            self._code = blank_code(self.text, self.lang).split("\n")
        return self._code


# ---- lexing: blank out comments and strings ----

CHAR_LITERAL_LANGS = {"c", "java", "csharp", "rust", "go", "kotlin", "scala"}


@functools.lru_cache(maxsize=None)
def _lexer(lang: str) -> re.Pattern[str]:
    parts = []
    if lang == "python":
        parts += [r'"""[\s\S]*?(?:"""|\Z)', r"'''[\s\S]*?(?:'''|\Z)"]
    if lang == "csharp":
        parts.append(r'@"(?:[^"]|"")*"?')  # verbatim string, "" is an escaped quote
    if lang not in ("python", "ruby"):
        parts += [r"//[^\n]*", r"/\*[\s\S]*?(?:\*/|\Z)"]
    if lang in ("python", "ruby", "php"):
        parts.append(r"#[^\n]*")
    if lang in ("js", "go"):
        parts.append(r"`(?:\\[\s\S]|[^`\\])*`?")  # template literal / raw string
    parts.append(r'"(?:\\.|[^"\\\n])*"?')
    if lang in CHAR_LITERAL_LANGS:
        parts.append(r"'(?:\\.[^'\n]{0,8}|[^'\\\n])'")  # a char literal; leaves Rust lifetimes ('a) alone
    else:
        parts.append(r"'(?:\\.|[^'\\\n])*'?")
    return re.compile("|".join(parts))


def blank_code(text: str, lang: str) -> str:
    return _lexer(lang).sub(lambda m: re.sub(r"[^\n]", " ", m.group()), text)


# ---- Python: exact, from the syntax tree ----


def _target_names(node: ast.AST) -> list[ast.Name]:
    if isinstance(node, ast.Name):
        return [node]
    if isinstance(node, (ast.Tuple, ast.List)):
        return [n for elt in node.elts for n in _target_names(elt)]
    return []


def _index_python(text: str) -> tuple[list[Symbol], dict[str, list[int]]]:
    tree = ast.parse(text)
    symbols: list[Symbol] = []

    def visit(node: ast.AST, container: str, in_function: bool) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                kind = "method" if container and not in_function else "function"
                symbols.append(Symbol(child.name, kind, child.lineno, child.end_lineno or child.lineno, container))
                visit(child, container, True)
            elif isinstance(child, ast.ClassDef):
                symbols.append(Symbol(child.name, "class", child.lineno, child.end_lineno or child.lineno, container))
                visit(child, child.name, False)
            elif isinstance(child, (ast.Assign, ast.AnnAssign)) and not in_function:
                targets = child.targets if isinstance(child, ast.Assign) else [child.target]
                for t in targets:
                    for n in _target_names(t):
                        kind = "attribute" if container else "variable"
                        symbols.append(Symbol(n.id, kind, n.lineno, child.end_lineno or n.lineno, container))
            else:
                visit(child, container, in_function)

    visit(tree, "", False)

    idents: dict[str, set[int]] = {}

    def add(name: str, line: int) -> None:
        idents.setdefault(name, set()).add(line)

    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            add(node.id, node.lineno)
        elif isinstance(node, ast.Attribute):
            add(node.attr, node.end_lineno or node.lineno)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            add(node.name, node.lineno)
        elif isinstance(node, ast.arg):
            add(node.arg, node.lineno)
        elif isinstance(node, ast.keyword) and node.arg:
            add(node.arg, node.lineno)
        elif isinstance(node, ast.alias):
            for part in [node.asname, *node.name.split(".")]:
                if part and part != "*":
                    add(part, node.lineno)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            for name in node.names:
                add(name, node.lineno)
    return symbols, {k: sorted(v) for k, v in idents.items()}


_PY_DEF = re.compile(r"^(\s*)(?:async\s+)?(def|class)\s+([A-Za-z_]\w*)")


def _index_python_fallback(code: list[str]) -> list[Symbol]:
    """For Python files that don't parse (e.g. mid-edit): patterns plus indentation."""
    symbols: list[Symbol] = []
    stack: list[tuple[int, Symbol]] = []  # (indent, symbol)
    for ln, line in enumerate(code, 1):
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip())
        while stack and indent <= stack[-1][0]:
            stack.pop()
        m = _PY_DEF.match(line)
        if not m:
            continue
        container = next((s.name for _, s in reversed(stack) if s.kind == "class"), "")
        inside_function = bool(stack) and stack[-1][1].kind != "class"
        kind = "class" if m.group(2) == "class" else ("method" if container and not inside_function else "function")
        sym = Symbol(m.group(3), kind, ln, ln, container)
        symbols.append(sym)
        stack.append((indent, sym))
    return symbols


# ---- brace languages: patterns where declarations can appear ----

_ID = r"[A-Za-z_$][\w$]*"
_MODS = (r"(?:public|private|protected|internal|static|virtual|override|abstract|sealed|async|final|extern|inline|"
         r"const|constexpr|unsafe|partial|synchronized|native|new|readonly|volatile|transient|default|explicit|"
         r"friend|export|declare|open|data|inner|lateinit|suspend|tailrec|operator|infix|external|actual|expect)")  # fmt: skip
_KEYWORDS = {"if", "for", "while", "switch", "catch", "return", "new", "else", "do", "try", "using", "lock",
             "foreach", "sizeof", "typeof", "nameof", "throw", "case", "await", "yield", "delete", "goto", "when",
             "in", "is", "as", "defined", "function", "super", "this", "base", "with", "match", "loop", "select",
             "fixed", "checked", "unchecked", "elif", "except", "finally", "assert", "print", "echo"}  # fmt: skip

_TYPE_RE = re.compile(
    r"\b(class|interface|struct|enum|record|trait|protocol|union|object|extension|mixin|namespace|module)"
    r"\s+(?:(?:class|struct)\s+)?(" + _ID + r")"
)
_IMPL_RE = re.compile(r"^\s*(?:unsafe\s+)?impl\b(?:\s*<[^>]*>)?\s+(?:[\w:]+(?:<[^>]*>)?\s+for\s+)?([\w:]+)")
_GO_TYPE_RE = re.compile(r"^\s*type\s+([A-Za-z_]\w*)(?:\[[^\]]*\])?\s+(struct|interface)?")
_TS_TYPE_RE = re.compile(r"^\s*(?:export\s+)?(?:declare\s+)?type\s+(" + _ID + r")\b[^=]*=")
_C_DEFINE_RE = re.compile(r"^\s*#\s*define\s+([A-Za-z_]\w*)")
_FUNC_KEYWORDS = {"js": "function", "php": "function", "go": "func", "swift": "func", "rust": "fn",
                  "kotlin": "fun", "scala": "def", "ruby": "def"}  # fmt: skip
_JS_VAR_FUNC_RE = re.compile(
    r"\b(?:const|let|var)\s+(" + _ID + r")\s*(?::[^=]+)?=\s*(?:async\s+)?(?:function\b|(?:\([^()]*\)|" + _ID + r")\s*(?::\s*[^=]+)?=>)"
)
_JS_TOP_VAR_RE = re.compile(r"^\s*(?:export\s+)?(?:const|let|var)\s+(" + _ID + r")\b")
_JS_MEMBER_RE = re.compile(
    r"^\s*(?:(?:public|private|protected|static|async|get|set|readonly|override|abstract|declare)\s+)*\*?\s*(#?"
    + _ID + r")\s*\??\s*(?:<[^>]*>)?\s*\("
)
_JS_FIELD_FUNC_RE = re.compile(
    r"^\s*(?:(?:public|private|protected|static|readonly)\s+)*(#?" + _ID + r")\s*(?::[^=]+)?=\s*(?:async\s+)?(?:\(|function\b)"
)
_TYPED_DECL_RE = re.compile(
    r"^\s*(?:\[[^\]]*\]\s*)*(?:@\w+(?:\([^)]*\))?\s+)*(?:" + _MODS + r"\s+)*(?:<[^>]*>\s*)?"
    r"([A-Za-z_][\w:<>,\[\]\s\*&?.]*?)\s+[*&]*(~?[A-Za-z_]\w*(?:::~?[A-Za-z_]\w*)*)\s*(?:<[^>()]*>)?\s*\("
)
_CTOR_RE = re.compile(r"^\s*(?:\[[^\]]*\]\s*)*(?:" + _MODS + r"\s+)*(~?[A-Za-z_]\w*)\s*\(")
_CPP_QUALIFIED_RE = re.compile(r"^\s*([A-Za-z_]\w*)::(~?[A-Za-z_]\w*)\s*\(")
_CS_PROPERTY_RE = re.compile(
    r"^\s*(?:\[[^\]]*\]\s*)*(?:" + _MODS + r"\s+)*[\w<>\[\],.?]+\s+([A-Za-z_]\w*)\s*(?:\{\s*(?:get|set|init)\b|=>)"
)


@functools.lru_cache(maxsize=None)
def _func_kw_re(keyword: str, receiver: bool) -> re.Pattern[str]:
    # receiver: Go's `func (o *Order) Save(`; elsewhere `function (` is an anonymous function, not a name
    recv = r"(?:\(([^)]*)\)\s*)?" if receiver else r"()"
    return re.compile(
        r"\b" + keyword + r"\b\s*\*?\s*" + recv + r"(?:<[^>]*>\s*)?(?:(" + _ID + r")\.)?(" + _ID + r"[?!=]?)"
    )


def _receiver_type(receiver: str) -> str:
    """'o *Order' -> 'Order' (a Go method receiver)."""
    words = re.findall(r"[A-Za-z_]\w*", receiver)
    return words[-1] if words else ""


def _definitions(lang: str, code: str, container: str, container_kind: str, decl_level: bool) -> list[tuple[Symbol, bool, bool]]:
    """Declarations on one (blanked) line: (symbol, opens a container, may have a body)."""
    in_type = container_kind in TYPE_KINDS
    if lang == "c":
        m = _C_DEFINE_RE.match(code)
        if m:
            return [(Symbol(m.group(1), "macro", 0, 0, ""), False, False)]
    if lang == "rust":
        m = _IMPL_RE.match(code)
        if m:
            return [(Symbol(m.group(1).split("::")[-1], "impl", 0, 0, container), True, True)]
    if lang == "go":
        m = _GO_TYPE_RE.match(code)
        if m:
            return [(Symbol(m.group(1), m.group(2) or "type", 0, 0, ""), False, bool(m.group(2)))]
    if lang == "js":
        m = _TS_TYPE_RE.match(code)
        if m:
            return [(Symbol(m.group(1), "type", 0, 0, container), False, False)]

    m = _TYPE_RE.search(code)
    if m:
        kw, name = m.group(1), m.group(2)
        rest = code[m.end() :]
        # `struct Foo *p;` or `class Foo;` uses or forward-declares a type; it doesn't define it
        uses_type = ";" in rest.split("{", 1)[0] and kw != "record"
        if not uses_type:
            if kw in ("namespace", "module"):
                return [(Symbol(name, kw, 0, 0, container), False, True)]
            return [(Symbol(name, kw, 0, 0, container), True, True)]

    keyword = _FUNC_KEYWORDS.get(lang)
    if keyword:
        m = _func_kw_re(keyword, lang == "go").search(code)
        if m and m.group(3) not in _KEYWORDS:
            receiver, ext, name = m.group(1), m.group(2), m.group(3)
            owner = container
            if lang == "go" and receiver:
                owner = _receiver_type(receiver)
            elif ext and ext != "self":
                owner = ext
            kind = "method" if (owner and (in_type or owner != container)) else "function"
            return [(Symbol(name, kind, 0, 0, owner), False, True)]

    if lang == "js":
        m = _JS_VAR_FUNC_RE.search(code)
        if m:
            return [(Symbol(m.group(1), "method" if in_type else "function", 0, 0, container), False, True)]
        if decl_level and in_type:
            for rx in (_JS_FIELD_FUNC_RE, _JS_MEMBER_RE):
                m = rx.match(code)
                if m and m.group(1).lstrip("#") not in _KEYWORDS:
                    kind = "constructor" if m.group(1) == "constructor" else "method"
                    return [(Symbol(m.group(1), kind, 0, 0, container), False, True)]
        if decl_level and not container:
            m = _JS_TOP_VAR_RE.match(code)
            if m:
                return [(Symbol(m.group(1), "variable", 0, 0, ""), False, False)]

    if lang in ("java", "csharp", "c", "dart") and decl_level:
        m = _CPP_QUALIFIED_RE.match(code) if lang == "c" else None
        if m:
            kind = "constructor" if m.group(2).lstrip("~") == m.group(1) else "method"
            return [(Symbol(m.group(2), kind, 0, 0, m.group(1)), False, True)]
        m = _CTOR_RE.match(code)
        if m and in_type and m.group(1).lstrip("~") == container:
            return [(Symbol(m.group(1), "constructor", 0, 0, container), False, True)]
        m = _TYPED_DECL_RE.match(code)
        if m:
            words = m.group(1).split()
            name = m.group(2)
            if words and words[-1] not in _KEYWORDS and words[0] not in _KEYWORDS and name not in _KEYWORDS:
                owner = container
                if "::" in name:
                    owner, name = name.rsplit("::", 1)
                    owner = owner.split("::")[-1]
                kind = "method" if (in_type or owner != container) else "function"
                return [(Symbol(name, kind, 0, 0, owner), False, True)]
        if lang == "csharp" and in_type:
            m = _CS_PROPERTY_RE.match(code)
            if m and m.group(1) not in _KEYWORDS:
                return [(Symbol(m.group(1), "property", 0, 0, container), False, True)]
    return []


def _index_braced(lang: str, code_lines: list[str]) -> list[Symbol]:
    symbols: list[Symbol] = []
    stack: list[tuple[Symbol, int, bool]] = []  # (symbol, depth before its '{', is a container)
    pending: list[tuple[Symbol, int, int, bool]] = []  # declared, waiting for '{': (symbol, depth, line, container)
    depth = 0
    for ln, code in enumerate(code_lines, 1):
        if code.strip() and len(code) <= MAX_LINE_CHARS:
            top = stack[-1] if stack else None
            # declarations live at the top level or directly inside a class, never inside a function body
            decl_level = (top is None and depth == 0) or (
                top is not None and depth == top[1] + 1 and (top[2] or top[0].kind in ("namespace", "module"))
            )
            owner = next(((s.name, s.kind) for s, _, is_c in reversed(stack) if is_c), ("", ""))
            for sym, is_container, has_body in _definitions(lang, code, owner[0], owner[1], decl_level):
                sym.line = sym.end_line = ln
                if sym.kind != "impl":
                    symbols.append(sym)
                if has_body:
                    pending = [(sym, depth, ln, is_container)]
        for ch in code:
            if ch == "{":
                if pending:
                    sym, _, _, is_c = pending.pop()
                    stack.append((sym, depth, is_c))
                    pending = []
                depth += 1
            elif ch == "}":
                depth = max(depth - 1, 0)
                while stack and depth <= stack[-1][1]:
                    stack.pop()[0].end_line = ln
            elif ch == ";" and pending and pending[-1][1] == depth:
                pending = []  # a declaration without a body (prototype, abstract method, forward decl)
        pending = [p for p in pending if ln - p[2] < 3]  # "{" on the next line is fine (Allman style)
    return symbols


# ---- the index ----


def index_text(text: str, lang: str) -> FileIndex:
    if lang == "python":
        try:
            symbols, idents = _index_python(text)
            return FileIndex(lang, text, symbols, idents=idents)
        except (SyntaxError, ValueError, RecursionError):
            code = blank_code(text, lang).split("\n")
            return FileIndex(lang, text, _index_python_fallback(code), code=code)
    code = blank_code(text, lang).split("\n")
    return FileIndex(lang, text, _index_braced(lang, code), code=code)


def find_references(fi: FileIndex, name: str) -> list[int]:
    """Line numbers where `name` is used, ignoring comments and strings."""
    if fi.idents is not None:
        return fi.idents.get(name, [])
    word = re.compile(r"(?<![\w$])" + re.escape(name) + r"(?![\w$])")
    return [i for i, code in enumerate(fi.code, 1) if name in code and word.search(code)]


def _read_source(path: str, size: int) -> str | None:
    if size > MAX_FILE_BYTES:
        return None
    try:
        with open(path, "rb") as f:
            raw = f.read()
    except OSError:
        return None
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        text = raw.decode("utf-16", errors="replace")
    elif b"\x00" in raw[:8192]:
        return None
    else:
        text = raw.decode("utf-8-sig", errors="replace")
    return text.replace("\r\n", "\n")


def language_of(path: str) -> str | None:
    if path.lower().endswith((".min.js", ".bundle.js")):
        return None
    return LANGUAGES.get(os.path.splitext(path)[1].lower())


class CodeIndex:
    def __init__(self) -> None:
        self._cache: dict[str, tuple[tuple[int, int], FileIndex]] = {}
        self._lock = threading.Lock()  # tools can run in parallel and share the index

    def _get(self, path: str, needle: str | None = None, ignore_case: bool = False) -> FileIndex | None:
        """The file's index; with `needle`, None unless the file's text contains it (cheap pre-filter, so
        a lookup only parses files that can match)."""
        lang = language_of(path)
        if lang is None:
            return None
        try:
            st = os.stat(path)
        except OSError:
            return None
        key = (st.st_mtime_ns, st.st_size)
        with self._lock:
            hit = self._cache.get(path)
        fi = hit[1] if hit and hit[0] == key else None
        text = fi.text if fi else _read_source(path, st.st_size)
        if text is None:
            return None
        if needle is not None and needle not in (text.lower() if ignore_case else text):
            return None
        if fi is None:
            fi = index_text(text, lang)
            with self._lock:
                self._cache[path] = (key, fi)
        return fi

    def load(self, path: str) -> FileIndex | None:
        return self._get(path)

    def files(self, root: str, glob: str | None = None, contains: str | None = None,
              ignore_case: bool = False) -> Iterator[tuple[str, FileIndex]]:  # fmt: skip
        """(path relative to the current folder, index) for each source file under root."""
        glob_re = glob_to_regex(glob) if glob else None
        if os.path.isfile(root):
            entries = [(root, os.path.basename(root))]
        else:
            entries = [(e.abs_path, e.rel_path) for e in walk(root) if not e.is_directory]
        needle = contains.lower() if (contains and ignore_case) else contains
        for abs_path, rel in entries:
            if glob_re and not glob_re.match(rel):
                continue
            if language_of(abs_path) is None:
                continue
            fi = self._get(abs_path, needle, ignore_case)
            if fi is not None:
                try:
                    shown = os.path.relpath(abs_path)
                except ValueError:  # another drive on Windows
                    shown = abs_path
                yield shown.replace(os.sep, "/"), fi
