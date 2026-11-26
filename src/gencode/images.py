"""Images for vision models: loading files, finding image paths in a prompt, reading the clipboard,
and keeping only recent images in the history that is re-sent with every request."""

from __future__ import annotations

import base64
import dataclasses
import os
import re
import shutil
import subprocess
import sys
import tempfile

from .types import Image, Message

MAX_IMAGE_BYTES = 10 * 1024 * 1024
KEEP_IMAGES = 4  # only the most recent images are re-sent; older ones become a one-line note
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".gif", ".webp")


def sniff_media_type(data: bytes) -> str | None:
    """Detect the format from the file's first bytes, not its extension."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def format_size(n: int) -> str:
    if n < 1024:
        return f"{n} B"
    if n < 1024 * 1024:
        return f"{n / 1024:.0f} KB"
    return f"{n / (1024 * 1024):.1f} MB"


def describe_image(image: Image) -> str:
    return f"{image.name}, {format_size(image.size)}"


def image_from_bytes(data: bytes, name: str) -> Image:
    media_type = sniff_media_type(data)
    if media_type is None:
        raise ValueError(f"{name} is not a PNG, JPEG, GIF or WebP image")
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError(
            f"{name} is {format_size(len(data))}, over the {format_size(MAX_IMAGE_BYTES)} limit; crop it or save it as JPEG"
        )
    return Image(media_type, base64.b64encode(data).decode("ascii"), name, len(data))


def load_image(path: str, name: str | None = None) -> Image:
    name = name or os.path.basename(path)
    size = os.path.getsize(path)
    if size > MAX_IMAGE_BYTES:
        raise ValueError(f"{name} is {format_size(size)}, over the {format_size(MAX_IMAGE_BYTES)} limit; crop it or save it as JPEG")
    with open(path, "rb") as f:
        return image_from_bytes(f.read(), name)


# ---- images referenced in a prompt ----

# @path, @"path with spaces", a quoted path, or a bare token
_CANDIDATE = re.compile(r"""(@?)(?:"([^"\r\n]+)"|'([^'\r\n]+)'|(\S+))""")


def extract_images(text: str) -> tuple[list[Image], list[str]]:
    """Images a prompt points at: `@path` (relative or absolute; quote it if it has spaces), or a bare
    absolute path, which is what dragging a file into the terminal types. A bare relative name such as
    "logo.png" is treated as a mention, not an attachment. Returns (images, problems)."""
    images: list[Image] = []
    problems: list[str] = []
    seen: set[str] = set()
    for m in _CANDIDATE.finditer(text):
        at = bool(m.group(1))
        quoted = m.group(2) if m.group(2) is not None else m.group(3)
        raw = quoted if quoted is not None else m.group(4).rstrip(".,;:!?)]}")
        if not raw.lower().endswith(IMAGE_EXTS):
            continue
        path = os.path.expanduser(raw)
        if not at and not os.path.isabs(path):
            continue
        full = os.path.abspath(path)
        if full in seen:
            continue
        seen.add(full)
        if not os.path.isfile(full):
            if at:
                problems.append(f"{raw}: file not found")
            continue
        try:
            images.append(load_image(full))
        except (OSError, ValueError) as e:
            problems.append(str(e))
    return images, problems


# ---- clipboard ----

_PS_CLIPBOARD = r"""
[Console]::OutputEncoding = [Text.Encoding]::UTF8
Add-Type -AssemblyName System.Windows.Forms, System.Drawing
if ([Windows.Forms.Clipboard]::ContainsImage()) {
    [Windows.Forms.Clipboard]::GetImage().Save('__OUT__', [Drawing.Imaging.ImageFormat]::Png)
    'image'
} elseif ([Windows.Forms.Clipboard]::ContainsFileDropList()) {
    foreach ($f in [Windows.Forms.Clipboard]::GetFileDropList()) { 'file:' + $f }
} else {
    'none'
}
"""

NO_IMAGE = "there is no image on the clipboard (copy a screenshot or an image file first)"


def _images_from_files(paths: list[str]) -> list[Image]:
    images = [load_image(p) for p in paths if p.lower().endswith(IMAGE_EXTS) and os.path.isfile(p)]
    if not images:
        raise RuntimeError("the copied files are not PNG, JPEG, GIF or WebP images")
    return images


def _clipboard_windows(out: str) -> list[Image]:
    # Windows PowerShell 5.1 ships with WinForms; -STA is required for clipboard access
    ps = shutil.which("powershell")
    if not ps:
        raise RuntimeError("PowerShell was not found, so the clipboard can't be read")
    script = _PS_CLIPBOARD.replace("__OUT__", out.replace("'", "''"))
    encoded = base64.b64encode(script.encode("utf-16-le")).decode("ascii")
    proc = subprocess.run(
        [ps, "-NoProfile", "-NonInteractive", "-STA", "-EncodedCommand", encoded],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
    )
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if proc.returncode != 0 or not lines:
        raise RuntimeError(f"could not read the clipboard: {proc.stderr.strip()[:300] or 'no output'}")
    if lines[0] == "image":
        with open(out, "rb") as f:
            return [image_from_bytes(f.read(), "clipboard")]
    files = [line[len("file:") :] for line in lines if line.startswith("file:")]
    if files:
        return _images_from_files(files)
    raise RuntimeError(NO_IMAGE)


def _clipboard_macos(out: str) -> list[Image]:
    proc = subprocess.run(
        [
            "osascript",
            "-e", f'set f to open for access POSIX file "{out}" with write permission',
            "-e", "set eof f to 0",
            "-e", "write (the clipboard as «class PNGf») to f",
            "-e", "close access f",
        ],
        capture_output=True,
        timeout=30,
    )
    if proc.returncode != 0 or os.path.getsize(out) == 0:
        raise RuntimeError(NO_IMAGE)
    with open(out, "rb") as f:
        return [image_from_bytes(f.read(), "clipboard")]


def _clipboard_linux() -> list[Image]:
    tools = [
        ["wl-paste", "--no-newline", "--type", "image/png"],
        ["xclip", "-selection", "clipboard", "-t", "image/png", "-o"],
    ]
    if not any(shutil.which(cmd[0]) for cmd in tools):
        raise RuntimeError("reading images from the clipboard on Linux needs wl-paste (Wayland) or xclip (X11)")
    for cmd in tools:
        if shutil.which(cmd[0]):
            proc = subprocess.run(cmd, capture_output=True, timeout=30)
            if proc.returncode == 0 and sniff_media_type(proc.stdout):
                return [image_from_bytes(proc.stdout, "clipboard")]
    raise RuntimeError(NO_IMAGE)


def clipboard_images() -> list[Image]:
    """The image(s) on the clipboard: a copied screenshot/picture, or (on Windows) copied image files.
    Raises RuntimeError with a readable reason when there are none."""
    if sys.platform not in ("win32", "darwin"):
        return _clipboard_linux()
    fd, out = tempfile.mkstemp(prefix="gencode-clip-", suffix=".png")
    os.close(fd)
    try:
        return _clipboard_windows(out) if sys.platform == "win32" else _clipboard_macos(out)
    except (OSError, subprocess.SubprocessError) as e:
        raise RuntimeError(f"could not read the clipboard: {e}") from None
    finally:
        try:
            os.remove(out)
        except OSError:
            pass


# ---- images in the history ----


def _note(images: list[Image]) -> str:
    return "\n".join(f"[image no longer attached: {im.name}]" for im in images)


def without_images(m: Message, dropped: list[Image], kept: list[Image]) -> Message:
    """A copy of a message keeping only `kept`, with a note naming the images that were dropped."""
    return dataclasses.replace(m, images=kept, content=f"{m.content}\n{_note(dropped)}".strip())  # type: ignore[arg-type]


def limit_images(messages: list[Message], keep: int = KEEP_IMAGES) -> list[Message]:
    """A copy of the history in which only the `keep` most recent images are still attached, so a long
    session doesn't re-send every screenshot with every request. The history itself is not changed."""
    out: list[Message] = []
    remaining = keep
    for m in reversed(messages):
        images = getattr(m, "images", None)
        if images:
            if len(images) <= remaining:
                remaining -= len(images)
            else:
                split = len(images) - remaining
                m = without_images(m, images[:split], images[split:])
                remaining = 0
        out.append(m)
    out.reverse()
    return out


def drop_old_images(messages: list[Message], keep: int = KEEP_IMAGES) -> int:
    """Like limit_images, but in place; returns how many images were removed."""
    removed = 0
    for i, m in enumerate(limit_images(messages, keep)):
        if m is not messages[i]:
            removed += len(messages[i].images) - len(m.images)  # type: ignore[union-attr]
            messages[i] = m
    return removed


def has_images(messages: list[Message]) -> bool:
    return any(getattr(m, "images", None) for m in messages)


def strip_images(messages: list[Message]) -> int:
    """Remove every image from the history in place (e.g. the model turned out not to support images)."""
    removed = 0
    for i, m in enumerate(messages):
        images = getattr(m, "images", None)
        if images:
            removed += len(images)
            messages[i] = without_images(m, images, [])
    return removed
