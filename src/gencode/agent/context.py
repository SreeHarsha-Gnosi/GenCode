"""Keeping the conversation inside the model's context window.

Every request re-sends the whole history. On a big project it fills up with old file reads and command
output, and when a prompt is too long Ollama silently drops the *oldest* messages, which are usually the
user's request. So before each request, if the history is past TRIM_AT of the budget, it is shrunk to
TRIM_TO, least valuable first:

  1. images that are no longer sent anyway
  2. output of old tool calls, replaced by a note saying how to get it again
  3. long arguments of old tool calls (file contents passed to write/edit)
  4. the same for everything except the latest turn, and old sub-agent reports
  5. images outside the latest turn
  6. old turns that are nothing but trimmed output by now (the call and its results together)
  7. as a last resort, the oldest exchanges

The user's messages, the model's replies, the newest todo list and the latest turn are kept. Trimming
well below the trigger means it happens rarely, instead of a little on every request.
"""

from __future__ import annotations

import dataclasses
import json
from typing import Any

from ..images import KEEP_IMAGES, drop_old_images, without_images
from ..types import AssistantMessage, Message, TextBlock, Tool, ToolCallBlock, ToolResultMessage, UserMessage

CHARS_PER_TOKEN = 3.5  # rough average for code and English; real tokenizers vary by model
IMAGE_TOKENS = 1000  # rough cost of one image; varies a lot between vision models
TRIM_AT = 0.70  # start trimming here, leaving room for the model's reply (Ollama counts it in num_ctx)
TRIM_TO = 0.50
MIN_TRIM_CHARS = 400  # small results ("edited x.py: ...") cost little and say a lot; keep them
ARG_KEEP_CHARS = 300
TRIMMED_PREFIX = "[output removed to save context"
DROPPED_NOTE = "[Earlier parts of this conversation were removed to fit the context window.]"


def _tokens(chars: int) -> int:
    return int(chars / CHARS_PER_TOKEN)


def message_tokens(m: Message) -> int:
    if isinstance(m, AssistantMessage):
        chars = 0
        for b in m.content:
            if isinstance(b, TextBlock):
                chars += len(b.text)
            else:
                chars += len(b.name) + len(json.dumps(b.arguments, ensure_ascii=False))
    else:
        chars = len(m.content)
    return _tokens(chars) + 4 + IMAGE_TOKENS * len(getattr(m, "images", None) or [])


def overhead_tokens(system: str | None, tools: list[Tool]) -> int:
    """The system prompt and tool definitions, which are sent with every request too."""
    chars = len(system or "")
    chars += sum(len(t.name) + len(t.description) + len(json.dumps(t.parameters)) for t in tools)
    return _tokens(chars) + 20


def estimate_tokens(messages: list[Message], overhead: int = 0) -> int:
    return overhead + sum(message_tokens(m) for m in messages)


class _Trimmer:
    def __init__(self, messages: list[Message], overhead: int, target: float) -> None:
        self.messages = messages
        self.overhead = overhead
        self.target = target
        self.total = estimate_tokens(messages, overhead)
        self.counts = {"outputs": 0, "args": 0, "images": 0, "collapsed": 0, "dropped": 0}

    def done(self) -> bool:
        return self.total <= self.target

    def replace(self, i: int, new: Message) -> None:
        self.total += message_tokens(new) - message_tokens(self.messages[i])
        self.messages[i] = new

    def recount(self) -> None:
        self.total = estimate_tokens(self.messages, self.overhead)


def _protected_start(messages: list[Message], turns: int) -> int:
    """Index of the `turns`-th last assistant message: it and everything after it stay untouched."""
    seen = 0
    for i in range(len(messages) - 1, -1, -1):
        if isinstance(messages[i], AssistantMessage):
            seen += 1
            if seen == turns:
                return i
    return 0


def _placeholder(m: ToolResultMessage, call: ToolCallBlock | None) -> str:
    args = json.dumps(call.arguments, ensure_ascii=False) if call else "{}"
    if len(args) > 200:
        args = args[:200] + "...}"
    lines = m.content.count("\n") + 1
    return f"{TRIMMED_PREFIX}: {m.tool_name} {args} returned {lines} lines. Call it again if you need them.]"


def _trim_outputs(t: _Trimmer, end: int, include_reports: bool) -> None:
    calls = {
        c.id: c
        for m in t.messages
        if isinstance(m, AssistantMessage)
        for c in m.content
        if isinstance(c, ToolCallBlock)
    }
    latest_todo = max(
        (i for i, m in enumerate(t.messages) if isinstance(m, ToolResultMessage) and m.tool_name == "todo"),
        default=-1,
    )
    for i in range(end):
        if t.done():
            return
        m = t.messages[i]
        if not isinstance(m, ToolResultMessage) or i == latest_todo or m.content.startswith(TRIMMED_PREFIX):
            continue
        if len(m.content) < MIN_TRIM_CHARS and not m.images:
            continue
        if m.tool_name == "task" and not include_reports:
            continue  # a sub-agent's report is already a summary; keep it as long as possible
        t.replace(i, dataclasses.replace(m, content=_placeholder(m, calls.get(m.tool_call_id)), images=[]))
        t.counts["outputs"] += 1


def _shorten(value: Any) -> Any:
    if isinstance(value, str) and len(value) > ARG_KEEP_CHARS:
        return f"{value[:ARG_KEEP_CHARS]}... [{len(value) - ARG_KEEP_CHARS} characters removed to save context]"
    if isinstance(value, list):
        return [_shorten(v) for v in value]
    if isinstance(value, dict):
        return {k: _shorten(v) for k, v in value.items()}
    return value


def _trim_args(t: _Trimmer, end: int) -> None:
    for i in range(end):
        if t.done():
            return
        m = t.messages[i]
        if not isinstance(m, AssistantMessage):
            continue
        content = []
        changed = False
        for b in m.content:
            if isinstance(b, ToolCallBlock) and isinstance(b.arguments, dict):
                short = _shorten(b.arguments)
                if short != b.arguments:
                    b = dataclasses.replace(b, arguments=short)
                    changed = True
            content.append(b)
        if changed:
            t.replace(i, dataclasses.replace(m, content=content))
            t.counts["args"] += 1


def _trim_images(t: _Trimmer, end: int) -> None:
    for i in range(end):
        if t.done():
            return
        m = t.messages[i]
        images = getattr(m, "images", None)
        if images:
            t.replace(i, without_images(m, images, []))
            t.counts["images"] += len(images)


def _collapse_trimmed_turns(t: _Trimmer, end: int) -> None:
    """Remove old turns that are only placeholders by now: an assistant message with no text whose tool
    results were all trimmed. Each still costs ~90 tokens, which adds up over a long task. The call and
    its results go together, so the history stays valid; edits and other short results are never trimmed,
    so turns that changed something stay."""
    msgs = t.messages
    i = 0
    while i < end and not t.done():
        m = msgs[i]
        if isinstance(m, AssistantMessage) and m.content and all(isinstance(b, ToolCallBlock) for b in m.content):
            j = i + 1
            while j < len(msgs) and isinstance(msgs[j], ToolResultMessage):
                j += 1
            results = msgs[i + 1 : j]
            if j <= end and results and all(r.content.startswith(TRIMMED_PREFIX) for r in results):  # type: ignore[union-attr]
                t.total -= sum(message_tokens(x) for x in msgs[i:j])
                del msgs[i:j]
                end -= j - i
                t.counts["collapsed"] += 1
                continue
        i += 1


def _drop_oldest(t: _Trimmer) -> None:
    """Drop whole exchanges (a user message and everything up to the next one), oldest first.
    The latest exchange always stays, and cutting only at user messages keeps every tool call paired
    with its result."""
    msgs = t.messages
    first = 1 if msgs and isinstance(msgs[0], UserMessage) and msgs[0].content == DROPPED_NOTE else 0
    starts = [i for i in range(first, len(msgs)) if isinstance(msgs[i], UserMessage)]
    cut = first
    for nxt in starts:
        if nxt <= cut:
            continue
        if t.done():
            break
        t.total -= sum(message_tokens(m) for m in msgs[cut:nxt])
        t.counts["dropped"] += nxt - cut
        cut = nxt
    if cut > first:
        del msgs[first:cut]
        if first == 0:
            note = UserMessage(DROPPED_NOTE)
            msgs.insert(0, note)
            t.total += message_tokens(note)


def trim_history(messages: list[Message], overhead: int, budget: int) -> dict | None:
    """Shrink `messages` in place if they are past TRIM_AT of `budget` tokens.
    Returns what was done, or None when no trimming was needed."""
    before = estimate_tokens(messages, overhead)
    if before <= budget * TRIM_AT:
        return None
    t = _Trimmer(messages, overhead, budget * TRIM_TO)

    t.counts["images"] += drop_old_images(messages, KEEP_IMAGES)
    t.recount()
    recent = _protected_start(messages, 2)
    _trim_outputs(t, recent, include_reports=False)
    _trim_args(t, recent)
    latest = _protected_start(messages, 1)
    _trim_outputs(t, latest, include_reports=False)
    _trim_outputs(t, latest, include_reports=True)  # sub-agent reports only once nothing else is left
    _trim_args(t, latest)
    _trim_images(t, latest)
    _collapse_trimmed_turns(t, latest)
    if not t.done():
        _drop_oldest(t)

    return {
        "before": before,
        "after": t.total,
        "budget": budget,
        **t.counts,
        "still_over": t.total > budget * TRIM_AT,
    }
