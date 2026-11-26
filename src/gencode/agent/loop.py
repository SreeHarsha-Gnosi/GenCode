from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass
from typing import Callable

from ..types import (
    AssistantMessage,
    Done,
    Image,
    Message,
    Provider,
    TextDelta,
    Tool,
    ToolCallBlock,
    ToolOutput,
    ToolResultMessage,
)
from .context import estimate_tokens, overhead_tokens, trim_history

MAX_PARALLEL = 8

# set when the user presses Ctrl+C, so agents running on other threads (parallel sub-agents) stop too;
# main.py clears it before each new prompt
CANCEL = threading.Event()


class Cancelled(KeyboardInterrupt):
    """Raised inside an agent after the user cancelled; behaves like Ctrl+C."""


class MaxTurnsError(RuntimeError):
    """The agent used up its turns. The history is still valid, so the user can say 'continue'."""


def reset_cancel() -> None:
    CANCEL.clear()


def _check_cancel() -> None:
    if CANCEL.is_set():
        raise Cancelled()


# events handed to on_event: dicts with a "type" key
#   {"type": "text", "delta": str}
#   {"type": "tool_start", "call": ToolCallBlock}
#   {"type": "tool_end", "call": ToolCallBlock, "result": str, "is_error": bool, "display": str | None}
#   {"type": "turn_end", "message": AssistantMessage, "context": int, "budget": int}  (last two if budgeted)
#   {"type": "context_trimmed", "before": int, "after": int, "budget": int, "outputs": int, "args": int,
#    "images": int, "collapsed": int, "dropped": int, "still_over": bool}
# tool events can come from several threads at once when tools run in parallel
@dataclass
class AgentOptions:
    provider: Provider
    model: str
    tools: list[Tool]
    messages: list[Message]
    on_event: Callable[[dict], None]
    system: str | None = None
    max_turns: int = 50  # big projects need many grep/read/edit rounds
    context_tokens: int | None = None  # the model's context budget; None means never trim


@dataclass
class _Result:
    text: str
    is_error: bool
    images: list[Image]


def _find_tool(opts: AgentOptions, call: ToolCallBlock) -> Tool | None:
    return next((t for t in opts.tools if t.name == call.name), None)


def _parallel_ok(opts: AgentOptions, call: ToolCallBlock) -> bool:
    tool = _find_tool(opts, call)
    return tool is not None and tool.parallel_safe and "__parse_error__" not in call.arguments


def _run_tool(opts: AgentOptions, call: ToolCallBlock) -> _Result:
    _check_cancel()
    opts.on_event({"type": "tool_start", "call": call})
    is_error = False
    images: list[Image] = []
    display = None
    try:
        if "__parse_error__" in call.arguments:
            raise ValueError(f"tool arguments were not valid JSON: {call.arguments['__parse_error__']!r}")
        tool = _find_tool(opts, call)
        if tool is None:
            raise ValueError(f"unknown tool name {call.name}")
        output = tool.execute(call.arguments)
        if isinstance(output, ToolOutput):
            result, images, display = output.text, output.images, output.display
        else:
            result = output
    except Exception as e:  # tool errors go back to the model, not up the stack
        result = f"Error: {e}"
        is_error = True
    opts.on_event({"type": "tool_end", "call": call, "result": result, "is_error": is_error, "display": display})
    return _Result(result, is_error, images)


def _run_parallel(opts: AgentOptions, calls: list[ToolCallBlock]) -> list[_Result]:
    pool = ThreadPoolExecutor(max_workers=min(MAX_PARALLEL, len(calls)))
    try:
        futures = [pool.submit(_run_tool, opts, call) for call in calls]
        pending = set(futures)
        while pending:  # wait in short steps: a blocking wait can't be interrupted by Ctrl+C on Windows
            _, pending = wait(pending, timeout=0.25)
        return [f.result() for f in futures]
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def _run_calls(opts: AgentOptions, calls: list[ToolCallBlock], done: list[_Result]) -> None:
    """Run a turn's tool calls in order, but run each stretch of consecutive read-only calls at the same
    time. Calls that change things (edit, write, shell, ...) or ask the user run alone, so the model's
    order still holds: an edit followed by a read sees the edited file."""
    i = 0
    while i < len(calls):
        j = i + 1
        if _parallel_ok(opts, calls[i]):
            while j < len(calls) and _parallel_ok(opts, calls[j]):
                j += 1
        group = calls[i:j]
        done.extend(_run_parallel(opts, group) if len(group) > 1 else [_run_tool(opts, group[0])])
        i = j


def run_agent(opts: AgentOptions) -> None:
    overhead = overhead_tokens(opts.system, opts.tools) if opts.context_tokens else 0
    for _ in range(opts.max_turns):
        _check_cancel()
        if opts.context_tokens:
            stats = trim_history(opts.messages, overhead, opts.context_tokens)
            if stats:
                opts.on_event({"type": "context_trimmed", **stats})

        assistant: AssistantMessage | None = None
        stream = opts.provider.stream(opts.messages, opts.model, opts.system, opts.tools)
        try:
            for event in stream:
                _check_cancel()
                if isinstance(event, TextDelta):
                    opts.on_event({"type": "text", "delta": event.delta})
                elif isinstance(event, Done):
                    assistant = event.message
        finally:
            close = getattr(stream, "close", None)
            if close:
                close()  # if we stopped early, this closes the HTTP response too
        if assistant is None:
            raise RuntimeError("stream ended without a done event")

        opts.messages.append(assistant)
        turn_end: dict = {"type": "turn_end", "message": assistant}
        if opts.context_tokens:
            turn_end["context"] = estimate_tokens(opts.messages, overhead)
            turn_end["budget"] = opts.context_tokens
        opts.on_event(turn_end)

        if assistant.stop_reason != "toolUse":
            return

        calls = [b for b in assistant.content if isinstance(b, ToolCallBlock)]
        done: list[_Result] = []
        try:
            _run_calls(opts, calls, done)
        except KeyboardInterrupt:
            CANCEL.set()  # stop sub-agents still running on other threads
            # every tool call needs a result, or OpenAI-style APIs reject the whole history from now on
            for call, r in zip(calls, done):
                opts.messages.append(ToolResultMessage(call.id, call.name, r.text, r.is_error, r.images))
            for call in calls[len(done) :]:
                opts.messages.append(ToolResultMessage(call.id, call.name, "Error: interrupted by the user", True))
            raise
        for call, r in zip(calls, done):
            opts.messages.append(ToolResultMessage(call.id, call.name, r.text, r.is_error, r.images))
    raise MaxTurnsError(f"stopped after {opts.max_turns} turns; type 'continue' to let it keep going")
