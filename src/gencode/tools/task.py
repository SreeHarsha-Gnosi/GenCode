from __future__ import annotations

import os
import threading
from typing import Callable

from ..agent.loop import CANCEL, AgentOptions, Cancelled, MaxTurnsError, run_agent
from ..types import AssistantMessage, Message, Provider, TextBlock, Tool, UserMessage

SUBAGENT_PROMPT = (
    "You are a read-only research sub-agent working in the user's current folder; all paths are relative to it. "
    "Another agent gave you a question about this codebase. Answer it using code_nav, grep, find, ls, stat, read "
    "and view_image. You cannot change files or run commands. The codebase may be large: use code_nav to find "
    "definitions and references, grep (filesOnly first) for other text, then read only the relevant line ranges "
    "with offset/limit. Independent lookups requested in the same turn run in parallel. "
    "When you are done, reply with a concise report. It is the only thing the other agent will see, so include "
    "the answer, the relevant file paths with line numbers, and short code excerpts only where they are essential."
)
OUT_OF_TURNS = "You have run out of tool calls. Do not call any more tools; reply now with your findings so far."


def _parallel_limit() -> int:
    value = os.environ.get("GENCODE_PARALLEL_TASKS", "").strip()
    return max(int(value), 1) if value.isdigit() else 2


# A local GPU serves one model; several sub-agents at once share it and each needs its own context
# memory, so only a couple run together and the rest wait their turn.
_SLOTS = threading.BoundedSemaphore(_parallel_limit())


def _last_text(messages: list[Message]) -> str:
    for m in reversed(messages):
        if isinstance(m, AssistantMessage):
            text = "".join(b.text for b in m.content if isinstance(b, TextBlock)).strip()
            if text:
                return text
    return ""


def make_task_tool(
    provider: Provider,
    model: str,
    tools: list[Tool],
    on_event: Callable[[dict], None],
    max_turns: int = 30,
    context_tokens: int | None = None,
) -> Tool:
    """The task tool needs the session's provider and model, so main.py builds it after setup."""

    def _execute(args: dict) -> str:
        prompt = str(args.get("prompt") or "").strip()
        if not prompt:
            raise ValueError("missing 'prompt'")
        label = str(args.get("description") or prompt)[:40]

        def labelled(event: dict) -> None:  # parallel sub-agents print side by side; say whose line it is
            on_event({**event, "task": label})

        # a fresh history: the sub-agent's reading never lands in the main agent's context, only its report does
        messages: list[Message] = [UserMessage(prompt)]

        def run(turns: int) -> None:
            run_agent(
                AgentOptions(
                    provider=provider,
                    model=model,
                    tools=tools,
                    messages=messages,
                    system=SUBAGENT_PROMPT,
                    on_event=labelled,
                    max_turns=turns,
                    context_tokens=context_tokens,  # sub-agents read a lot, so they get trimmed too
                )
            )

        while not _SLOTS.acquire(timeout=0.25):
            if CANCEL.is_set():
                raise Cancelled()
        try:
            try:
                run(max_turns)
            except MaxTurnsError:
                messages.append(UserMessage(OUT_OF_TURNS))
                try:
                    run(1)
                except MaxTurnsError:
                    pass
        finally:
            _SLOTS.release()
        return _last_text(messages) or "(the sub-agent finished without a report)"

    return Tool(
        name="task",
        description=(
            "Hand a research question about the codebase to a sub-agent. It explores with its own fresh context "
            "(read-only: code_nav, grep, find, ls, stat, read, view_image) and returns only a written report, so "
            "your own context stays small. Use it for broad questions in big projects, e.g. 'how does order checkout "
            "flow from the API to the database', 'find every caller of calculate_tax and what they pass'. Several "
            "task calls in one turn run in parallel. The sub-agent cannot see this conversation, so make the prompt "
            "self-contained."
        ),
        parameters={
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "The full question, with any context the sub-agent needs"},
                "description": {"type": "string", "description": "A 3-6 word label shown to the user"},
            },
            "required": ["prompt"],
        },
        execute=_execute,
        parallel_safe=True,
    )
