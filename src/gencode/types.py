from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Literal, Protocol, Union

StopReason = Literal["stop", "length", "toolUse"]


@dataclass
class Usage:
    input: int = 0
    output: int = 0


@dataclass
class TextBlock:
    text: str
    type: str = "text"


@dataclass
class ToolCallBlock:
    id: str
    name: str
    arguments: dict[str, Any]
    type: str = "toolCall"


ContentBlock = Union[TextBlock, ToolCallBlock]


@dataclass
class Image:
    media_type: str  # "image/png", "image/jpeg", "image/gif" or "image/webp"
    data: str  # base64, encoded once when loaded
    name: str  # file name or "clipboard", for display and history notes
    size: int  # raw size in bytes


@dataclass
class UserMessage:
    content: str
    images: list[Image] = field(default_factory=list)
    role: str = "user"


@dataclass
class AssistantMessage:
    content: list[ContentBlock]
    usage: Usage
    stop_reason: StopReason
    role: str = "assistant"


@dataclass
class ToolResultMessage:
    tool_call_id: str
    tool_name: str
    content: str
    is_error: bool
    images: list[Image] = field(default_factory=list)  # e.g. from view_image
    role: str = "toolResult"


Message = Union[UserMessage, AssistantMessage, ToolResultMessage]


@dataclass
class ToolOutput:
    """What a tool returns when it has more than text to give back."""

    text: str
    images: list[Image] = field(default_factory=list)
    display: str | None = None  # shown to the user only (e.g. a diff); the model gets `text`


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    execute: Callable[[dict[str, Any]], Union[str, ToolOutput]]
    # True for tools that only read, so several calls in one turn can run at the same time
    parallel_safe: bool = False


# stream events
@dataclass
class TextDelta:
    delta: str


@dataclass
class Done:
    message: AssistantMessage


StreamEvent = Union[TextDelta, Done]


class Provider(Protocol):
    name: str

    def context_window(self, model: str) -> int | None:
        """The model's context size in tokens, or None if unknown."""
        ...

    def stream(
        self,
        messages: list[Message],
        model: str,
        system: str | None = None,
        tools: list[Tool] | None = None,
    ) -> Iterator[StreamEvent]: ...
