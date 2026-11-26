from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any, Iterator

from ._ssl import ssl_context
from ..images import limit_images
from ..types import (
    AssistantMessage,
    ContentBlock,
    Done,
    Image,
    Message,
    StopReason,
    TextBlock,
    TextDelta,
    Tool,
    ToolCallBlock,
    Usage,
)

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"


def user_content(text: str, images: list[Image]) -> str | list[dict[str, Any]]:
    """Plain text, or OpenAI-style content parts when there are images."""
    if not images:
        return text
    parts: list[dict[str, Any]] = [{"type": "text", "text": text}] if text else []
    parts += [
        {"type": "image_url", "image_url": {"url": f"data:{im.media_type};base64,{im.data}"}} for im in images
    ]
    return parts


# our messages -> OpenAI-style chat format (what OpenRouter speaks)
def to_openai(messages: list[Message]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    tool_images: list[Image] = []

    def flush_tool_images() -> None:
        # tool messages can only hold text, so images from tools (view_image) go in a user message
        # right after that turn's tool results; the API requires the tool results to come first
        if tool_images:
            note = "Images from the tool results above: " + ", ".join(im.name for im in tool_images)
            out.append({"role": "user", "content": user_content(note, list(tool_images))})
            tool_images.clear()

    for m in messages:
        if m.role != "toolResult":
            flush_tool_images()
        if m.role == "user":
            out.append({"role": "user", "content": user_content(m.content, m.images)})
        elif m.role == "assistant":
            text = "".join(b.text for b in m.content if isinstance(b, TextBlock))
            calls = [b for b in m.content if isinstance(b, ToolCallBlock)]
            msg: dict[str, Any] = {"role": "assistant", "content": text or None}
            if calls:
                # OpenAI wants arguments as a JSON string
                msg["tool_calls"] = [
                    {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": json.dumps(c.arguments)}}
                    for c in calls
                ]
            out.append(msg)
        else:  # toolResult -> role "tool", linked by tool_call_id
            out.append({"role": "tool", "tool_call_id": m.tool_call_id, "content": m.content})
            tool_images.extend(m.images)
    flush_tool_images()
    return out


class OpenRouterProvider:
    name = "openrouter"

    def __init__(self, base_url: str, api_key: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.chat_url = f"{self.base_url}/chat/completions"
        self.api_key = api_key

    def context_window(self, model: str) -> int | None:
        # the public model list has each model's context_length; no API key needed
        try:
            with urllib.request.urlopen(f"{self.base_url}/models", context=ssl_context(), timeout=15) as resp:
                data = json.load(resp)
        except (OSError, ValueError):
            return None
        for m in data.get("data") or []:
            if m.get("id") == model:
                n = m.get("context_length") or (m.get("top_provider") or {}).get("context_length")
                return n if isinstance(n, int) and n > 0 else None
        return None

    def stream(
        self,
        messages: list[Message],
        model: str,
        system: str | None = None,
        tools: list[Tool] | None = None,
    ) -> Iterator[Any]:
        tools = tools or []
        chat = to_openai(limit_images(messages))
        if system:
            chat = [{"role": "system", "content": system}, *chat]

        body: dict[str, Any] = {"model": model, "messages": chat, "stream": True}
        if tools:
            body["tools"] = [
                {
                    "type": "function",
                    "function": {"name": t.name, "description": t.description, "parameters": t.parameters},
                }
                for t in tools
            ]

        req = urllib.request.Request(
            self.chat_url,
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
                "X-Title": "gencode",
            },
        )
        try:
            resp = urllib.request.urlopen(req, context=ssl_context())
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"OpenRouter error {e.code}: {e.read().decode('utf-8', 'replace')}") from e

        text = ""
        partial: dict[int, dict[str, str]] = {}  # tool call index -> pieces, arguments arrive in fragments
        usage = Usage()
        stop_reason: StopReason = "stop"

        # the response is server-sent events: "data: {json}" lines, ending with "data: [DONE]"
        with resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue  # blank lines and ": OPENROUTER PROCESSING" keep-alives
                payload = line[len("data:") :].strip()
                if payload == "[DONE]":
                    break
                chunk = json.loads(payload)
                if "error" in chunk:
                    raise RuntimeError(f"OpenRouter error: {chunk['error']}")
                if chunk.get("usage"):
                    usage = Usage(chunk["usage"].get("prompt_tokens", 0), chunk["usage"].get("completion_tokens", 0))
                for choice in chunk.get("choices") or []:
                    delta = choice.get("delta") or {}
                    if delta.get("content"):
                        text += delta["content"]
                        yield TextDelta(delta["content"])
                    for tc in delta.get("tool_calls") or []:
                        slot = partial.setdefault(tc.get("index", 0), {"id": "", "name": "", "args": ""})
                        fn = tc.get("function") or {}
                        slot["id"] = tc.get("id") or slot["id"]
                        slot["name"] += fn.get("name") or ""
                        slot["args"] += fn.get("arguments") or ""
                    if choice.get("finish_reason") == "length":
                        stop_reason = "length"

        calls: list[ToolCallBlock] = []
        for i, slot in sorted(partial.items()):
            try:
                args = json.loads(slot["args"]) if slot["args"] else {}
            except json.JSONDecodeError:
                # let the loop report the broken JSON back to the model
                args = {"__parse_error__": slot["args"]}
            calls.append(ToolCallBlock(id=slot["id"] or f"call_{i}", name=slot["name"], arguments=args))

        content: list[ContentBlock] = [TextBlock(text)] if text else []
        content.extend(calls)
        if calls:
            stop_reason = "toolUse"

        yield Done(AssistantMessage(content=content, usage=usage, stop_reason=stop_reason))


def create_openrouter(api_key: str) -> OpenRouterProvider:
    return OpenRouterProvider(base_url=os.environ.get("OPENROUTER_BASE_URL", DEFAULT_BASE_URL), api_key=api_key)
