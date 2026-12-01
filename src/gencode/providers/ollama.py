from __future__ import annotations

import http.client
import json
import os
import urllib.error
import urllib.request
from typing import Any, Iterator

from .ollama_server import DEFAULT_BASE_URL, OllamaConnectionError, explain_connection_error, open_ollama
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

DEFAULT_NUM_CTX = 32768  # override with GENCODE_NUM_CTX; Ollama's own default is only 4096


# our messages -> Ollama native /api/chat format
def to_ollama(messages: list[Message]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    tool_images: list[Image] = []

    def flush_tool_images() -> None:
        # images from tools (view_image) go in a user message right after that turn's tool results
        if tool_images:
            out.append(
                {
                    "role": "user",
                    "content": "Images from the tool results above: " + ", ".join(im.name for im in tool_images),
                    "images": [im.data for im in tool_images],
                }
            )
            tool_images.clear()

    for m in messages:
        if m.role != "toolResult":
            flush_tool_images()
        if m.role == "user":
            msg: dict[str, Any] = {"role": "user", "content": m.content}
            if m.images:
                msg["images"] = [im.data for im in m.images]  # Ollama takes plain base64, no data: prefix
            out.append(msg)
        elif m.role == "assistant":
            text = "".join(b.text for b in m.content if isinstance(b, TextBlock))
            calls = [b for b in m.content if isinstance(b, ToolCallBlock)]
            msg = {"role": "assistant", "content": text}
            if calls:
                # unlike OpenAI, the native API takes arguments as an object, not a JSON string
                msg["tool_calls"] = [
                    {"function": {"name": c.name, "arguments": c.arguments}} for c in calls
                ]
            out.append(msg)
        else:  # toolResult -> its own message with role "tool"
            out.append({"role": "tool", "tool_name": m.tool_name, "content": m.content})
            tool_images.extend(m.images)
    flush_tool_images()
    return out


class OllamaProvider:
    name = "ollama"

    def __init__(self, base_url: str, num_ctx: int) -> None:
        # accept an old-style ".../v1" URL too; the native API lives at the root
        base_url = base_url.rstrip("/")
        if base_url.endswith("/v1"):
            base_url = base_url[: -len("/v1")]
        self.base_url = base_url
        self.chat_url = f"{base_url}/api/chat"
        self.num_ctx = num_ctx

    def context_window(self, model: str) -> int | None:
        # we set num_ctx on every request, so that is the window, whatever the model's default
        return self.num_ctx

    def _lines(self, resp: Any) -> Iterator[bytes]:
        try:
            yield from resp
        except (OSError, http.client.HTTPException) as e:
            raise OllamaConnectionError(
                f"lost the connection to {self.base_url} before the reply was complete ({e}); please try again"
            ) from e

    def stream(
        self,
        messages: list[Message],
        model: str,
        system: str | None = None,
        tools: list[Tool] | None = None,
    ) -> Iterator[Any]:
        tools = tools or []
        chat = to_ollama(limit_images(messages))
        if system:
            chat = [{"role": "system", "content": system}, *chat]

        body: dict[str, Any] = {
            "model": model,
            "messages": chat,
            "stream": True,
            "options": {"num_ctx": self.num_ctx},
        }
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
            headers={"Content-Type": "application/json"},
        )
        try:
            # no time limit: loading a large model or reading a long prompt can take minutes
            resp = open_ollama(req)
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"Ollama error {e.code}: {e.read().decode('utf-8', 'replace')}") from e
        except (OSError, http.client.HTTPException) as e:
            raise OllamaConnectionError(explain_connection_error(self.base_url, e)) from e

        text = ""
        calls: list[ToolCallBlock] = []
        usage = Usage()
        stop_reason: StopReason = "stop"

        # the response is NDJSON: one JSON object per line, ending with one that has "done": true
        finished = False
        with resp:  # closes the connection right away if the user cancels
            for line in self._lines(resp):
                if not line.strip():
                    continue
                try:
                    chunk = json.loads(line)
                except ValueError:
                    raise OllamaConnectionError(f"{self.base_url} sent an incomplete or invalid reply; please try again") from None
                if "error" in chunk:
                    raise RuntimeError(f"Ollama error: {chunk['error']}")
                msg = chunk.get("message") or {}
                if msg.get("content"):
                    text += msg["content"]
                    yield TextDelta(msg["content"])
                # tool calls arrive whole (arguments already parsed), not in pieces
                for tc in msg.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    args = fn.get("arguments") or {}
                    if isinstance(args, str):
                        try:
                            args = json.loads(args) if args else {}
                        except json.JSONDecodeError:
                            # small local models sometimes emit broken JSON; let the loop report it to the model
                            args = {"__parse_error__": args}
                    calls.append(
                        ToolCallBlock(id=tc.get("id") or f"call_{len(calls)}", name=fn.get("name", ""), arguments=args)
                    )
                if chunk.get("done"):
                    finished = True
                    if chunk.get("done_reason") == "length":
                        stop_reason = "length"
                    usage = Usage(chunk.get("prompt_eval_count", 0), chunk.get("eval_count", 0))

        if not finished:  # never act on half a reply, e.g. when the network or the server went down
            raise OllamaConnectionError(f"{self.base_url} closed the connection before the reply was complete; please try again")

        content: list[ContentBlock] = [TextBlock(text)] if text else []
        content.extend(calls)
        if calls:
            stop_reason = "toolUse"

        yield Done(AssistantMessage(content=content, usage=usage, stop_reason=stop_reason))


def create_ollama(base_url: str | None = None) -> OllamaProvider:
    return OllamaProvider(
        base_url=base_url or os.environ.get("OLLAMA_BASE_URL") or DEFAULT_BASE_URL,
        num_ctx=int(os.environ.get("GENCODE_NUM_CTX", DEFAULT_NUM_CTX)),
    )
