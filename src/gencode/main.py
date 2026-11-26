from __future__ import annotations

import getpass
import os
import sys
import threading

from .agent.loop import AgentOptions, reset_cancel, run_agent
from .images import clipboard_images, describe_image, extract_images, has_images, strip_images
from .providers import PROVIDERS, get_provider
from .terminal import FENCE, read_prompt
from .tools import READ_ONLY_TOOLS, tools
from .tools.task import make_task_tool
from .types import Image, Message, Provider, ToolCallBlock, UserMessage

SYSTEM_PROMPT = (
    "You are a coding agent running in the user's current folder. All paths are relative to it.\n"
    "Tools:\n"
    "- Explore: `ls`, `find`, `grep`, `stat`, and `read` (returns numbered lines in pages; use offset/limit).\n"
    "- `code_nav`: find where a function/class is defined (with its code), every place it is used, or an outline "
    "of a file or the whole project. Prefer it over grep for code symbols.\n"
    "- `task`: hand a broad research question to a read-only sub-agent that returns a short report. "
    "Use it to explore a large codebase without filling your own context.\n"
    "- Independent lookups (read, grep, find, code_nav, stat, task) requested in the same turn run in parallel, "
    "so ask for them together.\n"
    "- Change files: `edit` for one change, `multi_edit` for several changes to one file, `write` only for new files.\n"
    "- Run commands: `shell` (use `uv` for Python projects). For servers, watchers and long builds use "
    "background: true, then `job` to read their output or stop them.\n"
    "- `view_image`: look at an image file such as a screenshot. The user can also attach images to a message.\n"
    "- `todo`: for any task with three or more steps, write a checklist first and keep it updated.\n"
    "- `ask_user`: ask when the request is ambiguous or a decision belongs to the user; "
    "never ask about what the tools can tell you.\n"
    "Big projects: files can be thousands of lines long. Locate code with `code_nav`, `grep` (filesOnly first) or `task`, "
    "read only the relevant lines, and change them with `edit` or `multi_edit`. Never rewrite a whole existing "
    "file with `write`. Look before you change anything, make changes with the tools instead of only printing "
    "code, and finish with a short summary of what you did."
)

EXIT_WORDS = {"exit", "quit"}
SELF_PRINTING = {"todo", "ask_user"}  # these tools show their own output, so tool_start stays quiet
PASTE_COMMAND = "/paste"
IMAGE_ERROR_WORDS = ("image", "vision", "multimodal", "multi-modal")
# used when a hosted model's window is unknown, and as a cap: every request re-sends the whole history,
# so a 1M-token window would mean paying for up to 1M input tokens per turn
DEFAULT_CONTEXT_TOKENS = 128_000
# tools can run on several threads at once; one lock keeps their terminal lines from mixing
PRINT_LOCK = threading.RLock()


def ask(label: str, secret: bool = False) -> str:
    # keep asking until the user types something; Ctrl+C / Ctrl+D at a setup prompt leaves gencode
    while True:
        try:
            value = (getpass.getpass(label) if secret else input(label)).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            sys.exit(0)
        if value.lower() in EXIT_WORDS:
            sys.exit(0)
        if value:
            return value


def setup() -> tuple[Provider, str]:
    # nothing is saved: provider, key and model live only in this process, i.e. this terminal session
    print("Select a provider:")
    for i, name in enumerate(PROVIDERS, 1):
        print(f"  {i}. {name}")
    while True:
        choice = ask("Provider (name or number): ").lower()
        if choice.isdigit() and 1 <= int(choice) <= len(PROVIDERS):
            choice = PROVIDERS[int(choice) - 1]
        if choice in PROVIDERS:
            break
        print(f"  pick one of: {', '.join(PROVIDERS)}")

    api_key = ask("OpenRouter API key (hidden): ", secret=True) if choice == "openrouter" else None
    model = ask("Model name: ")
    return get_provider(choice, api_key), model


def describe(call: ToolCallBlock) -> str:
    """A short, one-line view of a tool call for the terminal."""
    a = call.arguments if isinstance(call.arguments, dict) else {}
    if call.name in ("write", "edit", "view_image"):
        return str(a.get("path", ""))
    if call.name == "multi_edit":
        n = len(a["edits"]) if isinstance(a.get("edits"), list) else "?"
        return f"{a.get('path', '')} ({n} edits)"
    if call.name == "shell":
        return str(a.get("command", "")) + ("   [background]" if a.get("background") is True else "")
    if call.name == "job":
        return f"{a.get('action', 'list')} {a.get('id', '')}".strip()
    if call.name == "task":
        return str(a.get("description") or a.get("prompt", ""))[:100]
    if call.name == "code_nav":
        target = a.get("name") or (f"'{a['query']}'" if a.get("query") else "") or a.get("path") or "project"
        return f"{a.get('action', '')} {target}".strip()
    return str(a)


def resolve_context_budget(provider: Provider, model: str) -> tuple[int, str]:
    """How many tokens of history to allow, and where that number came from."""
    env = os.environ.get("GENCODE_CONTEXT_TOKENS", "").strip()
    override = int(env) if env.isdigit() and int(env) > 0 else None
    if provider.name == "ollama":
        # Ollama really works with num_ctx; a bigger budget would trim too late and Ollama would
        # silently cut the conversation instead, so the override may only lower it
        num_ctx = provider.context_window(model)
        if override and num_ctx and override > num_ctx:
            return num_ctx, (
                f"GENCODE_CONTEXT_TOKENS={override:,} is ignored because Ollama's num_ctx is {num_ctx:,}; "
                "raise GENCODE_NUM_CTX instead"
            )
        if override:
            return override, "from GENCODE_CONTEXT_TOKENS"
        if num_ctx:
            return num_ctx, "Ollama num_ctx; change it with GENCODE_NUM_CTX"
    if override:
        return override, "from GENCODE_CONTEXT_TOKENS"
    window = provider.context_window(model) if hasattr(provider, "context_window") else None
    if not window:
        return DEFAULT_CONTEXT_TOKENS, "the model's window is unknown; set GENCODE_CONTEXT_TOKENS to change"
    if window > DEFAULT_CONTEXT_TOKENS:
        return DEFAULT_CONTEXT_TOKENS, f"the model allows {window:,}; capped to keep requests affordable, set GENCODE_CONTEXT_TOKENS to change"
    return window, "the model's context window"


def k(n: int | float) -> str:
    return f"{n / 1000:.1f}k" if n < 10_000 else f"{n / 1000:.0f}k"


def describe_trim(stats: dict) -> str:
    parts = []
    if stats["outputs"]:
        parts.append(f"{stats['outputs']} old tool outputs")
    if stats["args"]:
        parts.append(f"file contents from {stats['args']} old tool calls")
    if stats["images"]:
        parts.append(f"{stats['images']} images")
    if stats.get("collapsed"):
        parts.append(f"{stats['collapsed']} old tool calls")
    if stats["dropped"]:
        parts.append(f"the {stats['dropped']} oldest messages")
    removed = ", ".join(parts) or "nothing"
    text = f"(context ~{k(stats['before'])}/{k(stats['budget'])} tokens: removed {removed}; now ~{k(stats['after'])})"
    if stats["still_over"]:
        text += "\n  (still close to the limit: the latest message or tool output is very large)"
    return text


def make_on_event(provider: Provider, model: str):
    def on_event(event: dict) -> None:
        with PRINT_LOCK:
            show(event)

    def show(event: dict) -> None:
        kind = event["type"]
        if kind == "text":
            print(event["delta"], end="", flush=True)
        elif kind == "tool_start":
            call = event["call"]
            if call.name not in SELF_PRINTING:
                print(f"\n> {call.name} {describe(call)}", flush=True)
        elif kind == "tool_end":
            call, result = event["call"], event["result"]
            if event["is_error"]:
                print(f"  [{call.name}] {result}", flush=True)
            elif event.get("display"):
                print(event["display"], flush=True)  # e.g. the diff of an edit
            elif call.name == "todo":
                print(f"\n{result}", flush=True)
            elif call.name == "ask_user":
                pass  # the user just typed the answer
            elif call.name == "view_image":
                print("  image attached", flush=True)
            elif call.name == "shell" and isinstance(call.arguments, dict) and call.arguments.get("background") is True:
                print(f"  {result.splitlines()[0]}", flush=True)
            else:
                print(f"  {len(result.splitlines())} lines", flush=True)
        elif kind == "turn_end":
            m = event["message"]
            ctx = f" | ctx ~{k(event['context'])}/{k(event['budget'])}" if "context" in event else ""
            print(f"\n[{provider.name} | {model} | in={m.usage.input} out={m.usage.output}{ctx} | {m.stop_reason}]", flush=True)
        elif kind == "context_trimmed":
            print(f"\n  {describe_trim(event)}", flush=True)

    return on_event


def make_task_on_event():
    # the sub-agent's own text stays hidden (the main agent gets its report); show only what it looks at.
    # Sub-agents can run in parallel, so each line says which one it came from.
    def on_event(event: dict) -> None:
        tag = f"    [{event.get('task') or 'task'}]"
        with PRINT_LOCK:
            if event["type"] == "tool_start":
                call = event["call"]
                print(f"{tag} {call.name} {describe(call)}", flush=True)
            elif event["type"] == "tool_end" and event["is_error"]:
                print(f"{tag}   {event['result'][:200]}", flush=True)
            elif event["type"] == "context_trimmed":
                print(f"{tag} {describe_trim(event)}", flush=True)

    return on_event


def is_paste_command(prompt: str) -> bool:
    head = prompt[: len(PASTE_COMMAND) + 1].lower()
    return head == PASTE_COMMAND or (head.startswith(PASTE_COMMAND) and head[-1].isspace())


def paste_from_clipboard(prompt: str, staged: list[Image]) -> str:
    """Handle '/paste [message]': add the clipboard image(s) to `staged`. Returns the message to send now,
    or "" when there is nothing to send yet (no message typed, or the clipboard had no image)."""
    rest = prompt[len(PASTE_COMMAND) :].strip()
    try:
        pasted = clipboard_images()
    except RuntimeError as e:
        print(f"  {e}" + ("; message not sent" if rest else ""))
        return ""
    staged.extend(pasted)
    for image in pasted:
        print(f"  (image from clipboard: {describe_image(image)})")
    if not rest:
        print("  type your message and the image will be sent with it")
    return rest


def attach_from_prompt(prompt: str) -> list[Image]:
    images, problems = extract_images(prompt)
    for problem in problems:
        print(f"  (not attached: {problem})")
    for image in images:
        print(f"  (attached image: {describe_image(image)})")
    return images


def recover_from_image_error(error: Exception, messages: list[Message]) -> None:
    """If the model rejected images, drop them from the history; otherwise every later request fails too."""
    text = str(error).lower()
    if has_images(messages) and any(word in text for word in IMAGE_ERROR_WORDS):
        removed = strip_images(messages)
        print(
            f"  This model doesn't seem to accept images, so {removed} image(s) were removed from the conversation.\n"
            "  To work with images, use a vision model: e.g. qwen2.5vl, gemma3 or llama3.2-vision on Ollama,\n"
            "  or openai/gpt-4o-mini, google/gemini-2.5-flash or anthropic/claude-sonnet-4 on OpenRouter.",
            file=sys.stderr,
        )


def main() -> None:
    # keep Windows consoles from choking on non-ASCII model output
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    print(f"gencode - coding agent working in {os.getcwd()}\n(type 'exit' to quit)\n")
    provider, model = setup()
    print(f"\nUsing {provider.name}/{model}. Ask me to do something.")
    print(f"Pasted multi-line text is sent as one message; to type several lines, put {FENCE} on a line before and after.")
    print(f"Images: write @path/to/screenshot.png, drag an image file into the terminal, or type {PASTE_COMMAND} for the clipboard.")
    budget, why = resolve_context_budget(provider, model)
    print(f"Context: {budget:,} tokens ({why}). Old tool output is trimmed once the conversation passes ~70%.\n")

    session_tools = [
        *tools,
        make_task_tool(provider, model, READ_ONLY_TOOLS, make_task_on_event(), context_tokens=budget),
    ]
    messages: list[Message] = []  # kept across prompts so follow-ups have context
    staged: list[Image] = []  # clipboard images waiting to go with the next message
    on_event = make_on_event(provider, model)

    while True:
        try:
            prompt = read_prompt("gencode> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not prompt:
            continue
        if prompt.lower() in EXIT_WORDS:
            break
        if is_paste_command(prompt):
            prompt = paste_from_clipboard(prompt, staged)
            if not prompt:
                continue
        if "\n" in prompt:
            print(f"  (sending {prompt.count(chr(10)) + 1} lines as one message)")

        images = staged + attach_from_prompt(prompt)
        staged = []
        messages.append(UserMessage(prompt, images))
        reset_cancel()  # a Ctrl+C from the previous task must not stop this one
        try:
            run_agent(
                AgentOptions(
                    provider=provider,
                    model=model,
                    tools=session_tools,
                    messages=messages,
                    system=SYSTEM_PROMPT,
                    on_event=on_event,
                    context_tokens=budget,
                )
            )
        except KeyboardInterrupt:
            print("\n(interrupted)")
        except Exception as e:  # a failed task must not end the session
            print(f"\nerror: {e}", file=sys.stderr)
            recover_from_image_error(e, messages)
        print()


if __name__ == "__main__":
    main()
