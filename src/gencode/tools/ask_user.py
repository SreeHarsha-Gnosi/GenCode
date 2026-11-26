from __future__ import annotations

from ..terminal import read_prompt
from ..types import Tool

NO_ANSWER = "The user gave no answer. Proceed with your best judgment and say what you assumed."


def _execute(args: dict) -> str:
    question = str(args.get("question") or "").strip()
    if not question:
        raise ValueError("missing 'question'")
    raw = args.get("options")
    options = [str(o).strip() for o in raw if str(o).strip()] if isinstance(raw, list) else []

    print(f"\n? {question}", flush=True)
    for i, option in enumerate(options, 1):
        print(f"  {i}. {option}")
    hint = "number or your own answer" if options else "your answer"
    try:
        # read_prompt keeps a pasted multi-line answer together instead of leaking lines into the next prompt
        answer = read_prompt(f"  ({hint}) > ").strip()
    except EOFError:  # no interactive input (e.g. piped stdin); Ctrl+C still cancels the task
        return NO_ANSWER
    if answer.isdigit() and 1 <= int(answer) <= len(options):
        answer = options[int(answer) - 1]
    return f"The user answered: {answer}" if answer else NO_ANSWER


ask_user_tool = Tool(
    name="ask_user",
    description=(
        "Ask the user a question and wait for the answer. Use it when the request is ambiguous or the decision "
        "belongs to the user (which approach, which of several matching files, whether to do something risky). "
        "Do not ask about things you can find out yourself with the other tools."
    ),
    parameters={
        "type": "object",
        "properties": {
            "question": {"type": "string", "description": "The question, self-contained and specific"},
            "options": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional suggested answers; the user can pick one by number or type their own",
            },
        },
        "required": ["question"],
    },
    execute=_execute,
)
