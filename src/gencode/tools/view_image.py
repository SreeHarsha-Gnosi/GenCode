from __future__ import annotations

from ..images import describe_image, load_image
from ..types import Tool, ToolOutput
from .fsutil import resolve_path


def _execute(args: dict) -> ToolOutput:
    image = load_image(resolve_path(args["path"]), name=str(args["path"]))
    return ToolOutput(f"Loaded image {describe_image(image)}; it is attached for you to look at.", [image])


view_image_tool = Tool(
    name="view_image",
    description=(
        "Look at an image file (PNG, JPEG, GIF or WebP), e.g. a screenshot of an error, a failing UI test "
        "screenshot or a design mockup. Only works with models that support images."
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Path to the image, relative to the current folder"},
        },
        "required": ["path"],
    },
    execute=_execute,
    parallel_safe=True,
)
