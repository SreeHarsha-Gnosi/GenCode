from __future__ import annotations

from ..types import Tool
from .ask_user import ask_user_tool
from .bash import job_tool, shell_tool
from .code_nav import code_nav_tool
from .edit import edit_tool
from .find import find_tool
from .grep import grep_tool
from .ls import ls_tool
from .multi_edit import multi_edit_tool
from .read import read_tool
from .stat import stat_tool
from .todo import todo_tool
from .view_image import view_image_tool
from .write import write_tool

# the main agent's tools; main.py adds `task`, which needs the provider and model chosen at startup
tools: list[Tool] = [
    shell_tool,
    job_tool,
    read_tool,
    edit_tool,
    multi_edit_tool,
    write_tool,
    ls_tool,
    grep_tool,
    find_tool,
    code_nav_tool,
    stat_tool,
    view_image_tool,
    todo_tool,
    ask_user_tool,
]

# what a `task` sub-agent may use: looking only, no file changes and no shell
READ_ONLY_TOOLS: list[Tool] = [read_tool, ls_tool, grep_tool, find_tool, code_nav_tool, stat_tool, view_image_tool]
