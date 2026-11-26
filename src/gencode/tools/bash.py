from __future__ import annotations

import atexit
import codecs
import itertools
import os
import shutil
import signal
import subprocess
import sys
import threading
import time

from ..types import Tool

MAX_LINES = 2000
MAX_BYTES = 50 * 1024
JOB_BUFFER_CHARS = 1024 * 1024  # keep the last 1MB of each background job's output
MAX_WAIT_S = 120


def find_bash() -> str | None:
    """Prefer Git Bash on Windows; plain 'bash' can be the WSL launcher, which sees another file system."""
    if sys.platform != "win32":
        return shutil.which("bash")
    candidates = [
        os.path.join(os.environ.get("ProgramFiles", ""), "Git", "bin", "bash.exe"),
        os.path.join(os.environ.get("ProgramFiles(x86)", ""), "Git", "bin", "bash.exe"),
        os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "Git", "bin", "bash.exe"),
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    for d in os.environ.get("PATH", "").split(os.pathsep):
        if not d or d.rstrip("\\/").lower().endswith("system32"):
            continue
        c = os.path.join(d, "bash.exe")
        if os.path.exists(c):
            return c
    return None


def detect_shells() -> dict[str, list[str]]:
    """Shells found on this machine, best first, as name -> argv prefix (the command goes last)."""
    shells: dict[str, list[str]] = {}
    bash = find_bash()
    if bash:
        shells["bash"] = [bash, "-c"]
    if sys.platform == "win32":
        ps = shutil.which("pwsh") or shutil.which("powershell")
        if ps:
            shells["powershell"] = [ps, "-NoProfile", "-NonInteractive", "-Command"]
        cmd = shutil.which("cmd") or os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "cmd.exe")
        shells["cmd"] = [cmd, "/d", "/s", "/c"]
    elif "bash" not in shells and shutil.which("sh"):
        shells["sh"] = [shutil.which("sh") or "sh", "-c"]
    return shells


SHELLS = detect_shells()
DEFAULT_SHELL = next(iter(SHELLS), None)


def truncate_tail(text: str, max_lines: int = MAX_LINES, max_bytes: int = MAX_BYTES) -> str:
    """Keep the END of the output (errors/results are at the bottom) and say what was cut."""
    lines = text.split("\n")
    kept = lines[-max_lines:]
    while len(kept) > 1 and len("\n".join(kept).encode()) > max_bytes:
        kept.pop(0)
    out = "\n".join(kept)
    if len(out.encode()) > max_bytes:
        out = out[-max_bytes:]  # one giant line
    if len(kept) == len(lines) and len(out) == len(text):
        return text
    return f"[truncated: showing the last {len(kept)} of {len(lines)} lines]\n{out}"


def _argv(shell: str, command: str) -> list[str]:
    # make the Windows shells print UTF-8 so we can decode their output reliably
    if shell == "powershell":
        command = "[Console]::OutputEncoding = [Text.Encoding]::UTF8; " + command
    elif shell == "cmd":
        command = "chcp 65001 >nul & " + command
    return [*SHELLS[shell], command]


def _popen_kwargs(background: bool) -> dict:
    if sys.platform == "win32":
        # a background job gets its own process group so Ctrl+C in gencode doesn't kill it
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if background else {}
    # its own session/process group, so the whole tree can be killed (proc.kill() only kills the shell)
    return {"start_new_session": True}


def _kill_tree(proc: subprocess.Popen) -> None:
    if sys.platform == "win32":
        if proc.poll() is None:
            # proc.kill() does not kill grandchildren on Windows; taskkill /T kills the whole tree
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)  # also reaches children left behind after the shell exited
        except (ProcessLookupError, PermissionError):
            pass
    try:
        proc.kill()
    except OSError:
        pass


def _wait_for_exit(proc: subprocess.Popen, seconds: float) -> None:
    deadline = time.monotonic() + seconds
    while proc.poll() is None and time.monotonic() < deadline:
        time.sleep(0.1)


def run_shell(shell: str, command: str, timeout_s: float) -> str:
    try:
        proc = subprocess.Popen(
            _argv(shell, command),
            cwd=os.getcwd(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            **_popen_kwargs(background=False),
        )
    except OSError as e:
        return f"failed to start {shell}: {e}"
    try:
        out, _ = proc.communicate(timeout=timeout_s)
        return f"{out}\n[exit code: {proc.returncode}]"
    except subprocess.TimeoutExpired:
        _kill_tree(proc)
        try:
            out, _ = proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            out = "[output unavailable: a child process kept the output open]"
        return f"{out}\n[timed out after {timeout_s:g}s; use background: true for servers, watchers and long builds]"
    except KeyboardInterrupt:
        _kill_tree(proc)  # don't leave the command running after the user cancels
        raise


# ---- background jobs ----


class Job:
    def __init__(self, job_id: int, command: str, proc: subprocess.Popen) -> None:
        self.id = job_id
        self.command = command
        self.proc = proc
        self._buf = ""  # the most recent output, at most JOB_BUFFER_CHARS
        self._base = 0  # absolute position of _buf[0] in everything the job printed
        self._cursor = 0  # absolute position up to which output was already returned
        self._lock = threading.Lock()
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()

    def _read(self) -> None:
        # raw reads return whatever is available, so progress output without newlines still shows up
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        assert self.proc.stdout is not None
        fd = self.proc.stdout.fileno()
        while True:
            try:
                chunk = os.read(fd, 65536)
            except OSError:
                break
            if not chunk:
                break
            self._append(decoder.decode(chunk))
        self._append(decoder.decode(b"", final=True))

    def _append(self, text: str) -> None:
        if not text:
            return
        with self._lock:
            self._buf += text
            extra = len(self._buf) - JOB_BUFFER_CHARS
            if extra > 0:
                self._buf = self._buf[extra:]
                self._base += extra

    def status(self) -> str:
        code = self.proc.poll()
        return "running" if code is None else f"exited with code {code}"

    def report(self) -> str:
        """Status plus the output printed since the last report."""
        if self.proc.poll() is not None:
            self._reader.join(timeout=1)  # let the reader pick up the last output
        with self._lock:
            dropped = max(self._base - self._cursor, 0)
            text = self._buf[max(self._cursor - self._base, 0) :]
            self._cursor = self._base + len(self._buf)
        head = f"[job {self.id}: {self.status()}]"
        if dropped:
            head += f" [{dropped} characters of older output were not kept]"
        return f"{head}\n{truncate_tail(text) if text else '(no new output)'}"


JOBS: dict[int, Job] = {}
_job_ids = itertools.count(1)


def start_job(shell: str, command: str) -> str:
    try:
        proc = subprocess.Popen(
            _argv(shell, command),
            cwd=os.getcwd(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            **_popen_kwargs(background=True),
        )
    except OSError as e:
        return f"failed to start {shell}: {e}"
    job = Job(next(_job_ids), command, proc)
    JOBS[job.id] = job
    _wait_for_exit(proc, 2)  # show instant failures such as "command not found" right away
    return (
        f"started background job {job.id} (pid {proc.pid}); use the job tool to read its output or stop it\n"
        + job.report()
    )


@atexit.register
def _stop_all_jobs() -> None:
    # dev servers started by the agent must not outlive gencode
    for job in JOBS.values():
        _kill_tree(job.proc)


def _execute(args: dict) -> str:
    if not SHELLS:
        raise RuntimeError("no shell found on this machine; use the read/write/ls/find/grep tools instead")
    shell = args.get("shell") or DEFAULT_SHELL
    if shell not in SHELLS:
        raise ValueError(f"shell '{shell}' is not available; use one of: {', '.join(SHELLS)}")
    command = str(args["command"])
    if args.get("background") is True:
        return start_job(shell, command)
    timeout = args.get("timeout")
    seconds = timeout if isinstance(timeout, (int, float)) and not isinstance(timeout, bool) else 30
    return truncate_tail(run_shell(shell, command, seconds))


def _job_id(value: object) -> int | None:
    try:
        return int(str(value))
    except ValueError:
        return None


def _job_execute(args: dict) -> str:
    action = str(args.get("action") or "list")
    if action == "list":
        if not JOBS:
            return "(no background jobs)"
        return "\n".join(f"job {j.id}: {j.status()} | {j.command}" for j in JOBS.values())
    if action not in ("output", "stop"):
        raise ValueError("action must be one of: list, output, stop")

    job = JOBS.get(_job_id(args.get("id")))  # type: ignore[arg-type]
    if job is None:
        raise ValueError(f"no background job with id {args.get('id')!r}; use action 'list' to see them")
    if action == "stop":
        _kill_tree(job.proc)
        try:
            job.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        return f"stopped job {job.id}\n{job.report()}"

    wait = args.get("wait")
    if isinstance(wait, (int, float)) and not isinstance(wait, bool) and wait > 0:
        _wait_for_exit(job.proc, min(wait, MAX_WAIT_S))
    return job.report()


shell_tool = Tool(
    name="shell",
    description=(
        "Run a command in the current folder. Returns stdout, stderr and the exit code. "
        f"Available shells on this machine: {', '.join(SHELLS) or 'none'}; default is {DEFAULT_SHELL}. "
        "Write the command in the syntax of the shell you use. "
        "Commands are stopped after `timeout` seconds (default 30). For dev servers, watchers and long builds, "
        "set background: true; it returns at once and you read the output later with the job tool. "
        "Do not create or edit files with shell redirection or heredocs; use write/edit for that."
    ),
    parameters={
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "The command to run"},
            "shell": {"type": "string", "enum": list(SHELLS), "description": "Which shell to use (optional, default is the first available)"}
            if SHELLS
            else {"type": "string"},
            "timeout": {"type": "number", "description": "Timeout in seconds (default 30); ignored when background is true"},
            "background": {"type": "boolean", "description": "Run as a background job and return immediately (default false)"},
        },
        "required": ["command"],
    },
    execute=_execute,
)

job_tool = Tool(
    name="job",
    description=(
        "Manage background jobs started with shell background: true. "
        "'list' shows every job and its status; 'output' returns what the job printed since you last checked, "
        "optionally waiting up to `wait` seconds first (returns early if the job ends); "
        "'stop' kills the job and its child processes."
    ),
    parameters={
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["list", "output", "stop"], "description": "What to do"},
            "id": {"type": "number", "description": "The job id (for output and stop)"},
            "wait": {"type": "number", "description": f"For output: seconds to wait first, at most {MAX_WAIT_S}"},
        },
        "required": ["action"],
    },
    execute=_job_execute,
)
