"""Tool schemas given to the model (opencode tool set; descriptions shortened). agentd executes them."""

SYSTEM = (
    "You are a coding agent working in a sandboxed workspace at /workspace (your files live there; /tmp is "
    "scratch space). Use the tools to inspect and change files and to run commands, one step at a time. Prefer "
    "the file tools (read, write, edit, glob, grep, list) for files. Shell commands run without network unless "
    "the task needs it, and some actions may be blocked by the sandbox policy; if a tool returns an error, adapt. "
    "When the task is done, reply with a short summary and no tool call."
)

# added when the GPU python3 is not installed or could not start: without it the model retries python3 until its turn limit
NO_PYTHON = (
    " Python is not installed in this sandbox: python3, pytest and pip cannot run, so do not try them. Check your work by "
    "reading the code and with shell tools."
)


def _f(name, desc, props, req):
    return {"type": "function", "function": {"name": name, "description": desc,
                                             "parameters": {"type": "object", "properties": props, "required": req}}}


S = {"type": "string"}
I = {"type": "integer"}
TOOLS = [
    _f("bash", "Run a bash command in /workspace and return its combined stdout and stderr.",
       {"command": dict(S, description="The command to run"), "description": dict(S, description="5-10 word summary")},
       ["command"]),
    _f("read", "Read a file. Output lines are numbered 'N: text'.",
       {"filePath": dict(S, description="Absolute path, e.g. /workspace/src/a.py"), "offset": dict(I, description="First line (1-based)"),
        "limit": dict(I, description="Number of lines")}, ["filePath"]),
    _f("write", "Write a whole file (creates parent directories).",
       {"filePath": dict(S, description="Absolute path"), "content": dict(S, description="The full file content")},
       ["filePath", "content"]),
    _f("edit", "Replace an exact string in a file (oldString must match exactly once unless replaceAll).",
       {"filePath": dict(S), "oldString": dict(S), "newString": dict(S), "replaceAll": {"type": "boolean"}},
       ["filePath", "oldString", "newString"]),
    _f("glob", "Find files by glob pattern (e.g. **/*.py), newest first.",
       {"pattern": dict(S), "path": dict(S, description="Directory to search (default /workspace)")}, ["pattern"]),
    _f("grep", "Search file contents with a regular expression.",
       {"pattern": dict(S), "path": dict(S), "include": dict(S, description="File glob, e.g. *.py")}, ["pattern"]),
    _f("list", "List a directory tree.", {"path": dict(S)}, []),
    _f("todowrite", "Record the task plan as a JSON list of {content, status, priority}.",
       {"todos": {"type": "array", "items": {"type": "object"}}}, ["todos"]),
    _f("webfetch", "Fetch a URL (only allow-listed hosts are reachable).", {"url": dict(S)}, ["url"]),
    _f("powershell", "Run a PowerShell command in /workspace (file cmdlets such as Get-ChildItem, Get-Content, "
       "Set-Content, New-Item, Remove-Item, Copy-Item, Move-Item, Select-String, Select-Object, Where-Object).",
       {"command": dict(S)}, ["command"]),
    _f("skill", "Load a skill's instructions by name (skills live in /skills).", {"name": dict(S)}, ["name"]),
    _f("task", "Hand a self-contained subtask to a subagent that works on the same workspace and returns its answer.",
       {"description": dict(S, description="3-5 word summary"), "prompt": dict(S, description="Full instructions"),
        "subagent_type": dict(S, description="general")}, ["description", "prompt"]),
]
