"""Normalize agent traces (opencode native export, trace-commons Claude Code
parquet) into one JSONL format used by every sandbox experiment.

Each line is a session:
  {src, session, model, cwd, os, messages: [openai-style], calls: [call]}
call = {i, step, tool (canonical), raw (harness name), args (canonical keys),
        output (recorded text or None), status ('ok'|'error'|...)}

Trace content is untrusted data: nothing in it is executed here.

Usage:
  python traces.py OPENCODE_GLOB TC_PARQUET_JSONL OUT.jsonl
The parquet must first be dumped to JSONL (pyarrow lives only in the yf env):
  yf/bin/python -I traces.py --dump-parquet raw_tc/train.parquet raw_tc/train.jsonl
"""
import glob
import json
import os
import sys

# canonical tool names: the union of opencode and Claude Code tool sets
CANON = {
    "bash": "bash", "Bash": "bash", "PowerShell": "powershell",
    "read": "read", "Read": "read",
    "write": "write", "Write": "write",
    "edit": "edit", "Edit": "edit", "patch": "edit", "multiedit": "edit",
    "MultiEdit": "edit", "NotebookEdit": "edit",
    "glob": "glob", "Glob": "glob",
    "grep": "grep", "Grep": "grep",
    "list": "list", "LS": "list",
    "webfetch": "webfetch", "WebFetch": "webfetch",
    "websearch": "websearch", "WebSearch": "websearch",
    "todowrite": "todo", "TodoWrite": "todo", "todoread": "todo",
    "task": "task", "Agent": "task", "Task": "task",
    "skill": "skill", "Skill": "skill",
    "AskUserQuestion": "ask", "question": "ask",
    "ToolSearch": "meta", "TaskStop": "meta", "TaskOutput": "meta",
    "invalid": "invalid",
}


def canon_tool(name):
    if name in CANON:
        return CANON[name]
    if name.startswith("mcp__claude-in-chrome__") or name.startswith("mcp__Claude_Browser"):
        return "browser"
    if name.startswith("mcp__"):
        return "mcp"
    return "other"


def canon_args(tool, a):
    a = dict(a or {})
    g = lambda *ks: next((a[k] for k in ks if k in a), None)
    if tool == "read":
        return {"path": g("filePath", "file_path", "path"), "offset": g("offset"), "limit": g("limit")}
    if tool == "write":
        return {"path": g("filePath", "file_path", "path"), "content": g("content")}
    if tool == "edit":
        return {"path": g("filePath", "file_path", "path", "notebook_path"),
                "old": g("oldString", "old_string"), "new": g("newString", "new_string", "new_source"),
                "all": bool(g("replaceAll", "replace_all"))}
    if tool in ("bash", "powershell"):
        return {"command": g("command"), "timeout": g("timeout"),
                "background": bool(g("run_in_background")),
                "unsandboxed": bool(g("dangerouslyDisableSandbox"))}
    if tool == "glob":
        return {"pattern": g("pattern"), "path": g("path")}
    if tool == "grep":
        return {"pattern": g("pattern"), "path": g("path", "file_path"), "include": g("include", "glob"),
                "mode": g("output_mode"), "context": g("context", "-C"), "i": bool(g("-i")),
                "type": g("type"), "head": g("head_limit")}
    if tool == "list":
        return {"path": g("path")}
    if tool == "webfetch":
        return {"url": g("url"), "prompt": g("prompt"), "format": g("format")}
    if tool == "websearch":
        return {"query": g("query")}
    if tool == "skill":
        return {"name": g("name", "skill")}
    if tool == "task":
        return {"prompt": g("prompt"), "agent": g("subagent_type")}
    return a


def _text(content):
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for c in content:
            if isinstance(c, str):
                out.append(c)
            elif isinstance(c, dict) and c.get("type") == "text":
                out.append(c.get("text", ""))
        return "".join(out)
    return json.dumps(content)


def load_opencode(path):
    d = json.load(open(path))
    info = d["info"]
    msgs, calls = [], []
    step = 0
    for m in d["messages"]:
        role = m["info"]["role"]
        if role == "user":
            t = "".join(p.get("text", "") for p in m["parts"] if p["type"] == "text")
            msgs.append({"role": "user", "content": t})
            continue
        # an opencode assistant message holds several steps; each step is one
        # model turn (reasoning, text, tool calls) followed by tool results
        cur = None

        def flush():
            nonlocal cur
            if cur is None:
                return
            res = cur.pop("_results")
            if cur.get("content") or cur.get("tool_calls") or cur.get("reasoning_content"):
                msgs.append(cur)
                msgs.extend(res)
            cur = None

        for p in m["parts"]:
            if p["type"] == "step-start" or cur is None:
                flush()
                cur = {"role": "assistant", "content": "", "_results": []}
                step += 1
                if p["type"] == "step-start":
                    continue
            if p["type"] == "text":
                cur["content"] += p.get("text", "")
            elif p["type"] == "reasoning":
                cur["reasoning_content"] = cur.get("reasoning_content", "") + p.get("text", "")
            elif p["type"] == "tool":
                st = p.get("state", {})
                raw = p["tool"]
                tool = canon_tool(raw)
                args = st.get("input") or {}
                cid = p.get("callID") or p["id"]
                cur.setdefault("tool_calls", []).append(
                    {"id": cid, "type": "function", "function": {"name": raw, "arguments": args}})
                out = st.get("output") if st.get("status") == "completed" else st.get("error")
                cur["_results"].append({"role": "tool", "tool_call_id": cid, "content": out if isinstance(out, str) else json.dumps(out)})
                calls.append({"i": len(calls), "step": step, "tool": tool, "raw": raw,
                              "args": canon_args(tool, args), "output": out if isinstance(out, str) else None,
                              "status": {"completed": "ok"}.get(st.get("status"), st.get("status")),
                              "exit": (st.get("metadata") or {}).get("exit")})
        flush()
    cwd = info.get("directory") or ""
    return {"src": "opencode", "session": info["id"], "model": (info.get("model") or {}).get("id"),
            "cwd": cwd, "os": "win" if len(cwd) > 1 and cwd[1] == ":" else "posix",
            "messages": msgs, "calls": calls}


def load_tc_row(r):
    md = json.loads(r["metadata"]) if r.get("metadata") else {}
    msgs = [json.loads(m) for m in r["messages"]]
    calls, step = [], 0
    outs = {m.get("tool_call_id"): m.get("content") for m in msgs if m.get("role") == "tool"}
    for m in msgs:
        if m.get("role") != "assistant":
            continue
        step += 1
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function", tc)
            a = fn.get("arguments")
            a = json.loads(a) if isinstance(a, str) else a
            raw = fn.get("name")
            tool = canon_tool(raw)
            out = outs.get(tc.get("id"))
            out = _text(out)
            err = out.startswith("<tool_use_error>") or out.startswith("Error:")
            calls.append({"i": len(calls), "step": step, "tool": tool, "raw": raw,
                          "args": canon_args(tool, a), "output": out, "status": "error" if err else "ok",
                          "exit": None})
    cwd = md.get("cwd") or ""
    return {"src": "trace-commons/" + (r.get("harness") or "?"), "session": r.get("session_id") or md.get("session_id"),
            "model": md.get("model"), "cwd": cwd, "os": "win" if len(cwd) > 1 and cwd[1] == ":" else "posix",
            "messages": msgs, "calls": calls}


def main():
    if sys.argv[1] == "--dump-parquet":
        import pyarrow.parquet as pq
        rows = pq.read_table(sys.argv[2]).to_pylist()
        with open(sys.argv[3], "w") as f:
            for r in rows:
                f.write(json.dumps(r, default=str) + "\n")
        print("dumped", len(rows))
        return
    oc_glob, tc_jsonl, out = sys.argv[1:4]
    n = 0
    with open(out, "w") as f:
        for p in sorted(glob.glob(oc_glob)):
            if os.path.getsize(p) == 0:
                continue
            f.write(json.dumps(load_opencode(p)) + "\n")
            n += 1
        for line in open(tc_jsonl):
            r = json.loads(line)
            if not r.get("messages"):
                continue
            f.write(json.dumps(load_tc_row(r)) + "\n")
            n += 1
    print("sessions", n, "->", out)


if __name__ == "__main__":
    main()
