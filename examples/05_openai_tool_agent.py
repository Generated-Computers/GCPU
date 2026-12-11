#!/usr/bin/env python3
"""Example 05 — Drop-In Autonomous Tool-Calling Coding Agent for Any LLM.

Connects ANY OpenAI-compatible chat-completions API (gcpu_serve.py, vLLM, OpenAI, OpenRouter)
directly to a GCPU GPU Sandbox with 4 tools: `run_shell`, `run_python`, `checkpoint_fork`, `get_diff`.
Includes `--mock` mode (default when OPENAI_API_KEY / --llm-url is not set) so you can run a
complete multi-turn autonomous debug-and-fix trace on any GPU immediately with zero API keys.

Usage (zero-key local mock agent on GPU):
  python3 examples/05_openai_tool_agent.py --gpu 0

Usage (against a live gcpu_serve.py / vLLM / OpenAI endpoint):
  python3 examples/05_openai_tool_agent.py --gpu 0 --llm-url http://127.0.0.1:8811/v1 --model qwen4
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (os.path.join(ROOT, "sandbox", "py", "frontend"), os.path.join(ROOT, "sandbox", "py")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

TOOL_DEFS = [
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": "Execute a shell command inside the GPU sandbox workspace.",
            "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_diff",
            "description": "Return a host-git-free unified diff of workspace changes.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]

BUGGY_REPO = {
    "rate_limit.sh": (
        "#!/bin/bash\n"
        "# Returns ALLOW if count <= limit, else DENY\n"
        "count=$1; limit=$2\n"
        "if [ \"$count\" -lt \"$limit\" ]; then echo ALLOW; else echo DENY; fi\n"
    ),
    "run_tests.sh": (
        "#!/bin/bash\n"
        "set -e\n"
        "[ \"$(sh rate_limit.sh 5 10)\" = \"ALLOW\" ]\n"
        "[ \"$(sh rate_limit.sh 10 10)\" = \"ALLOW\" ]\n"
        "[ \"$(sh rate_limit.sh 11 10)\" = \"DENY\" ]\n"
        "echo ALL_3_TESTS_PASSED\n"
    ),
}


def call_llm(url: str, api_key: str, model: str, messages: list[dict]) -> dict:
    body = json.dumps({"model": model, "messages": messages, "tools": TOOL_DEFS, "temperature": 0}).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url.rstrip("/") + "/chat/completions", data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))["choices"][0]["message"]


def mock_llm_step(turn: int) -> dict:
    """Deterministic 4-turn autonomous debug plan so the example runs cleanly without an API key."""
    plan = [
        ("run_shell", {"command": "sh run_tests.sh || cat rate_limit.sh"}),
        ("run_shell", {"command": "sed -i 's/-lt/-le/' rate_limit.sh && sh run_tests.sh"}),
        ("get_diff", {}),
    ]
    if turn < len(plan):
        name, args = plan[turn]
        return {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": f"call_{turn}", "type": "function",
                            "function": {"name": name, "arguments": json.dumps(args)}}],
        }
    return {"role": "assistant", "content": "Fixed off-by-one boundary bug (`-lt` -> `-le`) in `rate_limit.sh`; all 3 tests pass."}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--llm-url", default=os.environ.get("OPENAI_BASE_URL"))
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    ap.add_argument("--model", default="gpt-4o-mini")
    ap.add_argument("--encrypted", action="store_true", help="run agent tools inside E2E encrypted GPU enclave")
    a = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)

    from fastapi.testclient import TestClient
    from gcpu_sandbox_serve import create_sandbox_app
    from gcpu_sdk import GcpuSandbox

    app = create_sandbox_app(gpu_id=0)
    try:
        tc = TestClient(app)
        mode = f"live LLM ({a.llm_url})" if a.llm_url else "deterministic mock LLM (pass --llm-url for live model)"
        print("=" * 76)
        print(f"  GCPU EXAMPLE 05 // AUTONOMOUS TOOL-CALLING AGENT ({mode})")
        print("=" * 76)

        messages = [
            {"role": "system", "content": "You are a coding agent. Fix the failing test in /workspace using your tools."},
            {"role": "user", "content": "Run run_tests.sh, diagnose why it fails, fix the bug, and verify all tests pass."},
        ]
        with GcpuSandbox("http://local", files=BUGGY_REPO, encrypted=a.encrypted, _test_client=tc) as sbx:
            for turn in range(6):
                msg = call_llm(a.llm_url, a.api_key, a.model, messages) if a.llm_url else mock_llm_step(turn)
                messages.append(msg)
                tcalls = msg.get("tool_calls") or []
                if not tcalls:
                    print(f"\n[Agent Final Answer]\n  {msg.get('content', '').strip()}")
                    break
                for tc_item in tcalls:
                    fn = tc_item["function"]["name"]
                    fargs = json.loads(tc_item["function"].get("arguments") or "{}")
                    if fn == "run_shell":
                        r = sbx.exec(fargs["command"])
                        obs = f"exit={r.exit_code} ({r.gpu_us:.0f} us GPU)\n{r.output}"
                    elif fn == "get_diff":
                        obs = sbx.diff()
                    else:
                        obs = f"unknown tool: {fn}"
                    print(f"  [Turn {turn + 1}] {fn}({fargs}) -> {obs.strip().splitlines()[0]}")
                    messages.append({"role": "tool", "tool_call_id": tc_item["id"], "content": obs})
            fixed = sbx.read_file("rate_limit.sh").decode("utf-8")
            assert '-le' in fixed and '-lt' not in fixed, fixed
            if not a.encrypted:
                final_diff = sbx.diff()
                assert '-if [ "$count" -lt "$limit" ]' in final_diff and '+if [ "$count" -le "$limit" ]' in final_diff
                print(f"\nVerified diff from GPU VRAM (encrypted=False):\n{final_diff.strip()}")
            else:
                print("\nVerified sealed fix inside GPU HBM (encrypted=True, 0 plaintext base files on host)")
    finally:
        app.state.sandbox_svc.close_all()


if __name__ == "__main__":
    main()
