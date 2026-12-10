"""Capability policy: the GPU-side gate every tool call passes before it can
leave the model.  Reference implementation of the on-GPU policy kernel.

verdict(call, sess, profile) -> {action: allow|deny|ask, where: GPU|LANE|JAIL|NET|..., why}

Design rules (threat model: protect the host from the agents):
  * deny by default: a call is allowed only if its placement class is granted
  * the GPU class never touches the host (workspace lives in VRAM)
  * JAIL/NET calls run only in the host jail; NET adds the egress proxy, and
    the GPU checks destinations it can see (URLs, known tool hosts) early
  * HOSTFS / DEVICE / privileged calls are never automatic: 'ask' in an
    attended session, 'deny' unattended
  * budgets are charged on the GPU (calls, jail seconds, bytes)
"""
import re

import egress
import placement
import shell

PROFILES = {
    # an unattended coding agent: workspace + jail + allow-listed network
    "default": dict(gpu=True, lane=True, jail=True, net=True, net_allow=egress.DEFAULT_ALLOW,
                    hostfs=False, device=False, attended=False,
                    budget=dict(calls=2000, jail_calls=1000, net_calls=500)),
    # same, but a human can approve escalations over the client lane
    "attended": dict(gpu=True, lane=True, jail=True, net=True, net_allow=egress.DEFAULT_ALLOW,
                     hostfs=False, device=False, attended=True,
                     budget=dict(calls=2000, jail_calls=1000, net_calls=500)),
    # no network at all
    "offline": dict(gpu=True, lane=True, jail=True, net=False, net_allow=[], hostfs=False, device=False,
                    attended=False, budget=dict(calls=2000, jail_calls=1000, net_calls=0)),
    # GPU only: the agent never causes a host process
    "gpu-only": dict(gpu=True, lane=True, jail=False, net=False, net_allow=[], hostfs=False, device=False,
                     attended=False, budget=dict(calls=2000, jail_calls=0, net_calls=0)),
}

URL = re.compile(r"\b(?:https?|wss?|ftp)://([A-Za-z0-9.\-_\[\]:]+)", re.I)
SSH_URL = re.compile(r"\b[\w.-]+@([A-Za-z0-9.-]+):")
TOOL_HOSTS = {"hf": ["huggingface.co"], "huggingface-cli": ["huggingface.co"], "xet": ["huggingface.co"],
              "pip": ["pypi.org"], "pip3": ["pypi.org"], "npm": ["registry.npmjs.org"], "yarn": ["registry.npmjs.org"],
              "pnpm": ["registry.npmjs.org"], "npx": ["registry.npmjs.org"], "cargo": ["crates.io"],
              "gh": ["api.github.com"], "glab": ["gitlab.com"], "go": ["proxy.golang.org"]}


def net_hosts(call):
    """Destinations the GPU can see in the call itself."""
    t, a = call["tool"], call["args"]
    text = ""
    if t == "webfetch":
        text = a.get("url") or ""
    elif t in ("bash", "powershell"):
        text = a.get("command") or ""
    hosts = [h.split(":")[0].strip("[]").lower() for h in URL.findall(text)]
    hosts += [h.lower() for h in SSH_URL.findall(text)]
    if t in ("bash", "powershell"):
        for c in shell.parse(text):
            argv = [w.text for w in c["argv"]]
            if argv:
                hosts += TOOL_HOSTS.get(argv[0].rsplit("/", 1)[-1], [])
    return sorted(set(hosts))


class Budget:
    def __init__(self, b):
        self.left = dict(b)

    def charge(self, *keys):
        for k in keys:
            if self.left.get(k, 1) <= 0:
                return k
        for k in keys:
            if k in self.left:
                self.left[k] -= 1
        return None


def verdict(call, sess, prof, budget=None):
    where, reasons = placement.place(call, sess)
    why = "; ".join(reasons[:2])
    esc = "ask" if prof["attended"] else "deny"
    v = _capability(call, where, why, prof, esc)
    if v["action"] == "allow" and budget is not None:
        over = budget.charge("calls", *({"JAIL": ["jail_calls"], "NET": ["net_calls"]}.get(where, [])))
        if over:
            return {"action": "deny", "where": where, "why": "budget exhausted: " + over}
    return v


LOCAL = {"localhost", "127.0.0.1", "::1", "0.0.0.0"}


def _capability(call, where, why, prof, esc):
    if where == "GPU":
        return {"action": "allow" if prof["gpu"] else "deny", "where": where, "why": why}
    if where == "LANE":
        return {"action": "allow" if prof["lane"] else "deny", "where": where, "why": why}
    if where == "JAIL":
        return {"action": "allow" if prof["jail"] else esc, "where": where,
                "why": why if prof["jail"] else "host process not granted"}
    if where == "NET":
        if not prof["net"]:
            return {"action": esc, "where": where, "why": "network not granted"}
        if call["tool"] in ("browser", "mcp"):
            return {"action": esc, "where": where, "why": "%s needs a granted connector" % call["tool"]}
        # loopback stays inside the agent's own (persistent) jail network namespace
        bad = [h for h in net_hosts(call) if h not in LOCAL and not egress.host_allowed(h, prof["net_allow"])]
        if bad:
            return {"action": esc, "where": where, "why": "destination not allowed: " + ",".join(bad[:3])}
        return {"action": "allow", "where": where, "why": why}
    if where == "HOSTFS":
        return {"action": "allow" if prof["hostfs"] else esc, "where": where, "why": why}
    if where == "DEVICE":
        return {"action": "allow" if prof["device"] else esc, "where": where, "why": why}
    return {"action": "deny", "where": where, "why": "unknown placement"}
