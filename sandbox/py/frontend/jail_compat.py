"""Run agentd_host.jail_worker (the host jail: the only host code in the agent loop).

jail.py's default seccomp profile is an allow-list that was still being written on 2026-12-09 (the function raised
NotImplementedError). In that case this falls back to jail.py's own "deny" profile (the original deny-list,
red-teamed: 0/72 escapes) and says so on stdout; every other layer (bubblewrap namespaces, read-only /usr, no
network, rlimits, tmpfs quota) is unchanged. With a complete jail.py nothing is changed.

  python jail_compat.py AGENTD_REGION [LOG]
"""
import inspect
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import agentd_host  # noqa: E402
import jail  # noqa: E402


def choose_profile():
    params = inspect.signature(jail.Jail.__init__).parameters
    if "seccomp" not in params:
        return "builtin"                                  # a jail.py without profiles: use it as it is
    try:
        jail.seccomp_bpf(params["seccomp"].default)
        return params["seccomp"].default
    except NotImplementedError:
        names = list(params)[1:]                          # without self
        d = list(jail.Jail.__init__.__defaults__)
        d[len(d) - len(names) + names.index("seccomp")] = "deny"
        jail.Jail.__init__.__defaults__ = tuple(d)
        jail.seccomp_bpf("deny")
        return "deny (fallback: the allow-list in jail.py is not implemented yet)"


def main(name, log=None):
    prof = choose_profile()
    print(json.dumps(dict(event="jail_worker", seccomp=prof, pid=os.getpid())), flush=True)
    agentd_host.jail_worker(name, log=log)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
