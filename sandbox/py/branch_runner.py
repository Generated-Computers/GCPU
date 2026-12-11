"""Batched K-way execution-verified branching over agentd.

Submits K parallel candidate branches of the same task to agentd (branch 0 greedy at temp=0, branches 1..K-1
sampled with distinct seeds), all sharing core's KV prefix cache and recurrent-state checkpoints. As each branch
completes and exports its workspace, it is verified (via a custom verify_fn or a shell command); the first
branch that passes cancels the remaining K-1 in-flight branches immediately and returns its verified workspace.
"""
import time
from agentd_host import WorkspaceExport


def run_branches(client, base_task_id, prompt_ids, base_files, k=4, temperatures=None, profile="gpu-only",
                 max_new=2048, prefix_len=0, skills=None, verify_fn=None, timeout_s=300.0, poll_s=0.01):
    """Run K parallel agent branches and return the first verified winner (or best finished branch).

    verify_fn(merged_files: dict[str, bytes], deleted: set[str], final_text: str) -> bool
        Called as each branch finishes. Returning True immediately cancels all other live branches.
    """
    if temperatures is None:
        temperatures = [0.0] + [0.4 + 0.1 * ((i - 1) % 4) for i in range(1, k)]
    t0 = time.monotonic()
    tids = [int(base_task_id) + i for i in range(k)]
    for i, tid in enumerate(tids):
        temp = float(temperatures[i]) if i < len(temperatures) else 0.5
        seed = 0 if temp == 0.0 else (1000 + i)
        client.submit(tid, prompt_ids, base_files, profile=profile, max_new=max_new, prefix_len=prefix_len,
                      skills=skills, temperature=temp, seed=seed)

    exports = {tid: WorkspaceExport() for tid in tids}
    finals = {tid: "" for tid in tids}
    errors = {tid: "" for tid in tids}
    done = set()
    cancelled = set()
    winner = None
    winner_files = None
    winner_deleted = None

    while len(done) < k and (time.monotonic() - t0) < timeout_s:
        evs = client.events()
        for e in evs:
            tid = e["task"]
            if tid not in exports or e["sub"] is not None:
                continue
            kind = e["kind"]
            if kind in ("FILE", "DELETED", "WSDONE"):
                exports[tid].feed(e)
            elif kind == "FINAL":
                finals[tid] = e["payload"].decode("utf-8", "replace")
            elif kind == "ERROR":
                errors[tid] = e["payload"].decode("utf-8", "replace")
            elif kind == "STATS":
                done.add(tid)
                if winner is None and tid not in cancelled:
                    merged = dict(base_files)
                    for dp in exports[tid].deleted:
                        merged.pop(dp, None)
                    for fp, data in exports[tid].files.items():
                        merged[fp] = data
                    passed = True if verify_fn is None else bool(verify_fn(merged, set(exports[tid].deleted), finals[tid]))
                    if passed:
                        winner = tid
                        winner_files = dict(exports[tid].files)
                        winner_deleted = set(exports[tid].deleted)
                        for other in tids:
                            if other not in done and other != winner and other not in cancelled:
                                client.cancel(other)
                                cancelled.add(other)
        if winner is not None and len(done) == k:
            break
        if not evs:
            time.sleep(poll_s)

    wall_s = time.monotonic() - t0
    return dict(
        winner=winner,
        winner_branch=(winner - int(base_task_id)) if winner is not None else None,
        passed=winner is not None,
        changed_files=winner_files if winner is not None else {},
        deleted_files=sorted(winner_deleted) if winner is not None else [],
        final_text=finals.get(winner, "") if winner is not None else "",
        branches_submitted=k,
        branches_finished=len(done),
        branches_cancelled=len(cancelled),
        wall_s=round(wall_s, 4),
    )
