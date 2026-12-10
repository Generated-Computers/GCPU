// sbx_git.h - git on the GPU: a native git program of the GPU shell (host- and device-compilable).
//
// The repository is real git format in the agent's VFS: loose objects (SHA-1, zlib), packfiles + idx v2 (read),
// index v2/v3 (read) and v2 (write), refs (loose + packed-refs), HEAD, reflogs, config. Host git reads what this
// writes and this reads what host git writes. Output follows git 2.50 (the jail's git): hunks come from a port of
// git's xdiff, rename detection from ports of diffcore-rename / diffcore-delta.
//
// Never a host fallback: unsupported subcommands and flags, and every network operation (clone of a URL, fetch, pull,
// push, ls-remote, submodule, remote update), answer "fatal: not available on this GPU system: git <sub>" (exit 128).
//
// Files:  sbx_git_z.h      SHA-1, zlib inflate / deflate
//         sbx_git_xdiff.h  git's xdiff (Myers + heuristics, indent heuristic, hunk emitter)
//         sbx_git_core.h   objects, packs, config, identities and dates, refs, trees, index
//         sbx_git_diff.h   ignore rules, work-tree scan, diff queues, renames, output formats
//         sbx_git_cmd.h    revisions, status, add / rm / mv / commit
//         sbx_git_cmd2.h   diff, log / show, plumbing, branch / checkout / switch / restore, reset, stash, tag, config,
//                          merge (fast-forward), check-ignore, describe, remote, init, and bi_git (the program)
// Memory: everything is arena memory (released when the shell frame pops); functions are __noinline__ with small
// frames; the GPU stack chain of a git call stays below the shell's deepest builtin chain.
#pragma once
#include "sbx_git_cmd2.h"
