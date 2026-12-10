#!/usr/bin/env python3
"""Differential fuzzer: random RV32IMA(+Zicsr) programs, run as one multi-program batch on every
rvvm tier, compared hart by hart (status, exit code, pc, cause/tval, retired count, all registers,
stdout). Programs mix ALU/M ops, aligned and misaligned loads/stores, AMOs, LR/SC, CSRs, forward
and backward branches, calls through jalr, write/putchar ecalls, UART stores, occasional faults,
illegal instructions, ebreak, and FENCE.I followed by self-modifying stores. The epilogue writes a
checksum of the data region to stdout, so memory state is compared too. Budget-limited runs
also check that every tier stops at exactly the same instruction."""
import argparse, json, os, random, struct, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
RVVM = os.path.join(HERE, "..", "build", "rvvm")
TEXT, DATA, DATA_LEN = 0x1000, 0x8000, 0x1000
# thousands of one-off JIT kernels: keep their cubin cache off the (nearly full) root disk
os.environ.setdefault("RVVM_JIT_CACHE", "/opt/gcpu-data/rvvm_jitcache_fuzz")

def r_(f7, rs2, rs1, f3, rd, op): return (f7 << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | op
def i_(imm, rs1, f3, rd, op): return ((imm & 0xfff) << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | op
def s_(imm, rs2, rs1, f3, op): return (((imm >> 5) & 0x7f) << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) | ((imm & 31) << 7) | op
def b_(imm, rs2, rs1, f3):
    return (((imm >> 12) & 1) << 31) | (((imm >> 5) & 0x3f) << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) | \
           (((imm >> 1) & 0xf) << 8) | (((imm >> 11) & 1) << 7) | 0x63
def u_(imm, rd, op): return (imm & 0xfffff000) | (rd << 7) | op
def j_(imm, rd):
    return (((imm >> 20) & 1) << 31) | (((imm >> 1) & 0x3ff) << 21) | (((imm >> 11) & 1) << 20) | \
           (((imm >> 12) & 0xff) << 12) | (rd << 7) | 0x6f

def li(rd, v):
    v &= 0xffffffff
    lo = v & 0xfff
    if lo >= 0x800: lo -= 0x1000
    hi = (v - lo) & 0xffffffff
    return [u_(hi, rd, 0x37), i_(lo, rd, 0, rd, 0x13)]

def elf(text_words, data):
    text = b"".join(struct.pack("<I", w) for w in text_words)
    # one RWX segment covering text..data (gap zero-filled)
    img = bytearray(DATA + len(data) - TEXT)
    img[0:len(text)] = text
    img[DATA - TEXT:] = data
    ehdr = struct.pack("<4sBBBBB7sHHIIIIIHHHHHH", b"\x7fELF", 1, 1, 1, 0, 0, b"\0" * 7, 2, 243, 1, TEXT, 52, 0, 0,
                       52, 32, 1, 0, 0, 0)
    phdr = struct.pack("<IIIIIIII", 1, 0x1000, TEXT, TEXT, len(img), len(img), 7, 0x1000)
    out = bytearray(ehdr + phdr)
    out += b"\0" * (0x1000 - len(out))
    return bytes(out + img)

REGS = [r for r in range(1, 32) if r not in (8, 9)]  # x8 = data base, x9 = loop counter

def gen(rng):
    w = []
    w += li(8, DATA)
    for r in REGS:
        if rng.random() < 0.7:
            w += li(r, rng.choice([rng.getrandbits(32), rng.randint(-8, 8), 0x80000000, 0x7fffffff, rng.randint(0, 64)]))
    w += li(9, rng.randint(2, 40))  # loop counter for one backward loop
    loop_head = len(w)
    n = rng.randint(30, 160)
    smc_done = False
    for k in range(n):
        x = rng.random()
        rd = rng.choice(REGS + [0])
        rs1, rs2 = rng.choice(REGS + [0]), rng.choice(REGS + [0])
        if x < 0.30:  # R-type ALU / M
            f = rng.choice([(0, 0), (0x20, 0), (0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0x20, 5), (0, 6), (0, 7)] +
                           [(1, i) for i in range(8)])
            w.append(r_(f[0], rs2, rs1, f[1], rd, 0x33))
        elif x < 0.50:  # I-type ALU
            f3 = rng.choice([0, 2, 3, 4, 6, 7, 1, 5])
            imm = rng.randint(-2048, 2047)
            if f3 == 1: imm = rng.randint(0, 31)
            if f3 == 5: imm = rng.randint(0, 31) | rng.choice([0, 0x400])
            w.append(i_(imm, rs1, f3, rd, 0x13))
        elif x < 0.54:
            w.append(u_(rng.getrandbits(32), rd, rng.choice([0x37, 0x17])))
        elif x < 0.68:  # loads from the data region (sometimes misaligned, rarely out of range)
            f3 = rng.choice([0, 1, 2, 4, 5])
            size = {0: 1, 1: 2, 2: 4, 4: 1, 5: 2}[f3]
            off = rng.randrange(0, DATA_LEN - 4)
            if rng.random() < 0.85: off &= ~(size - 1)
            base = 8
            if rng.random() < 0.01: base = rs1  # probably faults
            w.append(i_(off & 0x7ff, base, f3, rd, 0x03))
        elif x < 0.78:  # stores
            f3 = rng.choice([0, 1, 2])
            off = rng.randrange(0, 2040)
            if rng.random() < 0.85: off &= ~((1 << f3) - 1)
            base = 8
            if rng.random() < 0.01: base = rs1
            w.append(s_(off, rs2, base, f3, 0x23))
        elif x < 0.84:  # forward branch over 1..6 instructions
            f3 = rng.choice([0, 1, 4, 5, 6, 7])
            w.append(b_(4 * rng.randint(1, 6), rs2, rs1, f3))
        elif x < 0.86:  # AMO / LR / SC on an aligned data word
            off = rng.randrange(0, 512) * 4
            w += li(31, DATA + off) if rd != 31 else li(30, DATA + off)
            base = 31 if rd != 31 else 30
            f5 = rng.choice([0, 1, 4, 8, 12, 16, 20, 24, 28, 2, 3])
            src = rs2 if f5 != 2 else 0
            w.append(r_((f5 << 2) | rng.randint(0, 3), src, base, 2, rd, 0x2f))
        elif x < 0.88:  # CSRs: counters, mhartid, mscratch
            csr = rng.choice([0xC00, 0xC01, 0xC02, 0xC80, 0xC82, 0xF14, 0x340, 0x340, 0xB00])
            f3 = rng.choice([1, 2, 3, 5, 6, 7]) if csr == 0x340 else rng.choice([2, 6])
            src = rs1 if f3 < 4 else rng.randint(0, 31)
            if csr != 0x340 and f3 in (2, 3, 6, 7): src = 0  # reads only (writes would be illegal)
            w.append(i_(csr, src, f3, rd, 0x73))
        elif x < 0.90:  # write(1, data + off, len) or putchar
            if rng.random() < 0.5:
                w += li(10, 1) + li(11, DATA + rng.randrange(0, 256)) + li(12, rng.randint(0, 24)) + li(17, 64) + [0x73]
            else:
                w += li(10, rng.randint(32, 126)) + li(17, 1) + [0x73]
        elif x < 0.91:  # UART byte store
            w += li(31, 0x10000000) + [s_(0, rs2, 31, 0, 0x23)]
        elif x < 0.92:  # call/return through jalr
            w += [j_(8, 1), j_(8, 0), i_(0, 1, 0, 0, 0x67)]  # jal ra,+8 ; j +8 ; jalr x0,0(ra) -> back to "j +8"
        elif x < 0.925 and not smc_done:  # self-modifying code: patch the next slot, fence.i, run it
            smc_done = True
            new = i_(rng.randint(-100, 100), rd if rd else 5, 0, rd if rd else 5, 0x13)  # addi rd, rd, imm
            pc_slot = TEXT + 4 * (len(w) + 6)
            w += li(30, pc_slot) + li(31, new) + [s_(0, 31, 30, 2, 0x23), 0x0000100f]  # sw ; fence.i
            w += [0x00000013]  # nop (to be patched: the slot is li(30)+li(31)=4 words + sw + fence.i -> +6)
        elif x < 0.93:
            w.append(rng.choice([0x00100073, 0xffffffff, 0x00000000, r_(0x40, 1, 2, 0, 3, 0x33)]))  # ebreak / illegal
        else:
            w.append(i_(rng.randint(-2048, 2047), rs1, 0, rd, 0x13))
    # backward loop to the head (counter x9)
    w.append(i_(-1, 9, 0, 9, 0x13))
    w.append(b_(4 * (loop_head - len(w)) & 0x1fff, 0, 9, 1))
    # epilogue: checksum of the data region -> stdout and exit code
    w += li(8, DATA) + li(11, DATA + DATA_LEN) + li(10, 0)
    ep = len(w)
    w += [i_(0, 8, 2, 12, 0x03), r_(0, 12, 10, 0, 10, 0x33),
          i_(5, 10, 1, 13, 0x13), r_(0, 13, 10, 4, 10, 0x33), i_(4, 8, 0, 8, 0x13)]
    w.append(b_(4 * (ep - len(w)) & 0x1fff, 11, 8, 1))
    w += li(2, 0xF000) + [s_(0, 10, 2, 2, 0x23)]
    w += li(10, 1) + [i_(0, 2, 0, 11, 0x13)] + li(12, 4) + li(17, 64) + [0x73]
    w += [i_(0, 2, 2, 10, 0x03)] + li(17, 93) + [0x73]
    data = bytes(rng.getrandbits(8) for _ in range(DATA_LEN))
    return elf(w, data)

TIERS = [["--tier", "ref"], ["--tier", "cpu"], ["--tier", "gpu", "--mode", "0", "--layout", "0"],
         ["--tier", "gpu", "--mode", "1", "--layout", "1"], ["--tier", "jit", "--jit-mode", "0", "--layout", "1"],
         ["--tier", "jit", "--jit-mode", "1", "--layout", "0"], ["--tier", "jit", "--jit-mode", "2", "--layout", "1"]]

def run(files, harts, budget, tier, res):
    cmd = [RVVM, "run", *tier, "--harts", str(harts), "--ram", "64K", "--budget", str(budget), "--ring", "256",
           "--slice", "3001", "--results", res, *files]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(" ".join(tier) + ": " + p.stderr[-3000:])
    return json.loads(p.stdout.strip().splitlines()[-1])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--programs", type=int, default=100)
    ap.add_argument("--copies", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--dir", default=os.path.join(HERE, "build", "fuzz"))
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    os.makedirs(a.dir, exist_ok=True)
    summary = []
    bad = 0
    for rnd in range(a.rounds):
        rng = random.Random(a.seed * 1000003 + rnd)
        files = []
        for i in range(a.programs):
            f = os.path.join(a.dir, f"f{rnd}_{i}.elf")
            open(f, "wb").write(gen(rng))
            files.append(f)
        for budget in (1000000, rng.randint(50, 3000)):  # random programs may loop forever
            digests, results, stats = {}, {}, None
            for tier in TIERS:
                name = "-".join(tier[1:])
                res = os.path.join(a.dir, f"res_{name}.jsonl")
                s = run(files, a.programs * a.copies, budget, tier, res)
                digests[name] = s["digest"]
                results[name] = [json.loads(l) for l in open(res)]
                if tier[1] == "ref":
                    stats = s["status"]
            ok = len(set(digests.values())) == 1
            line = {"round": rnd, "budget": budget, "harts": a.programs * a.copies, "ok": ok, "status": stats,
                    "instr": sum(r["icount"] for r in results["ref"])}
            if not ok:
                bad += 1
                ref = results["ref"]
                for name, rs in results.items():
                    for x, y in zip(ref, rs):
                        if x != y:
                            diff = {k: (x[k], y[k]) for k in x if x[k] != y[k]}
                            line.setdefault("first_diff", {})[name] = {"hart": x["hart"], "prog": files[x["prog"]], "diff": diff}
                            break
            print(json.dumps(line))
            summary.append(line)
    if a.out:
        json.dump(summary, open(a.out, "w"), indent=1)
    sys.exit(1 if bad else 0)

if __name__ == "__main__":
    main()
