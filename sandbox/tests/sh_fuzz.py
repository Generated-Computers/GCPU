"""Random differential tests of the GPU shell (host build) against the jail's programs on this host (the jail binds
the host /usr read-only, so /bin/bash and /usr/bin/mawk are the same binaries): random bash programs over a small
workspace (loops, functions, locals, expansions, arithmetic, case, pipelines with read, redirections, set -e / -u)
and random awk programs (arrays and for-in order, number output, printf, string functions, FS, regexes).

  python3 sh_fuzz.py sh  --seed 1 --n 400
  python3 sh_fuzz.py awk --seed 1 --n 800
A program the GPU shell declines is counted, not compared; any difference is printed (output, status, workspace).
"""
import argparse
import os
import random
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sh_diff  # noqa: E402

R = random.Random(1)
FILES = {'a.txt': b'one\ntwo three\n  four  \n\nfive\n', 'n.txt': b'3\n1\n10\n2\n', 'c.csv': b'k,v\nx,1\ny,2\nx,3\n', 'sub/d.txt': b'deep\n'}
ENV = {'PATH': '/usr/local/bin:/usr/bin:/bin', 'HOME': '/workspace', 'LANG': 'C.UTF-8', 'USER': 'agent', 'TMPDIR': '/tmp'}

# ---------------------------------------------------------------- bash programs
VARS = ['a', 'b', 'i', 'n', 's', 'x']
def word(d=0):
    k = R.randint(0, 14 if d < 2 else 6)
    v = R.choice(VARS)
    return [
        lambda: R.choice(['foo', 'a b', '"q r"', "'s  t'", '1', '0', '-3', '42', '""', '*.txt', 'x*', '{1..3}', '{a,b}', 'a.txt']),
        lambda: '$' + v, lambda: '"$' + v + '"', lambda: '${' + v + ':-dflt}', lambda: '${#' + v + '}',
        lambda: '"${' + v + '%' + R.choice(['.*', '?', ' *', 'x']) + '}"', lambda: '${' + v + '/' + R.choice(['a', 'o', ' ']) + '/_}',
        lambda: '$((' + arith() + '))', lambda: '"$(' + cmd(d + 1) + ')"', lambda: '$(' + cmd(d + 1) + ')',
        lambda: '"$@"', lambda: '$#', lambda: '$?', lambda: '"${arr[@]}"', lambda: '${arr[1]}'][k % 15]()
def arith():
    v = R.choice(VARS)
    return R.choice([v + ' + 1', v + ' * 2', '3 - ' + v, v + ' % 3', v + '++', '++' + v, v + ' += 2', v + ' > 1 ? 7 : 8', '(' + v + ' + 1) * 2', '1 << 3', v + ' == 0', '!' + v, v + ' / 2'])
def cmd(d=0):
    k = R.randint(0, 12 if d < 2 else 5)
    if k == 0: return 'echo ' + ' '.join(word(d) for _ in range(R.randint(1, 3)))
    if k == 1: return 'printf "%s|" ' + ' '.join(word(d) for _ in range(R.randint(1, 3))) + '; echo'
    if k == 2: return R.choice(VARS) + '=' + word(d)
    if k == 3: return R.choice(['cat a.txt', 'wc -l < a.txt', 'sort n.txt', 'sort -n n.txt | head -2', 'grep -c o a.txt', 'cut -d, -f1 c.csv | sort | uniq -c', 'ls', 'head -1 a.txt', "awk -F, '{s+=$2} END{print s}' c.csv", 'true', 'false', 'echo $((RANDOM))' if False else 'echo end'])
    if k == 4: return '(( ' + arith() + ' ))'
    if k == 5: return '[ ' + word(d) + ' ' + R.choice(['=', '!=', '-lt', '-gt', '-eq']) + ' ' + word(d) + ' ]'
    if k == 6: return 'for ' + R.choice(VARS) + ' in ' + ' '.join(word(d + 1) for _ in range(R.randint(0, 3))) + '; do ' + body(d + 1) + '; done'
    if k == 7: return 'if ' + cmd(d + 1) + '; then ' + body(d + 1) + '; else ' + body(d + 1) + '; fi'
    if k == 8: return 'i=0; while [ $i -lt ' + str(R.randint(0, 4)) + ' ]; do i=$((i+1)); ' + body(d + 1) + '; done'
    if k == 9: return 'case ' + word(d + 1) + ' in ' + R.choice(['a*', '[0-9]', '*.txt', '""', 'foo|bar']) + ') ' + body(d + 1) + ';; *) ' + body(d + 1) + ';; esac'
    if k == 10: return 'f() { local x=' + word(d + 1) + '; ' + body(d + 1) + '; return ' + str(R.randint(0, 3)) + '; }; f ' + word(d + 1) + ' ' + word(d + 1) + '; echo "rc=$? x=$x"'
    if k == 11: return R.choice(['cat a.txt', 'cat c.csv', 'printf "1 2\\n3 4\\n"']) + ' | while read ' + R.choice(['l', 'p q', '-r l']) + '; do ' + body(d + 1) + '; done'
    return '{ ' + body(d + 1) + '; } ' + R.choice(['> out.txt; cat out.txt', '2>&1 | sort', '| wc -c', '>> out.txt; wc -l out.txt'])
def body(d):
    return '; '.join(cmd(d) for _ in range(R.randint(1, 2)))

def run_bash(c, W):
    if os.path.exists(W):
        shutil.rmtree(W)
    os.makedirs(W)
    for p, dd in FILES.items():
        fp = os.path.join(W, p)
        os.makedirs(os.path.dirname(fp), exist_ok=True)
        open(fp, 'wb').write(dd)
    try:
        r = subprocess.run(['/bin/bash', '-c', 'exec 2>&1; cd ' + W + '; ' + c], capture_output=True, env=ENV, timeout=10)
    except subprocess.TimeoutExpired:
        return None, None, None
    got = {}
    for dp, dn, fn in os.walk(W):
        for f in fn:
            fp = os.path.join(dp, f)
            got[os.path.relpath(fp, W)] = open(fp, 'rb').read()
    return r.returncode, r.stdout, got


# ---------------------------------------------------------------- awk programs
def rnum():
    k = R.randint(0, 9)
    if k < 3: return str(R.randint(-50, 50))
    if k < 5: return '%d.%d' % (R.randint(-99, 99), R.randint(0, 999))
    if k < 6: return R.choice(['0.1', '0.2', '0.3', '1.005', '2.675', '1e3', '1e-3', '2147483647', '2147483648', '-2147483648', '1e15', '123456789', '0.5', '1.5', '2.5', '-0.5', '3.14159265358979'])
    if k < 7: return '%d' % R.randint(-10**12, 10**12)
    return '%d.%02d' % (R.randint(0, 999), R.randint(0, 99))
def rkey():
    return R.choice(['"a"', '"b"', '"c"', '"x y"', '"10"', '"9"', '"apple"', '"banana"', '1', '2', '3', '10', '-1', '0', 'NR', '$1', '$2', '"' + R.choice('abcdefghij') * R.randint(1, 3) + '"', str(R.randint(0, 100)), '0.5', '"1.0"'])
def rexpr(d=0):
    k = R.randint(0, 12 if d < 3 else 3)
    if k == 0: return rnum()
    if k == 1: return '$' + str(R.randint(0, 3))
    if k == 2: return R.choice(['x', 'y', 'NR', 'NF', 'n'])
    if k == 3: return '"' + R.choice(['abc', 'a b', '', '12', ' 7 ', '1e2', 'x.y']) + '"'
    if k < 7: return '(%s %s %s)' % (rexpr(d + 1), R.choice(['+', '-', '*', '/', '%', ' ', '<', '==', '!=', '>=', '&&', '||']), rexpr(d + 1))
    if k == 7: return 'length(%s)' % rexpr(d + 1)
    if k == 8: return 'substr(%s, %s, %s)' % (rexpr(d + 1), R.choice(['0', '1', '2', '-1', '1.5', '3']), R.choice(['1', '2', '0', '-1', '10', '2.5']))
    if k == 9: return 'int(%s)' % rexpr(d + 1)
    if k == 10: return 'index(%s, %s)' % (rexpr(d + 1), R.choice(['"a"', '"b"', '""', '"1"']))
    if k == 11: return 'toupper(%s)' % rexpr(d + 1)
    return '-%s' % rexpr(d + 1)
def rfmt():
    c = R.choice('dsfgeGxoci')
    flags = ''.join(R.sample('-+ 0#', R.randint(0, 2)))
    w = R.choice(['', '5', '10', '1'])
    p = R.choice(['', '.0', '.2', '.6', '.1', '.10'])
    return '%' + flags + w + p + c
def prog():
    k = R.randint(0, 7)
    if k == 0:   # arrays and for-in order
        ops = []
        for _ in range(R.randint(1, 30)):
            t = R.randint(0, 9)
            if t < 6: ops.append('a[%s]%s' % (rkey(), R.choice(['++', '=1', '+=2', ''])))
            elif t < 7: ops.append('delete a[%s]' % rkey())
            elif t < 8: ops.append('if (%s in a) c++' % rkey())
            elif t < 9: ops.append('n = split("%s", a%s)' % (' '.join(R.choice(['x', 'y', 'z', '1', '2']) for _ in range(R.randint(0, 6))), R.choice(['', ', " "', ', ","'])))
            else: ops.append('x = a[%s]' % rkey())
        return "{ %s } END { for (k in a) printf \"%%s=%%s;\", k, a[k]; print \"\"; print length(a) }" % '; '.join(ops)
    if k == 1:
        return 'BEGIN { x = %s; y = %s; print x, y, x + y, x * y, x / (y == 0 ? 1 : y), x "" }' % (rnum(), rnum())
    if k == 2:
        return 'BEGIN { printf "%s|%s|%s\\n", %s, %s, %s }' % (rfmt(), rfmt(), rfmt(), rnum(), rnum(), R.choice(['"abc"', rnum(), '"12abc"']))
    if k == 3:
        return '{ x = %s; y = %s; n++ } END { print x, y, n }' % (rexpr(), rexpr())
    if k == 4:
        return '{ print %s, %s }' % (rexpr(), rexpr())
    if k == 5:
        fs = R.choice([',', ' ', ':', '\\t', '[,;]', ', *', '|', '.'])
        return '-F\'%s\' \'{ print NF, $1, $NF; $2 = "X"; print }\'' % fs
    if k == 6:
        return '{ s = $0; n = gsub(/%s/, "%s", s); print n, s; t = $0; sub(/%s/, "<&>", t); print t; print match($0, /%s/), RSTART, RLENGTH }' % (
            R.choice(['a', 'o+', '[aeiou]', 'x*', '^.', '.$', '[0-9]+', ' ', 'b|c']), R.choice(['-', '&&', '\\\\&', '']), R.choice(['a+', '[a-c]', '.']), R.choice(['[0-9]+', 'a.', 'z']))
    return '{ if ($1 %s $2) print "yes", $1, $2; else print "no", $2, $1 }' % R.choice(['<', '>', '==', '!=', '<=', '~'])
inputs = ['a b c\n1 2 3\n10 9 8\n', 'x,y;z\n1,2,3\n', ' 12 7 \n3.0 3\nabc ABC\n', 'apple banana\nbanana apple\n10 10.0\n', '1.005 2.675\n-0 0\n1e3 1000\n', 'a\tb\tc\n']


def main():
    global R
    ap = argparse.ArgumentParser()
    ap.add_argument('kind', choices=['sh', 'awk'])
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--n', type=int, default=400)
    ap.add_argument('--lib', default=os.path.join(HERE, '..', 'csrc', 'libsbx_host.so'))
    ap.add_argument('--show', type=int, default=10)
    a = ap.parse_args()
    R = random.Random(a.seed)
    g = sh_diff.Gpu(a.lib)
    W = tempfile.mkdtemp(prefix='sh_fuzz_')
    npass = nfail = nun = 0
    for _ in range(a.n):
        if a.kind == 'sh':
            pre = R.choice(['', 'set -- p "q r" s; ', 'arr=(x "y z" w); ', 'a=1; b=2; s="a b  c"; ', 'set -e; ', 'set -u; a=; b=; i=0; n=0; s=; x=; '])
            cmd = pre + body(0)
            st, out, gf, gd, w = g.run(cmd, FILES, [])
            if st == 1000:
                nun += 1
                continue
            bst, bout, bfiles = run_bash(cmd, os.path.join(W, 'ws'))
            if bst is None:
                continue
            ok = bst == st and bout == out and bfiles == gf
        else:
            p = prog()
            inp = R.choice(inputs).replace('\n', '\\n').replace('\t', '\\t')
            cmd = ("printf '%s' | awk %s" % (inp, p)) if p.startswith('-F') else ("printf '%s' | awk '%s'" % (inp, p.replace("'", "'\\''")))
            st, out, gf, gd, w = g.run(cmd, {}, [])
            if st == 1000:
                nun += 1
                continue
            r = subprocess.run(['/bin/bash', '-c', 'exec 2>&1; ' + cmd], capture_output=True, env=ENV)
            bst, bout = r.returncode, r.stdout
            ok = bst == st and bout == out
        if ok:
            npass += 1
        else:
            nfail += 1
            if nfail <= a.show:
                print('FAIL', repr(cmd[:400]), '\n  gpu ', st, out[:300], '\n  real', bst, bout[:300])
    shutil.rmtree(W, ignore_errors=True)
    print('%s fuzz seed %d: pass %d fail %d declined %d' % (a.kind, a.seed, npass, nfail, nun))
    sys.exit(1 if nfail else 0)


if __name__ == '__main__':
    main()
