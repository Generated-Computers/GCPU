"""Differential test of the GPU shell (host build of the device code) against real bash + GNU coreutils in
the jail, on identical workspace snapshots.

For every command: exit status, combined stdout+stderr, and the resulting workspace (files + directories) must
be identical. The GPU shell may instead answer UNSUPPORTED (then agentd sends the call to the jail): that is
counted separately, never as a pass.
usage: python sh_diff.py [--traces norm/sessions.placed.jsonl] [--only N]
"""
import argparse
import ctypes
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "py"))
import jail  # noqa: E402

FIXTURE = {
    "README.md": "# Demo project\n\nA small repo for testing.\nTODO: write docs\n",
    "src/app.py": "import os\nimport sys\n\ndef main():\n    print('hello')\n    # TODO: args\n    return 0\n\nif __name__ == '__main__':\n    sys.exit(main())\n",
    "src/util.py": "def add(a, b):\n    return a + b\n\ndef sub(a, b):\n    return a - b\n",
    "src/sub/deep.txt": "deep line one\ndeep line two\n",
    "docs/guide.md": "## Guide\nStep 1\nStep 2\nstep 3\n",
    "docs/api.md": "API v2\n",
    ".hidden": "secret-ish\n",
    "data.csv": "name,age,city\nbob,31,paris\nalice,27,berlin\ncarol,45,paris\nbob,31,paris\ndave,9,rome\n",
    "notes.txt": "banana\napple\ncherry\napple\nbanana\nbanana\n10\n9\n100\n-3\n",
    "noeol.txt": "first\nsecond without newline",
    "empty.txt": "",
    "words.txt": "the quick brown fox\njumps over the lazy dog\nThe End\n",
    "data2.csv": "date,category,description,amount\n2024-01-01,food,lunch,12.50\n2024-01-02,rent,flat,800.00\n2024-01-03,food,dinner,23.75\n2024-01-04,fun,movie,-9.99\n2024-01-05,food,snack,1.005\n",
    "log.txt": "2024-06-01T08:04:15Z INFO api request ok\n2024-06-01T08:08:38Z ERROR auth null response\n2024-06-01T08:14:35Z DEBUG db conn pool\n2024-06-01T09:18:24Z ERROR auth timeout\n2024-06-01T09:20:00Z ERROR db deadlock\n",
    "raw.json": '[{"id":3,"user_name":"E","mail":" E@E.com ","updated_at":"2024-01-01T00:00:00Z","tags":["b","a","b"]},\n {"id":1,"user_name":"A","mail":"a@b.com","updated_at":"2024-06-01T00:00:00Z","active":false,"tags":null},\n {"id":3,"user_name":"F","mail":"f@f.com","updated_at":"2024-06-01T00:00:00Z","active":true},\n {"id":2,"user_name":"B","mail":"B@X.ORG","updated_at":"2023-01-01T00:00:00Z","score":12.5}]\n',
}
DIRS = ["build"]

CASES = r"""
ls
ls -la
ls -a src
ls -R
ls -F
ls src docs
ls missing
ls -1 docs
ls -d src
pwd
cd src && pwd && ls
cd src; cd ..; pwd
cd nope
echo hello world
echo -n no newline
echo -e 'a\tb\nc'
echo "$HOME" $USER
echo 'single $HOME' "double $HOME"
X=5; echo $X ${X}x
echo $?
false; echo $?
true && echo yes || echo no
false && echo yes || echo no
printf '%s-%d\n' a 1 b 2
printf 'hello\n'
printf '%5s|%-5s|\n' ab cd
cat README.md
cat -n src/util.py
cat missing.txt
cat README.md missing.txt docs/api.md
cat noeol.txt
cat < docs/api.md
head -3 src/app.py
head -n 2 notes.txt
head -n -2 notes.txt
head -c 10 README.md
head -2 README.md docs/api.md
tail -3 notes.txt
tail -n 2 src/app.py
tail -n +3 docs/guide.md
tail -c 5 noeol.txt
tail -1 noeol.txt
wc -l notes.txt
wc notes.txt
wc -l src/app.py src/util.py
wc -w words.txt
wc -c README.md
cat notes.txt | wc -l
cat words.txt | wc
grep TODO README.md
grep -n TODO src/app.py
grep -rn TODO .
grep -rn TODO src
grep -r TODO
grep -i the words.txt
grep -v banana notes.txt
grep -c banana notes.txt
grep -l TODO -r .
grep -E 'apple|cherry' notes.txt
grep -o 'b[a-z]*' notes.txt
grep -w the words.txt
grep -x apple notes.txt
grep -n -A1 apple notes.txt
grep -B1 cherry notes.txt
grep -C1 cherry notes.txt
grep missing notes.txt
grep foo nofile.txt
grep -rn --include='*.py' def .
grep -rh return src
grep -q apple notes.txt && echo found
grep '^b' notes.txt
grep 'a\+' notes.txt
grep -e apple notes.txt
grep -n "def \(add\|sub\)" src/util.py
grep -iE '^step [0-9]' docs/guide.md
grep -m 2 banana notes.txt
egrep 'x|y' words.txt
find . -name '*.py'
find . -type d
find src -type f
find . -name '*.md' -o -name '*.txt'
find . -iname 'readme*'
find . -maxdepth 1 -type f
find . -path '*sub*'
find . -not -name '*.py' -type f
find docs
find . -empty
find nowhere
sort notes.txt
sort -n notes.txt
sort -r notes.txt
sort -u notes.txt
sort notes.txt | uniq
sort notes.txt | uniq -c
sort notes.txt | uniq -d
sort -t, -k2 -n data.csv
sort -t, -k3,3 data.csv
cut -d, -f1 data.csv
cut -d, -f1,3 data.csv
cut -d, -f2- data.csv
cut -c1-3 notes.txt
tr a-z A-Z < words.txt
tr -d a < notes.txt
echo hello | tr -s l
echo 'a b  c' | tr ' ' '\n'
sed -n '2,3p' notes.txt
sed -n '$p' notes.txt
sed 's/banana/BANANA/' notes.txt
sed 's/banana/BANANA/g' notes.txt
sed '/apple/d' notes.txt
sed -n '/Step/p' docs/guide.md
sed -i 's/hello/goodbye/' src/app.py && cat src/app.py
sed -e 's/a/A/' -e 's/b/B/' notes.txt
sed '1d' data.csv
sed 's#/#|#g' README.md
sed -n '1~2p' notes.txt
mkdir newdir && ls
mkdir -p a/b/c && find a
mkdir src
mkdir x/y
touch new.txt && ls new.txt
rm notes.txt && ls
rm missing
rm -f missing; echo $?
rm src
rm -rf src && ls
rmdir build && ls
rmdir src
cp README.md copy.md && cat copy.md
cp -r src src2 && find src2
cp missing x
mv README.md docs/ && ls docs
mv src source && find source
mv notes.txt renamed.txt && cat renamed.txt
echo data > out.txt && cat out.txt
echo one > f.txt; echo two >> f.txt; cat f.txt
ls missing 2>/dev/null; echo done
ls missing 2>&1 | head -1
ls missing > list.txt 2>&1; cat list.txt
cat README.md > docs/r.md && wc -l docs/r.md
echo x > build
cat <<EOF
hello $HOME
EOF
cat <<'EOF'
literal $HOME
EOF
cat > gen.py <<'EOF'
print("generated")
EOF
cat gen.py
wc -l <<< 'one line'
basename /workspace/src/app.py
basename src/app.py .py
dirname src/sub/deep.txt
dirname file
realpath src/../docs
test -f README.md && echo file
test -d src && echo dir
[ -e missing ] || echo absent
[ "a" = "a" ] && echo same
[ 3 -lt 5 ] && echo less
test -z "" && echo empty
echo hi | tee t.txt
echo more | tee -a t.txt > /dev/null; cat t.txt
chmod +x src/app.py && ls -l src/app.py
chmod 600 data.csv && ls -l data.csv
seq 3
seq 2 5
seq 1 2 7
tree
tree src
nl docs/guide.md
ls src | xargs echo
find . -name '*.md' | xargs wc -l
echo a b c | xargs -n 1 echo
ls *.txt
ls src/*.py
echo *.md
ls docs/*.zzz
cat src/*.py | wc -l
echo "quoted *.txt"
FOO=bar; export FOO; echo $FOO
whoami
sleep 1; echo woke
exit 3
echo a; exit 0; echo b
""".strip().split("\n")

# The shell language, awk (mawk), jq, sort, printf, od / xxd / md5sum, find / xargs, mktemp (multi-line cases are
# separated by "#---" lines).
LANG_CASES = r"""
echo hello
#---
for i in 1 2 3; do echo "n=$i"; done
#---
x=5; if [ $x -gt 3 ]; then echo big; else echo small; fi
#---
f() { echo "args: $# [$1] [$2]"; return 3; }; f a "b c"; echo $?
#---
i=0; while [ $i -lt 3 ]; do i=$((i+1)); echo $i; done
#---
echo $(echo inner) "$(printf 'a\nb\n\n')"
#---
for f in *.txt; do echo "== $f"; wc -l < "$f"; done
#---
case data.csv in *.csv) echo csv;; *) echo other;; esac
#---
x=$(cat notes.txt | sort | uniq -c | sort -rn | head -2); echo "$x"
#---
set -e; false; echo not reached
#---
set -e; false || true; echo reached
#---
cat notes.txt | while read l; do echo "[$l]"; done
#---
{ echo a; echo b; } > out.txt; cat out.txt
#---
echo ${HOME} ${#HOME} ${HOME%/*} ${HOME#/} ${HOME/work/play} ${nope:-def}
#---
a=(x y "z w"); echo ${#a[@]} "${a[@]}" ${a[1]}
#---
(( 3 > 2 )) && echo yes; echo $(( 2**10 )) $(( 7 / 2 )) $(( -7 % 3 ))
#---
[[ abc == a* ]] && echo match; [[ -f README.md && ! -d README.md ]] && echo file
#---
for ((i=0; i<3; i++)); do echo $i; done
#---
cd src; pwd; echo $PWD; cd ..; echo $OLDPWD
#---
echo "a b  c" | { read x y; echo "<$x><$y>"; }
#---
IFS=, read -r a b c <<< "1,2,3"; echo "$a|$b|$c"
#---
./missing.sh; echo $?
#---
x=1; (x=2; echo in $x); echo out $x
#---
echo `echo back tick`
#---
for i in 1 2 3 4 5; do [ $i -eq 2 ] && continue; [ $i -eq 4 ] && break; echo $i; done
#---
cat <<EOF
home=$HOME
$(echo sub)
#---
(( 3 > 2 )) && echo yes; echo $(( 2**10 )) $(( 7 / 2 )) $(( -7 % 3 )) $((1<<4)) $(( 3 > 2 ? 10 : 20 ))
#---
cat <<EOF
home=$HOME
$(echo sub)
EOF
#---
cat <<'EOF' | wc -l
a $x
b
EOF
#---
x=3; y=$((x * 2 + 1)); echo $y; ((y++)); echo $y; let z=y+1; echo $z
#---
f() { if [ "$1" = a ]; then echo A; elif [ "$1" = b ]; then echo B; else echo other; fi; }; f a; f b; f c
#---
for f in src/*.py docs/*; do echo "$(basename "$f")"; done
#---
cnt=0; for l in $(cat notes.txt); do cnt=$((cnt+1)); done; echo $cnt
#---
while IFS=, read -r name age city; do echo "$name is $age ($city)"; done < data.csv
#---
set -euo pipefail; cat missing.txt | wc -l; echo after
#---
set -o pipefail; false | true; echo $?
#---
false | true; echo $?
#---
! true; echo $?; ! false; echo $?
#---
echo "${HOME:0:5}" "${HOME: -3}" "${HOME^^}" "${USER^}"
#---
s="a,b,,c"; IFS=,; for x in $s; do echo "[$x]"; done
#---
s="  a  b  "; set -- $s; echo $#; echo "[$1][$2]"
#---
echo "$@" $#; set -- x "y z"; for a in "$@"; do echo "<$a>"; done; for a in $*; do echo "{$a}"; done; echo "$*"
#---
case "hello.py" in *.txt|*.md) echo doc;; *.py) echo py;& *.sh) echo sh;; esac
#---
x=abc; case $x in a*) echo 1;;& *c) echo 2;; *) echo 3;; esac
#---
v=; echo "${v:-empty}" "${v-unset}" "${u-unset}" "${v:+set}" "${HOME:+set}"
#---
f=src/app.py; echo ${f##*/} ${f%.*} ${f%%/*} ${f#*/} ${f/app/main} ${f//p/P}
#---
x=$(echo hi; exit 3); echo "$x $?"
#---
echo start; exit 4; echo no
#---
for i in 1 2; do for j in a b; do [ $j = b ] && continue 2; echo $i$j; done; done
#---
n=0; until [ $n -ge 3 ]; do n=$((n+1)); done; echo $n
#---
grep -c apple notes.txt && echo found || echo none
#---
if grep -q zzz notes.txt; then echo y; else echo n; fi
#---
out=$(grep -n banana notes.txt | head -2); echo "$out"
#---
echo a > f1; echo b >> f1; cat f1; rm f1; ls f1 2>&1
#---
for x in a b c; do echo $x; done > loop.txt; cat loop.txt
#---
{ echo x; echo y >&2; } 2>/dev/null
#---
echo err >&2
#---
r() { return 5; }; r; echo $?
#---
set -e; f() { false; echo inside; }; f; echo after
#---
set -e; if false; then echo a; fi; echo b
#---
set -e; x=$(false); echo after
#---
echo $((10 / 0))
#---
a=(); echo ${#a[@]}; a+=(one); a+=(two three); echo "${a[@]}" ${#a[@]}
#---
files=(*.txt); echo "${files[0]}" "${#files[@]}"
#---
shopt -s nullglob; x=(*.zzz); echo ${#x[@]}
#---
echo *.zzz
#---
[[ $HOME == /work* ]] && echo yes; [[ "a b" == "a b" ]] && echo eq; [[ 10 -gt 9 ]] && echo gt; [[ abc < abd ]] && echo lt
#---
x="a*"; [[ abc == $x ]] && echo pat; [[ abc == "$x" ]] || echo lit
#---
echo $'tab\there' $'nl\\n'
#---
printf '%s\n' "$(seq 3)"
#---
bash -c 'echo $0 $1' zero one
#---
echo 'echo script $1 $#; exit 2' > s.sh; bash s.sh a b; echo $?
#---
printf '#!/bin/bash\necho hi from $0\n' > t.sh; chmod +x t.sh; ./t.sh
#---
x=1; f() { x=2; }; f; echo $x
#---
f() { local x=2; g; }; g() { echo $x; }; x=1; f; echo $x
#---
echo $LINENO
echo $LINENO
#---
cd nope
#---
cat nofile.txt; echo "st=$?"
#---
echo $(( 0x1F + 010 + 2#101 ))
#---
x=5; echo $(( x += 3 )) $x
#---
echo ${#}
#---
echo "${x:-$(echo dflt)}"
#---
IFS= read -r line <<< "  spaced  "; echo "[$line]"
#---
read a b <<< "one two three"; echo "[$a][$b]"
#---
read -r a <<< 'back\slash'; echo "$a"; read a <<< 'back\slash'; echo "$a"
#---
echo "x" | read v; echo "[$v]"
#---
while read -r l; do echo "$l"; done <<< "$(printf 'a\nb')"
#---
seq 5 | while read n; do if [ $((n % 2)) -eq 0 ]; then echo even $n; fi; done
#---
for f in $(find src -name '*.py' | sort); do echo "file: $f"; done
#---
echo {a,b}{1,2} {1..3}
#---
echo ~ ~/x
#---
x='$HOME'; echo "$x" $x
#---
echo "a\"b" 'c\d' "e\$f" "g\\h"
#---
echo -n "no nl"; echo
#---
t=$(mktemp -d); echo ok
#---
func_with_heredoc() {
  cat <<EOT
in func: $1
EOT
}
func_with_heredoc arg1
#---
if [ -d src ] && [ -f README.md ]; then
  echo both
fi
#---
x=10
if (( x > 5 )); then
  echo "big $x"
fi
#---
arr=(b a c)
for i in "${!arr[@]}"; do echo $i; done
#---
awk '{print $1}' notes.txt
#---
awk -F, '{print $2, $1}' data.csv
#---
awk -F, 'NR>1{s+=$2} END{print s, NR}' data.csv
#---
awk -F, 'FNR > 1 { n[$3]++; t[$3] += $2 } END { for (c in n) printf "%s,%d,%.2f\n", c, n[c], t[c] }' data.csv
#---
awk -F, 'NR>1 {s[$2]+=$4; c[$2]++} END{for(k in s) printf "%s %d %.2f\n", k, c[k], s[k]}' data2.csv
#---
awk '$2=="ERROR"' log.txt | wc -l
#---
awk '$2 == "ERROR" { print $3 }' log.txt | sort | uniq -c | sort -k1,1nr -k2,2
#---
awk '{print NR": "NF" fields"}' words.txt
#---
awk 'BEGIN{print 1/3, 2^31, 0.1+0.2, 100/3, 1e6, 1e-6, 123456.7, -2147483648, 2147483647}'
#---
awk 'BEGIN{printf "%d %5.2f %-6d| %x %o %c %e %g %G %s\n", 3.9, 2.675, 42, 255, 8, 65, 12345.678, 0.0001234, 1e-10, "str"}'
#---
awk 'BEGIN{x["b"];x["a"];x["c"];x[10];x[9];x["x y"]; for(k in x) print k}'
#---
awk 'BEGIN{n=split("a b c d e f g h i j k", arr); for (k in arr) print k, arr[k]}'
#---
awk '{ $2 = "X"; print; print NF }' words.txt
#---
awk '{ gsub(/o/, "0"); print }' words.txt
#---
awk '{ n = sub(/[aeiou]+/, "<&>"); print n, $0 }' words.txt
#---
awk 'length > 10' words.txt
#---
awk '{print length($0), toupper(substr($0, 1, 3)), index($0, "o")}' words.txt
#---
awk 'NR==1, NR==2 { print "range:", $0 }' notes.txt
#---
awk '/apple/ { c++ } END { print c+0 }' notes.txt
#---
awk 'BEGIN { while ((getline line < "data.csv") > 0) n++; print n }'
#---
awk -v x=5 'BEGIN { print x * 2, x "" }'
#---
awk 'function f(a, b) { return a + b } { s = f(s, $1) } END { print s }' notes.txt
#---
awk 'function fmt(cents,    sign, ip, fp) { sign=""; if (cents<0){sign="-";cents=-cents} ip=int(cents/100); fp=cents%100; return sprintf("%s%d.%02d", sign, ip, fp) } { printf "fmt=[%s]\n", fmt($1) }' notes.txt
#---
printf '100\tfood\t12\n' | awk -F'\t' '{ printf "NF=%d [%s][%s][%s]\n", NF, $1, $2, $3 }'
#---
awk 'BEGIN { s = "a.b.c"; n = split(s, p, "."); print n, p[1], p[3] }'
#---
awk 'BEGIN { if (!(3 in a)) print "no"; a[3]; if (3 in a) print "yes"; delete a[3]; print length(a) }'
#---
awk '{ for (i = NF; i > 0; i--) printf "%s%s", $i, (i > 1 ? OFS : ORS) }' words.txt
#---
awk 'BEGIN { printf "%s|%5s|%-5s|%.2s|%c\n", 1e6, "ab", "ab", "abcdef", "hello" }'
#---
awk 'NR % 2 == 0 { next } { print NR, $0 }' notes.txt
#---
awk '{ a[$0]++ } END { for (k in a) if (a[k] > 1) print k, a[k] }' notes.txt
#---
awk 'BEGIN { x = 17; print x / 3; OFMT = "%.2f"; print x / 3; y = x / 3 ""; print y }'
#---
awk 'END { print NR, $0 }' notes.txt
#---
echo "a b c" | awk '{ $5 = "e"; print; print NF; NF = 2; print; $0 = "x y"; print $2, NF }'
#---
awk 'BEGIN { print substr("hello", 0, 2), substr("hello", -1, 3), substr("hello", 2), substr("hello", 1.5, 2) }'
#---
awk 'BEGIN { print -2^2, 2^3^2, 10 % 3, -10 % 3, 7.5 % 2, 2^0.5 }'
#---
awk 'BEGIN { print 1 == 1.0, "a" < "b", 10 < 9, "10" < "9" }'
#---
echo "10 9" | awk '{ print ($1 < $2), ($1 < "9") }'
#---
awk '{ print $NF }' words.txt
#---
awk '{ s = s $1 "," } END { print s }' notes.txt
#---
awk 'BEGIN { exit 3 } END { print "end" }'; echo "rc=$?"
#---
awk '{ print > "out_" NR ".txt" } END { close("out_1.txt"); while ((getline l < "out_1.txt") > 0) print "read:", l }' words.txt; ls out_*
#---
awk 'BEGIN { print "err" > "/dev/stderr"; print "out" }'
#---
awk '{ x[NR] = $0 } END { for (i = NR; i >= 1; i--) print x[i] }' words.txt
#---
awk 'BEGIN{for(i=1;i<=20;i++) a[i*7]=i; for(k in a) printf "%s ", k; print ""}'
#---
awk 'BEGIN{a["x"]=1; a[1]=2; a["1"]=3; a[2]; for(k in a) print k, a[k]}'
#---
awk 'BEGIN { printf "%5.1f|%-8.3e|%08.3f|%+d|% d|%#o|%#x|%.0f|%.0f|%.0f\n", 3.14159, 1234.5, -3.14159, 5, 5, 8, 255, 0.5, 1.5, 2.5 }'
#---
awk 'BEGIN { print length("héllo"), toupper("aé") }'
#---
awk '$3 ~ /^[a-z]+$/ && NF >= 3 { print $3 }' words.txt
#---
awk 'BEGIN { s = "aaa"; n = gsub(/a*/, "-", s); print n, s; t = "abc"; gsub(/x*/, "-", t); print t; u = "baaac"; gsub(/a*/, "X", u); print u }'
#---
awk 'BEGIN { v = "abc"; sub(/b/, "\\&", v); print v; w = "abc"; sub(/b/, "\\\\&", w); print w; z = "abc"; gsub(/b/, "[\\\\]", z); print z }'
#---
awk 'BEGIN { print match("foobar", /o+/), RSTART, RLENGTH; print match("x", /y/), RSTART, RLENGTH }'
#---
awk 'BEGIN { print index("abc", ""), index("", "a"), index("abcabc", "ca") }'
#---
awk '{ printf("%-10s|%5d\n", $1, NR) }' notes.txt | head -3
#---
awk 'BEGIN { x = "3.0"; y = 3; print (x == y), (x "" == y "") }'
#---
echo " 12 " | awk '{ print ($0 == 12), ($0 < 2), $1 + 1 }'
#---
awk 'BEGIN { CONVFMT = "%.2f"; a = 3.14159; b = a ""; print b; x[a] = 1; for (k in x) print k }'
#---
awk -F'[,;]' '{ print $2 }' <<< 'a,b;c'
#---
awk -F', *' '{ print $2 "|" $3 }' <<< 'a,  b,c'
#---
awk 'BEGIN { do { i++ } while (i < 5); print i; for (;;) { j++; if (j > 3) break }; print j }'
#---
awk '{ for (i = 1; i <= NF; i++) if ($i ~ /^[0-9]+$/) sum += $i } END { print sum }' notes.txt
#---
awk 'BEGIN { a = "x"; b = a++; print a, b }'
#---
awk 'BEGIN { print substr("abcdefgh", 3, 2) substr("abcdefgh", 7) }'
#---
awk -v n=3 'NR <= n' notes.txt
#---
awk 'NR==FNR { a[$1]; next } $1 in a' notes.txt notes.txt | head -3
#---
awk '{ print FILENAME, FNR }' notes.txt words.txt | tail -2
#---
awk 'BEGIN { getline; print "got", $0, NR }' < words.txt
#---
sort notes.txt
#---
sort -n notes.txt
#---
sort -rn notes.txt
#---
sort -u notes.txt
#---
sort -t, -k2 -n data.csv
#---
sort -t, -k3,3 data.csv
#---
sort -t, -k3,3 -k1,1r data.csv
#---
printf '  3 tls\n  3 proxy\n  3 auth\n  5 db\n  2 queue\n' | sort -k1,1nr -k2,2
#---
printf '  3 tls\n  3 proxy\n  3 auth\n  5 db\n  2 queue\n' | sort -rn
#---
printf 'b 2\na 10\nc 1\na 2\n' | sort -k2n
#---
printf 'b 2\na 10\nc 1\na 2\n' | sort -k2,2n -k1,1
#---
printf 'x\tb\t3\ny\ta\t3\nz\tc\t1\n' | sort -t$'\t' -k3,3nr -k2,2
#---
printf '1.5\n-2\n10\n1e2\n0.1\nabc\n-0\n' | sort -g
#---
printf '1.5\n-2\n10\n1e2\n0.1\nabc\n-0\n' | sort -n
#---
printf 'B\na\nC\nb\n' | sort -f
#---
printf 'B\na\nC\nb\n' | sort
#---
printf 'a b\na  b\n a b\n' | sort -k2
#---
printf 'a b\na  b\n a b\n' | sort -b -k2
#---
printf 'z9\nz10\nz1\n' | sort -k1.2n
#---
printf 'one\ntwo\nthree\n' | sort -r
#---
printf 'c\nb\na' | sort
#---
sort -t, -k2,2nr data.csv | head -3
#---
printf 'x,1\ny,1\nz,0\n' | sort -t, -k2,2 -u
#---
printf 'x,1\ny,1\nz,0\n' | sort -t, -k2,2 -s
#---
printf 'a\0c\0b\0' | sort -z | tr '\0' '\n'
#---
sort missing.txt; echo $?
#---
printf '10\n9\n100\n' | sort -k1,1
#---
printf 'b 1\nb 1\na 2\n' | sort -k2,2n -u
#---
cat notes.txt words.txt | sort | uniq -c | sort -rn | head -5
#---
printf 'a.b.c\na.c.b\n' | sort -t. -k3
#---
printf '%s\n' 3.10 3.9 3.2 | sort -t. -k1,1n -k2,2n
#---
printf '%d|%5d|%-5d|%05d|%+d|% d\n' 42 -42 7 3 5 6
#---
printf '%x|%X|%#x|%o|%#o|%u|%#x\n' 42 -42 7 3 5 6 0
#---
printf '%s|%5s|%-5s|%.2s\n' 42 -42 7 3 5 6
#---
printf '%c|%b|\n' 4 'a\tb' 7
#---
printf '%d\n' abc 3.5 0x1F 010 "'A" ' 12' '12 ' -0; echo st=$?
#---
printf '%s-%s\n' a b c; printf 'x\n' extra; printf '%b\n' 'a\tb\c' 'more'; echo; printf '\101\x41\0101|\e|\q\n'
#---
printf '%.2f %.2f %.1f %g %e %f\n' 0.125 1.5 0.25 100000 1234567 3
#---
printf '%.2f\n' 2.675
#---
printf '%5.1f|%-8.3e|%08.3f|%.0f|%G|%g\n' 3.14159 1234.5 -3.14159 3.5 0.00001234 1e100
#---
printf '%f\n' abc; echo $?
#---
printf '%.3s|%c|%5c|\n' abcdef xyz q
#---
printf '%-10s|%5d\n' name 42 other 7
#---
printf 'no newline'
#---
printf '%%|%5%|\n'
#---
printf '%*d|%-*d|%.*f\n' 5 42 4 7 2 3.14159
#---
printf 'ab\n\x01\x80\xc3\xa9\x7f\t\r\0 z' | od -c
#---
printf 'abcdefghijklmnopqrstuvwxyz0123456789' | od -c
#---
printf 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaab' | od -c
#---
printf 'ab\n\x01\x80' | od -An -tx1
#---
printf 'ab\n\x01\x80' | od -t d1
#---
printf 'ab\n\x01\x80' | od
#---
printf 'ab\n' | od -b
#---
printf 'hello\n' | xxd
#---
printf 'abcdefghijklmnopqrstuvwxyz0123456789' | xxd
#---
printf 'hello\n' | xxd -p
#---
head -c 40 /dev/zero | xxd -p
#---
printf '' | xxd; printf '' | od -c
#---
echo x | od -A d -c
#---
cat -A notes.txt | head -3; cat -n noeol.txt words.txt; cat -e noeol.txt; printf 'a\t\x01\x80\n\n\n\nb\n' | cat -vTs
#---
md5sum README.md notes.txt; sha256sum README.md; echo hi | md5sum; md5sum nofile
#---
cat -b README.md
#---
tail -c 1 data.csv | xxd
#---
printf 'x\ty\n' | od -c | head -2
#---
od -c noeol.txt
#---
printf '\xff\xfe' | od -tx2; printf 'abcd' | od -to4 -tx4
#---
find . -name '*.py' | sort
#---
find . -path ./src -prune -o -type f -print | sort
#---
find . -type f -name '*.md' ! -name 'api.md' -printf '%P\n' | sort
#---
find . -type f -printf '%f %h %d %y %s\n' | sort
#---
find src -type f -exec wc -l {} + | sort
#---
find . -name '*.txt' -exec grep -l apple {} \; | sort
#---
find . -name "sub" -type d -exec rm -rf {} + ; find . | sort
#---
find . -name "*.csv" -delete; ls
#---
find . -maxdepth 1 -type f -name '*.txt' -print0 | sort -z | xargs -0 -r wc -l
#---
find . -maxdepth 1 -name '*.zzz' -print0 | xargs -0 -r wc -l; echo rc=$?
#---
find . -maxdepth 1 -name '*.zzz' | xargs wc -l; echo rc=$?
#---
find docs src -name '*.md' -o -name '*.py' | sort
#---
find . -type d | sort
#---
find . -type f -empty
#---
printf 'a\nb c\n' | xargs -d '\n' -n 1 echo
#---
find . -name '.*' | sort
#---
ls -a .h*; ls .*
#---
jq 'length' raw.json
#---
jq '[.[].id] | . == sort' raw.json
#---
jq '[.[].id] | length == (unique | length)' raw.json
#---
jq '[.[] | keys] | unique' raw.json
#---
jq '[.[] | select(.id == 3)]' raw.json
#---
jq '[.[] | select(.id == 3)] | sort_by(.updated_at) | last' raw.json
#---
jq 'group_by(.id) | map(max_by(.updated_at))' raw.json
#---
jq 'group_by(.id) | map(max_by(.updated_at)) | map(select(.active != false)) | length' raw.json
#---
jq 'group_by(.id) | map(max_by(.updated_at)) | map(select(.active != false)) | map({id: .id, name: .user_name, email: (.mail | gsub("^\\s+|\\s+$"; "") | ascii_downcase), tags: (if .tags == null then [] else (.tags | unique | sort) end), updated_at: .updated_at}) | sort_by(.id)' raw.json
#---
jq -c '.[0] | to_entries' raw.json
#---
jq -r '.[] | .user_name' raw.json
#---
jq '.[0] | has("active"), (.active | type)' raw.json
#---
jq '.[3].score * 2, .[3].score / 3' raw.json
#---
jq -c '[.[] | {id, name: .user_name}]' raw.json
#---
jq '.[] | select(.tags != null) | .tags | join(",")' raw.json
#---
jq -n '1/3, 2/3, 0.1+0.2, -1/3, 100, 1e17, 0.00001, 1.5e300, [1,2.5]'
#---
jq -n '"a,b,,c" | split(",")' -c
#---
jq -n '[1,null,"x",true] | join("-")'
#---
jq -n '{"a":1} + {"b":2,"a":3}' -c
#---
jq -n '[3,1,2] | sort, unique, min, max, add'
#---
jq -S . raw.json | head -12
#---
jq '.[0].mail | ltrimstr(" ") | rtrimstr(" ") | ascii_downcase' raw.json
#---
jq -r '.[] | "\(.id): \(.user_name)"' raw.json
#---
jq -r '.[] | [.id, .user_name] | @csv' raw.json
#---
jq -r '.[] | [.id, .user_name] | @tsv' raw.json
#---
jq '.[] | .tags // []' -c raw.json
#---
jq 'map(.id) | add' raw.json
#---
jq '[.[] | .id] | reduce .[] as $x (0; . + $x)' raw.json
#---
jq '.[0] | .tags | unique | sort' -c raw.json
#---
jq 'group_by(.id) | map(max_by(.updated_at)) | .[0] | if .active == false then "DROP" else "KEEP" end' raw.json
#---
jq 'group_by(.id) | map(max_by(.updated_at)) | .[0] | .active | not' raw.json
#---
jq '.[] | select(.id == 1 or .id == 2) | .id' raw.json
#---
jq . raw.json
#---
jq -c 'map(select(.score)) ' raw.json
#---
jq --arg x 3 '.[] | select(.id == ($x|tonumber)) | .user_name' raw.json
#---
jq '.[5]' raw.json
#---
jq '.[0].nope.deeper' raw.json
#---
echo '{"a":[]}{"b":{}}' | jq .
#---
jq -n '"\u007f\u0000\u001f"'
#---
jq '.[].id' raw.json | sort -n
#---
jq -e '.[0].active' raw.json; echo $?
#---
T=$(mktemp -d); cd "$T" && pwd | wc -c && mkdir x && ls
#---
T=$(mktemp -d); echo "$T"
#---
cd /tmp && pwd && mkdir -p a/b && cd a/b && pwd
#---
diff <(sort notes.txt) <(sort notes.txt) && echo same
#---
diff -q <(echo a) <(echo b); echo rc=$?
#---
diff -q <(echo a) <(echo a) >/dev/null && echo IDENTICAL
#---
cat <(echo hi) <(echo there)
#---
wc -l <(cat notes.txt)
#---
diff README.md README.md; echo $?
#---
cmp -s notes.txt words.txt; echo $?
#---
printf 'worker 2\nedge proxy\nauth\nbilling\n' | sort -V
#---
printf '%s\n' 'foo-1.0~rc1' 'file1.txt' '2.0' 'foo-1.0' '10.0' 'z9.9' '1b' | sort -V
#---
printf '%s\n' '10.0' '.hidden' 'foo-1.0.1' | sort -V
#---
printf '%s\n' '1b' 'b' 'abc.d' '01' '2' 'file1.txt' | sort -V
#---
printf '%s\n' '~' '1.10' 'file10.txt' 'x~' '2' 'x~1' 'abc.D' 'a' '1.2' 'file2.txt' | sort -V
#---
printf '%s\n' '01' 'abc.D' '~' 'foo-1.0.1' 'file10.txt' 'z9.9' 'abc.d' | sort -V
#---
printf '%s\n' '10' '1a' '.hidden' 'a' | sort -V
#---
printf '%s\n' '1.2' 'foo-1.0.1' 'z9.9' | sort -V
#---
printf '%s\n' '~' '01' 'v1.10' 'file.tar.gz' 'z9.9' | sort -V
#---
printf '%s\n' 'x~' 'abc.d' 'a1b2' '1b' '1.2' '01' | sort -V
#---
printf '%s\n' 'z9.9' 'abc.d' 'file10.txt' 'v1.10' 'a' 'file1.txt' | sort -V
#---
printf '%s\n' '01' 'abc.D' '10' 'v1.2.3' '1' 'file.tar.gz' 'v1.10' '1a' 'x~1' | sort -V
#---
printf '%s\n' '1a' 'a1b2' 'foo-1.0' | sort -V
#---
printf '%s\n' '1' 'v1.10' 'file1.txt' '10.0' 'abc.D' '.' 'foo-1.0' 'file.tar.gz' | sort -V
#---
printf '%s\n' '.' 'foo-1.0' '01' 'b' 'v1.2.3' | sort -V
#---
printf '%s\n' 'z9.9' 'foo-1.0~rc1' 'file1.txt' | sort -V
#---
printf '%s\n' 'a' 'x~' '2.0' 'file2.txt' 'file1.txt' 'file10.txt' 'x~1' 'z9.9' '.hidden' | sort -V
#---
printf '%s\n' 'foo-1.0' '01' '1a' | sort -V
#---
printf '%s\n' '2' 'foo-1.0.1' '1.10' '10.0' '.hidden' 'file1.txt' | sort -V
#---
printf '%s\n' 'abc.d' '..' 'v1.2.3' 'foo-1.0.1' '.hidden' '2' 'x~1' 'foo-1.0~rc1' | sort -V
#---
printf '%s\n' '~' 'v1.10' 'b' 'file2.txt' '1' '1.2' 'file.tar.gz' '..' | sort -V
#---
printf '%s\n' 'abc.D' '10' 'file.tar.gz' 'v1.2.3' 'foo-1.0' 'x~' '1' 'v1.10' | sort -V
#---
printf '%s\n' 'v1.10' '01' '2.0' '1' '1b' '10' 'foo-1.0~rc1' 'foo-1.0' | sort -V
#---
printf '%s\n' '.' '01' 'foo-1.0~rc1' 'b' '1' '1a' 'x~' | sort -V
#---
printf '%s\n' 'b' '1.10' 'foo-1.0~rc1' '1a' 'file1.txt' 'v1.2.3' '.hidden' '1b' 'file2.txt' | sort -V
#---
printf '%s\n' 'b' 'abc.D' '1b' '2.0' '.' | sort -V
#---
printf 'b 1.10\na 1.9\nc 1.10a\n' | sort -k2,2V -k1,1
#---
while read -r l; do echo "[$l]"; done < noeol.txt
#---
IFS=: read -r a b c <<< "x:y"; echo "[$a][$b][$c]"
#---
IFS=, read -r a b <<< "1,2,3,4"; echo "[$a][$b]"
#---
IFS=, read -r a b <<< "1,2,"; echo "[$a][$b]"
#---
IFS=" ," read -r a b c <<< " ,x , y"; echo "[$a][$b][$c]"
#---
read -r a <<< ""; echo "rc=$? [$a]"
#---
printf 'a b\n' | { read -r x; read -r y; echo "[$x][$y] $?"; }
#---
set -e; f() { false; echo in; }; f || echo caught; echo after
#---
set -e; (false); echo after
#---
set -e; x=$(false; echo y); echo "x=$x"
#---
set -e; false | true; echo pipe-ok; set -o pipefail; false | true; echo unreachable
#---
set -e; if ! false; then echo neg; fi; ! true; echo after-neg
#---
(exit 3); echo $?; ( exit 4 ) || echo "or $?"
#---
echo a | (read x; echo "sub [$x]"; exit 2); echo "st=$?"
#---
for i in 1 2 3; do echo $i; done | while read n; do [ $n = 2 ] && exit 5; echo "n=$n"; done; echo "st=$?"
#---
f() { echo "$#: $*"; shift; echo "$#: $@"; }; f a "b c" d
#---
f() { echo "[$1]"; }; f "$(printf 'x\ny')"
#---
x="a  b"; echo $x "$x" ${x// /_}; y=(${x}); echo ${#y[@]}
#---
case "a.b" in *.c) echo c;; *.b) echo b;;& a*) echo a;; esac
#---
for f in nonexistent*.zzz; do echo "[$f]"; done
#---
shopt -s nullglob; for f in nonexistent*.zzz; do echo "[$f]"; done; echo done
#---
echo "$(echo "$(echo nested "quotes")")"
#---
echo `echo \`echo inner\``
#---
a=5; echo $((a++ + ++a)) $a
#---
echo $(( (1+2) * 3 ** 2 )) $(( 017 )) $(( 0x10 )) $(( -5 / 2 )) $(( -5 % 2 ))
#---
x=; echo "${x:-unset-or-empty}" "${x-unset}" "${y:=assigned}" "$y"
#---
s=hello; echo ${s:1} ${s:1:3} ${s: -2} ${s:10} "[${s:0:0}]"
#---
p=/a/b/c.tar.gz; echo ${p##*/} ${p#*.} ${p%%.*} ${p%/*}
#---
cat <<-EOF
	tab indented
	  more
	EOF
#---
cat <<EOF | wc -l
$(seq 3)
EOF
#---
i=0; while true; do i=$((i+1)); [ $i -ge 3 ] && break; done; echo $i
#---
for ((i=0, j=10; i<3; i++, j--)); do echo $i $j; done
#---
declare -a arr=(1 2 3); echo ${arr[@]}
#---
declare -A a; a[foo]=1; a[bar]=2; echo "${a[foo]} ${a[bar]} ${#a[@]}"
#---
declare -A a=([x]=10 [y]=20 [z]=30); echo "${a[x]} ${a[y]} ${a[z]} ${#a[@]}"
#---
declare -A a; for k in alpha beta gamma delta epsilon zeta eta theta iota kappa; do a[$k]=1; done; echo "${!a[@]}"
#---
declare -A a; a[foo]=hello; a[foo]+=" world"; unset "a[missing]"; echo "${a[foo]}"
#---
declare -A a; a[k1]=v1; a[k2]=v2; unset "a[k1]"; echo "${a[k1]:-NONE} ${a[k2]} ${#a[@]}"
#---
declare -A a; k=mykey; a[$k]=42; echo "${a[$k]} $(( a[$k] + 8 ))"
#---
f() { local -A m; m[a]=7; echo "${m[a]}"; }; f; echo "${m[a]:-unset}"
#---
printf "a\nb\nc\n" | xargs -I{} sh -c 'echo item={}'
#---
printf "foo bar baz\n" | xargs sh -c 'for x; do echo got:$x; done' _
#---
find src -type f -exec sh -c 'echo file=$1' _ {} \; | sort
#---
find src -type f -exec sh -c 'echo count=$#' _ {} +
#---
timeout 5 bash -c 'echo ok:$1' _ hello
#---
export A=1 B; echo $A
#---
unset nothere; echo ok
#---
f() { return; }; false; f; echo $?
#---
g() { local -i n=3; echo $n; }; g
#---
x=1; { x=2; }; echo $x; (x=3); echo $x
#---
echo hi > /dev/stderr
#---
ls /workspace/src | head -1
#---
cd src && cd .. && pwd
#---
[[ -n "" ]] || echo empty; [[ ! -z x ]] && echo nonempty; [[ a < b && b > a ]] && echo ordered
#---
[[ "abc" == *b* ]] && echo glob; [[ "abc" == "*b*" ]] || echo literal
#---
[[ 5 -gt 3 ]] && [[ 2 -le 2 ]] && echo arith
#---
v=$((2**62)); echo $v $((v*2)) $((v*4))
#---
echo "${#}" "$#" "${@:-none}"
#---
set -- a b c d; echo "${@:2}" "${@:2:1}" "${!#}"
#---
printf '%s\n' a b c | sort -r | head -n 2 | tail -n 1
#---
true && { echo t1; false; } || echo t2
#---
echo $((1/0)) 2>/dev/null; echo after-div
#---
x=abc; echo ${x^} ${x^^} ${x,,}; y=ABC; echo ${y,}
#---
arr=(c a b); IFS=$'\n' sorted=($(sort <<<"${arr[*]}")); unset IFS; echo "${sorted[@]}"
#---
echo "a'b" 'c"d' $'e\'f'
#---
echo -e "x\ty" -n; echo -n "no"; echo
#---
printf "%s %s\n" one
#---
f() { echo "fn $FUNCNAME"; }; f
#---
echo $SHLVL $USER $HOME $PWD
#---
bash -c 'echo $SHLVL; exit 7'; echo $?
#---
echo 'echo "args: $# $1"; echo "src: ${BASH_SOURCE[0]} $0"' > t.sh; bash t.sh x y; bash ./t.sh
#---
printf 'f() { echo "in f: $1"; }\nf "$@"\n' > lib.sh; bash lib.sh hello
#---
set -- a b c d; echo "${@:2}" "${@:2:1}"; for x in "${@:3}"; do echo "[$x]"; done
#---
arr=(p q r s); echo "${arr[@]:1}" "${arr[@]:1:2}" "${arr[@]: -2}"
#---
f() { echo "first=$1 rest=${*:2}"; }; f one two three
#---
[ a b c d ]; echo $?
#---
x="a b"; [ $x = c ]; echo $?
#---
test a b c d e; echo $?
""".strip().split("\n#---\n")


def join_multiline(lines):
    """Re-join heredoc cases (a line with << continues until its delimiter)."""
    out, i = [], 0
    while i < len(lines):
        line = lines[i]
        m = re.search(r"<<-?\s*'?\"?(\w+)'?\"?\s*$", line)
        if m and "<<<" not in line:
            d = m.group(1)
            block = [line]
            i += 1
            while i < len(lines):
                block.append(lines[i])
                if lines[i].strip() == d:
                    break
                i += 1
            # following lines that belong to the same case (e.g. "cat gen.py" after a heredoc)
            out.append("\n".join(block))
            i += 1
            continue
        out.append(line)
        i += 1
    return out


class Gpu:
    def __init__(self, lib):
        self.L = ctypes.CDLL(lib)
        self.L.sbx_ws_new.restype = ctypes.c_void_p
        self.L.sbx_ws_out.restype = ctypes.c_void_p
        for f in ("sbx_ws_put", "sbx_ws_mkdir", "sbx_ws_nino", "sbx_ws_ino", "sbx_sh", "sbx_ws_free"):
            getattr(self.L, f).argtypes = None

    def run(self, cmd, files, dirs):
        L = self.L
        h = ctypes.c_void_p(L.sbx_ws_new(1 << 14, 64 << 20, 256 << 20))
        for p, d in files.items():
            pb = ("/workspace/" + p).encode()
            L.sbx_ws_put(h, pb, len(pb), d, len(d))
        for p in dirs:
            pb = ("/workspace/" + p).encode()
            L.sbx_ws_mkdir(h, pb, len(pb))
        cb = cmd.encode()
        why = ctypes.create_string_buffer(128)
        st = L.sbx_sh(h, cb, len(cb), why, 128)
        n = ctypes.c_uint32()
        p = L.sbx_ws_out(h, ctypes.byref(n))
        out = ctypes.string_at(p, n.value)
        ws_files, ws_dirs = {}, set()
        for i in range(L.sbx_ws_nino(h)):
            pp, np_, dp, dn, fl = ctypes.c_void_p(), ctypes.c_uint32(), ctypes.c_void_p(), ctypes.c_uint32(), ctypes.c_uint32()
            L.sbx_ws_ino(h, i, ctypes.byref(pp), ctypes.byref(np_), ctypes.byref(dp), ctypes.byref(dn), ctypes.byref(fl))
            if fl.value & 4 or not fl.value & 1:
                continue
            path = ctypes.string_at(pp, np_.value).decode()
            if path.startswith("\x01"):
                continue          # the agent's private /tmp (the jail's /tmp is private too)
            if fl.value & 2:
                ws_dirs.add(path)
            else:
                ws_files[path] = ctypes.string_at(dp, dn.value) if dn.value else b""
        L.sbx_ws_free(h)
        return st, out, ws_files, ws_dirs, why.value.decode()


def parent_dirs(files):
    s = set()
    for p in files:
        parts = p.split("/")[:-1]
        for k in range(1, len(parts) + 1):
            s.add("/".join(parts[:k]))
    return s


def normalize(cmd, text):
    t = text
    # bash's own error prefix depends on version and invocation ("/bin/bash: line 0:" vs "bash: line 1:")
    t = re.sub(r"(?m)^(/bin/)?bash: (line \d+: )?", "bash: ", t)
    # ls -l: dates, sizes of directories and the "total" line are filesystem details
    t = re.sub(r"(?m)^([d\-][rwx\-]{9}) +\d+ +\S+ +\S+ +([\d.]+[KMG]?) +\w{3} +\d+ +[\d:]{4,5} ", r"\1 N agent agent \2 DATE ", t)
    t = re.sub(r"(?m)^(d[rwx\-]{9} N agent agent) \d+ ", r"\1 DIRSIZE ", t)
    t = re.sub(r"(?m)^total [\d.]+[KMG]?$", "total N", t)
    t = re.sub(r"(?m)^(d[rwx\-]{9} N agent agent) +[\d.]+[KMG]? ", r"\1 DIRSIZE ", t)
    t = re.sub(r"(?m)^([d\-][rwx\-]{9} N agent agent) +(\S+) +DATE ", r"\1 \2 DATE ", t)
    # traversal order of find / grep -r / rg / xargs over find is directory order on the real fs
    if re.search(r"\bfind\b|grep -r|grep -l|\brg\b|-rn|-rh|-rl", cmd):
        t = "\n".join(sorted(t.split("\n")))
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", default=os.path.join(HERE, "..", "csrc", "libsbx_host.so"))
    ap.add_argument("--traces", default=None)
    ap.add_argument("--only", type=int, default=0)
    ap.add_argument("--show", type=int, default=12)
    a = ap.parse_args()
    cases = [("unit", c) for c in join_multiline(CASES)] + [("lang", c) for c in LANG_CASES]
    if a.traces:
        for line in open(a.traces):
            s = json.loads(line)
            for c in s["calls"]:
                if c["tool"] == "bash" and c.get("place") == "GPU":
                    cmd = c["args"]["command"] or ""
                    # trace commands name the recorder's absolute project dir: map it onto /workspace
                    cwd = (s.get("cwd") or "").rstrip("/")
                    if cwd.startswith("/"):
                        cmd = cmd.replace(cwd, "/workspace")
                    cases.append(("trace", cmd))
    if a.only:
        cases = cases[:a.only]
    gpu = Gpu(a.lib)
    jl = jail.Jail(limits={"disk": "64m", "wall_s": 20, "cpu_s": 10})
    files = {k: v.encode() for k, v in FIXTURE.items()}
    res = {"pass": 0, "fail": 0, "unsupported": 0}
    by_kind = {}
    why = {}
    shown = 0
    for kind, cmd in cases:
        st, out, gf, gd, w = gpu.run(cmd, files, DIRS)
        k = by_kind.setdefault(kind, {"pass": 0, "fail": 0, "unsupported": 0})
        if st == 1000:
            res["unsupported"] += 1
            k["unsupported"] += 1
            why[w] = why.get(w, 0) + 1
            continue
        r = jail.Jail.run(jl, "exec 2>&1; cd /workspace; " + cmd, files=files, shell="/bin/bash", dirs=DIRS)
        jf = {p: d for p, d in files.items() if p not in r["deleted"]}
        jf.update(r["changed"])
        jd = set(r["dirs"])
        ok_status = r["exit"] == st
        ok_out = normalize(cmd, r["out"]) == normalize(cmd, out.decode("utf-8", "replace"))
        ok_ws = jf == gf and jd == (gd | parent_dirs(gf))
        if ok_status and ok_out and ok_ws:
            res["pass"] += 1
            k["pass"] += 1
        else:
            res["fail"] += 1
            k["fail"] += 1
            if shown < a.show:
                shown += 1
                print("FAIL %s: %r" % (kind, cmd[:160]))
                if not ok_status:
                    print("   status gpu %d bash %d" % (st, r["exit"]))
                if not ok_out:
                    print("   gpu : %r" % out.decode("utf-8", "replace")[:300])
                    print("   bash: %r" % r["out"][:300])
                if not ok_ws:
                    print("   ws diff files:", sorted(set(jf.items()) ^ set(gf.items()))[:4], "dirs:", sorted(jd ^ (gd | parent_dirs(gf)))[:6])
    print(json.dumps({"total": res, "by_kind": by_kind}))
    print("unsupported reasons:", sorted(why.items(), key=lambda x: -x[1])[:12])


if __name__ == "__main__":
    main()
