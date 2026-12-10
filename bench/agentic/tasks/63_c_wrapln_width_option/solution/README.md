# wrapln

`wrapln` re-wraps plain-text paragraphs, like a minimal `fmt`. Paragraphs are separated by blank lines;
inside a paragraph all whitespace is collapsed and words are filled greedily into lines of at most 72
characters (or the width given with `-w`). Words longer than a line are never broken.

## Usage

```
wrapln [-w WIDTH] [-p PREFIX] [FILE...]
```

With no FILE, standard input is read.

### Options

| option | meaning |
|---|---|
| `-w WIDTH` | maximum line width, a whole number from 10 to 200 (default 72) |
| `-p PREFIX` | start every output line with PREFIX (the prefix counts towards the width), e.g. `-p '> '` for mail quoting |
| `-h` | show the usage text and exit |

Exit status: 0 on success, 1 if a file could not be read, 2 on a usage error (including an invalid width).

## Building

```
make          # build/wrapln
make test     # runs tests/run_tests.sh against build/wrapln
```
