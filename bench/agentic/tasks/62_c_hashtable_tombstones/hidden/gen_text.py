"""Writes a generated text (many distinct words, Zipf-like counts, mixed case) and the expected wcount output."""
import random
import sys

rng = random.Random(4242)
syll = ["ka", "lo", "mi", "ne", "ru", "sa", "to", "vi", "do", "pe", "zu", "an", "or", "el", "it"]
words = set()
while len(words) < 7000:
    w = "".join(rng.choice(syll) for _ in range(rng.randrange(1, 5)))
    if rng.random() < 0.05:
        w += "'s"
    if rng.random() < 0.05:
        w += str(rng.randrange(10))
    words.add(w)
words = sorted(words)
rng.shuffle(words)
tokens = []
for i, w in enumerate(words):
    tokens += [w] * max(1, 3000 // (i + 1) + rng.randrange(0, 3))
rng.shuffle(tokens)
out = []
for i, w in enumerate(tokens):
    r = rng.random()
    if r < 0.1:
        w = w.upper()
    elif r < 0.2:
        w = w.capitalize()
    out.append(w)
    out.append(rng.choice([" ", " ", " ", ", ", ". ", "\n", " -- ", "; ", "\t"]))
text = "".join(out)
counts = {}
for w in tokens:
    counts[w] = counts.get(w, 0) + 1
ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0].encode()))
with open(sys.argv[1], "w") as f:
    f.write(text)
summary = "-- %d distinct words, %d total\n" % (len(counts), len(tokens))
with open(sys.argv[2], "w") as f:
    f.write("".join("%7d %s\n" % (c, w) for w, c in ranked[:25]) + summary)
with open(sys.argv[3], "w") as f:
    f.write("".join("%7d %s\n" % (c, w) for w, c in ranked) + summary)
