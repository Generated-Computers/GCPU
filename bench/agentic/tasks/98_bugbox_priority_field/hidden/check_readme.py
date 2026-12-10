"""README.md documents the new options: --priority and the priority sort key."""
import sys

text = open("README.md", encoding="utf-8", errors="replace").read()
if "--priority" not in text:
    sys.exit("FAIL: README.md does not mention --priority")
if not any("--sort" in line and "priority" in line.replace("--priority", "") for line in text.splitlines()):
    sys.exit("FAIL: README.md does not document 'priority' as a --sort key")
for word in ("low", "normal", "high", "urgent"):
    if word not in text:
        sys.exit("FAIL: README.md does not list the priority value %r" % word)
