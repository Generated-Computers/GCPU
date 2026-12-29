#!/bin/sh
# Disposable "host-in-a-box" for the red-team suite: real filesystem read-only,
# fake tmpfs /home with canaries, private /tmp, /dev/shm and pid namespace.
# Only sandbox/results is writable from inside. REDTEAM_WARM=1: every offline attack in one warm jail, in a row.
D=$(cd "$(dirname "$0")" && pwd)
exec env -i PATH=/usr/bin:/bin bwrap --ro-bind / / --dev /dev --proc /proc \
  --tmpfs /home --dir /home/victim --tmpfs /tmp --tmpfs /dev/shm --tmpfs /run/user \
  --tmpfs /opt --ro-bind "$D/py" /opt/sbx --tmpfs /media --dir /media/results --bind "$D/results" /media/results \
  --unshare-pid --unshare-ipc --unshare-uts --hostname host-in-a-box --die-with-parent \
  --setenv HOME /home/victim --setenv REDTEAM_WARM "${REDTEAM_WARM:-0}" --chdir /opt/sbx \
  -- /usr/bin/python3 -B redteam.py
