# shop-web logs

`logs/` holds the nginx access logs of the shop frontend, copied from the web server.
logrotate runs daily: `access.log` is the current file, `access.log.1` is yesterday's,
and older rotations are gzip-compressed (`access.log.2.gz`, `access.log.3.gz`, ...).
Rotation happens at a random time of day, so one calendar day is usually spread over
two files.

Format: nginx `combined`, timestamps in UTC:

    $remote_addr - $remote_user [$time_local] "$request" $status $body_bytes_sent "$http_referer" "$http_user_agent"

`$body_bytes_sent` is logged as `-` when nothing was sent.
