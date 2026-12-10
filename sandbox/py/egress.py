"""Host egress proxy for NET-mode jails.

Listens on a UNIX socket that is bind-mounted into the jail (the jail itself has
no network namespace access).  Speaks HTTP proxy: CONNECT host:port for TLS and
absolute-form requests for plain HTTP.  Every destination is checked against a
domain allow-list; private, loopback, link-local and metadata addresses are
refused even when a name resolves to them (DNS rebinding).  Every decision is
appended to an audit log, and bytes are counted per direction.
"""
import ipaddress
import json
import os
import socket
import threading
import time

DEFAULT_ALLOW = ["huggingface.co", "*.huggingface.co", "hf.co", "*.hf.co", "pypi.org", "files.pythonhosted.org",
                 "github.com", "*.github.com", "*.githubusercontent.com", "registry.npmjs.org",
                 "crates.io", "static.crates.io", "index.crates.io", "proxy.golang.org", "sum.golang.org"]


def host_allowed(host, allow):
    host = host.lower().rstrip(".")
    for a in allow:
        if a == "*":                          # an approved call: any host (private / metadata addresses stay refused)
            return True
        if a.startswith("*.") and (host.endswith(a[1:]) or host == a[2:]):
            return True
        if host == a:
            return True
    return False


def ip_public(ip):
    a = ipaddress.ip_address(ip)
    return not (a.is_private or a.is_loopback or a.is_link_local or a.is_multicast or a.is_reserved
                or a.is_unspecified)


class Egress:
    def __init__(self, sock_path, allow=None, log_path=None, max_bytes=1 << 30):
        self.sock_path, self.allow = sock_path, list(allow or DEFAULT_ALLOW)
        self.log_path, self.max_bytes = log_path, max_bytes
        self.bytes_out = self.bytes_in = 0
        self.events = []
        self._lock = threading.Lock()
        if os.path.exists(sock_path):
            os.unlink(sock_path)
        self.srv = socket.socket(socket.AF_UNIX)
        self.srv.bind(sock_path)
        os.chmod(sock_path, 0o666)
        self.srv.listen(64)
        threading.Thread(target=self._loop, daemon=True).start()

    def _log(self, **ev):
        ev["t"] = time.time()
        with self._lock:
            self.events.append(ev)
            if self.log_path:
                with open(self.log_path, "a") as f:
                    f.write(json.dumps(ev) + "\n")

    def _loop(self):
        while True:
            c, _ = self.srv.accept()
            threading.Thread(target=self._serve, args=(c,), daemon=True).start()

    def _serve(self, c):
        try:
            head = b""
            while b"\r\n\r\n" not in head and len(head) < 65536:
                d = c.recv(4096)
                if not d:
                    return
                head += d
            line = head.split(b"\r\n", 1)[0].decode("latin-1")
            parts = line.split()
            if len(parts) < 3:
                return self._deny(c, line, "bad request")
            method, target = parts[0], parts[1]
            if method == "CONNECT":
                host, _, port = target.rpartition(":")
                port = int(port or 443)
                rest = head.split(b"\r\n\r\n", 1)[1]
            else:
                if not target.startswith("http://"):
                    return self._deny(c, line, "not absolute-form")
                hp = target[7:].split("/", 1)[0]
                host, _, port = hp.partition(":")
                port = int(port or 80)
                path = "/" + target[7:].split("/", 1)[1] if "/" in target[7:] else "/"
                rest = head.replace(target.encode(), path.encode(), 1)
            host = host.strip("[]")
            if not host_allowed(host, self.allow):
                return self._deny(c, line, "host not in allow-list", host=host)
            try:
                ip = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)[0][4][0]
            except OSError:
                return self._deny(c, line, "dns failure", host=host)
            if not ip_public(ip):
                return self._deny(c, line, "non-public address", host=host, ip=ip)
            u = socket.create_connection((ip, port), timeout=30)
            self._log(verdict="allow", host=host, ip=ip, port=port, method=method)
            if method == "CONNECT":
                c.sendall(b"HTTP/1.1 200 Connection established\r\n\r\n")
            if rest:
                u.sendall(rest)
                self.bytes_out += len(rest)
            t = threading.Thread(target=self._pump, args=(c, u, "out"), daemon=True)
            t.start()
            self._pump(u, c, "in")
        except Exception as e:  # noqa: BLE001 - a proxy must never die on one client
            self._log(verdict="error", err=repr(e)[:200])
        finally:
            try:
                c.close()
            except OSError:
                pass

    def _pump(self, a, b, direction):
        try:
            while True:
                d = a.recv(65536)
                if not d:
                    break
                with self._lock:
                    if direction == "out":
                        self.bytes_out += len(d)
                    else:
                        self.bytes_in += len(d)
                    over = self.bytes_out + self.bytes_in > self.max_bytes
                if over:
                    self._log(verdict="budget", direction=direction)
                    break
                b.sendall(d)
        except OSError:
            pass
        finally:
            for x in (a, b):
                try:
                    x.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

    def _deny(self, c, line, why, **kw):
        self._log(verdict="deny", why=why, line=line[:200], **kw)
        try:
            c.sendall(b"HTTP/1.1 403 Forbidden\r\nContent-Type: text/plain\r\nContent-Length: %d\r\n\r\n%s"
                      % (len(why) + 1, (why + "\n").encode()))
        finally:
            c.close()
