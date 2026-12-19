"""Multi-tenant API key authentication and per-tenant quota enforcement for GCPU HTTP servers.

Accepts either:
  - None / empty (auth disabled: local single-tenant mode on 127.0.0.1), or
  - Comma-separated keys (`key1,key2` or `tenantA:key1,tenantB:key2`), or
  - Path to a JSON file:
      {
        "sk-acme-123": {"tenant": "acme", "profiles": ["gpu-only"], "max_sessions": 16, "max_tasks": 8},
        "sk-beta-456": {"tenant": "beta", "profiles": ["gpu-only", "offline"], "max_sessions": 8, "max_tasks": 4}
      }
Uses constant-time hmac.compare_digest() for key checks and enforces strict tenant ownership.
"""
import hmac
import json
import os
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Principal:
    tenant: str
    profiles: tuple = ("gpu-only", "offline", "default", "attended")
    max_sessions: int = 32
    max_tasks: int = 16
    admin: bool = False


DEFAULT_LOCAL = Principal(tenant="local", admin=True)


class AuthRegistry:
    def __init__(self, spec=None):
        self.enabled = False
        self._entries = []  # list of (secret_str, Principal)
        if not spec:
            return
        if isinstance(spec, dict) or (isinstance(spec, str) and (os.path.isfile(spec) or spec.lstrip().startswith("{"))):
            if isinstance(spec, dict):
                raw = spec
            elif os.path.isfile(spec):
                raw = json.load(open(spec))
            else:
                raw = json.loads(spec)
            if not isinstance(raw, dict):
                raise ValueError("api-keys JSON must map secret -> {tenant, ...}")
            if "keys" in raw and isinstance(raw["keys"], list):
                items = [(str(c["key"]), c) for c in raw["keys"]]
            else:
                items = list(raw.items())
            for secret, cfg in items:
                if isinstance(cfg, str):
                    p = Principal(tenant=cfg)
                else:
                    p = Principal(
                        tenant=str(cfg.get("tenant", "tenant")),
                        profiles=tuple(cfg.get("profiles", ("gpu-only", "offline", "default", "attended"))),
                        max_sessions=int(cfg.get("max_sessions", 32)),
                        max_tasks=int(cfg.get("max_tasks", 16)),
                        admin=bool(cfg.get("admin", False)),
                    )
                self._entries.append((str(secret), p))
        else:
            for idx, item in enumerate(spec.split(",")):
                item = item.strip()
                if not item:
                    continue
                if ":" in item:
                    tenant, secret = item.split(":", 1)
                else:
                    tenant, secret = f"tenant{idx}", item
                self._entries.append((secret, Principal(tenant=tenant)))
        self.enabled = len(self._entries) > 0

    def authenticate(self, authorization_header, api_key_header=None):
        if not self.enabled:
            return DEFAULT_LOCAL
        token = None
        if authorization_header and authorization_header.lower().startswith("bearer "):
            token = authorization_header[7:].strip()
        elif api_key_header:
            token = api_key_header.strip()
        if not token:
            return None
        matched = None
        for secret, principal in self._entries:
            if hmac.compare_digest(token.encode("utf-8", "surrogateescape"), secret.encode("utf-8", "surrogateescape")):
                matched = principal
        return matched

    def check_owner(self, principal: Principal, owner_tenant: str) -> bool:
        if not self.enabled or principal.admin:
            return True
        return principal.tenant == owner_tenant
