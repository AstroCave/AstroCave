"""The rig's own name: each rig has an alias, shown in the app too.

A short name ("pier1") and the observatory's domain ("home.arpa"), set on the page (Settings): the page shows it
in its header and tab title, and the HTTPS certificate covers it. The names go into ``tls-names`` in the state
folder, one per line; acave-tls (root) reads that file, accepts only plain host names, and re-issues the certificate
(acave-tls-names.path watches the file, then restarts the page so it serves the new certificate).

The name itself resolves through the observatory's DNS (a host override on the router: pier1.home.arpa -> the rig), on
the observatory network and, with a VPN's split DNS sending the domain to that router, from anywhere.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .files import write_atomic

LABEL = re.compile(r"^[a-z0-9]([a-z0-9-]{0,30}[a-z0-9])?$")
DOMAIN = re.compile(r"^(?=.{1,100}$)([a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?\.)*[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?$")


class RigName:
    def __init__(self, state_dir: Path) -> None:
        self.file = Path(state_dir) / "rig-name.json"
        self.names_file = Path(state_dir) / "tls-names"

    def get(self) -> dict:
        try:
            d = json.loads(self.file.read_text())
        except (OSError, ValueError):
            d = {}
        alias, domain = str(d.get("alias") or ""), str(d.get("domain") or "")
        return {"alias": alias, "domain": domain, "names": self.names(alias, domain)}

    @staticmethod
    def names(alias: str, domain: str) -> list[str]:
        if not alias:
            return []
        return [alias] + ([f"{alias}.{domain}"] if domain else [])

    def set(self, alias: str, domain: str = "") -> dict:
        """``alias``: letters, digits and hyphens (empty: no name); ``domain``: e.g. home.arpa (may be empty)."""
        alias, domain = (alias or "").strip().lower(), (domain or "").strip().lower().strip(".")
        if alias and not LABEL.match(alias):
            raise ValueError("a rig name is 1-32 letters, digits or hyphens (not at either end), e.g. pier1")
        if domain and not DOMAIN.match(domain):
            raise ValueError("the domain is a host domain such as home.arpa")
        if domain and not alias:
            raise ValueError("give the rig a name to go with the domain")
        write_atomic(self.file, json.dumps({"alias": alias, "domain": domain}) + "\n")
        old = self.names_file.read_text() if self.names_file.is_file() else ""
        new = "".join(n + "\n" for n in self.names(alias, domain))
        if new != old:   # only a real change re-issues the certificate (and restarts the page)
            write_atomic(self.names_file, new)
        return self.get()
