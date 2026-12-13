"""The rigs on the local network: each AstroCave rig announces itself as _astrocave._tcp (since 0.13.240).
macOS asks Bonjour (dns-sd), Linux asks avahi (avahi-browse). Nothing found: the user types the rig's name once."""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import time


def rigs(wait_s: float = 4.0) -> list[dict]:
    """[{"name": "AstroCave on astrocave", "url": "http://astrocave.local:8080"}], best effort."""
    if sys.platform == "darwin" and shutil.which("dns-sd"):
        return _dns_sd(wait_s)
    if shutil.which("avahi-browse"):
        return _avahi(wait_s)
    return []


def _avahi(wait_s: float) -> list[dict]:
    try:
        out = subprocess.run(["avahi-browse", "-rpt", "_astrocave._tcp"], capture_output=True, text=True,
                             timeout=wait_s + 6).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    found = {}
    for line in out.splitlines():
        f = line.split(";")
        if len(f) >= 9 and f[0] == "=" and f[2] == "IPv4":   # =;iface;IPv4;name;type;domain;host;address;port;txt
            name = f[3].replace("\\032", " ")
            found[name] = {"name": name, "url": f"http://{f[6]}:{f[8]}"}
    return list(found.values())


def _dns_sd(wait_s: float) -> list[dict]:
    names = []
    p = subprocess.Popen(["dns-sd", "-B", "_astrocave._tcp", "local."], stdout=subprocess.PIPE, text=True)
    time.sleep(wait_s); p.terminate()
    for line in (p.communicate(timeout=5)[0] or "").splitlines():
        m = re.search(r"\sAdd\s+\d+\s+\d+\s+local\.\s+_astrocave\._tcp\.\s+(.+)$", line)
        if m:
            names.append(m.group(1).strip())
    out = []
    for name in dict.fromkeys(names):
        r = subprocess.Popen(["dns-sd", "-L", name, "_astrocave._tcp", "local."], stdout=subprocess.PIPE, text=True)
        time.sleep(2); r.terminate()
        m = re.search(r"can be reached at ([^:\s]+)\.?:(\d+)", r.communicate(timeout=5)[0] or "")
        if m:
            out.append({"name": name, "url": f"http://{m.group(1).rstrip('.')}:{m.group(2)}"})
    return out
