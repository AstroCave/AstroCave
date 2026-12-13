"""Report alerts: a notification and a link when a report is complete.

Every finished report (the Night report, the Sun log, a spectrum, and a report a processing-computer tool puts on the rig:
Moon logs, Predawn, the Sun log built there) sends one phone alert at the "report" level (always delivered while alerts are on),
with one summary line and a link that opens the report itself on the rig's page (ntfy's Click, a Telegram button).
A rebuilt report alerts again, marked "updated"; a report that could not be made says so ("report FAILED").

The link goes to ``<page>/#report=<path under the data folder>``; the page opens it in the Gallery's viewer. The page
address is the notifier's ``link_base`` when set (e.g. the rig's VPN name, for off-site), else the rig's own
address on its network. It is never put in the alert's text.
"""
from __future__ import annotations

import logging
import socket
import urllib.parse
from pathlib import Path
from typing import Callable

log = logging.getLogger(__name__)

KIND_TITLES = {"night": "Night report", "sun": "Sun log", "moon": "Moon log", "spectrum": "Spectrum report",
               "predawn": "Predawn report"}


def own_address() -> str:
    """The rig's address on its network (the one its default route leaves by); nothing is sent."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("192.0.2.1", 9))   # TEST-NET: no packet leaves, the kernel only picks the route
        return s.getsockname()[0]
    except OSError:
        return socket.gethostname()
    finally:
        s.close()


def kind_of(rel: str) -> str:
    """The report's kind from where it is: Sun/SunLogs -> sun, Moon/MoonLogs -> moon, Reports/<Kind> -> kind."""
    parts = Path(rel).parts
    if parts[:2] == ("Sun", "SunLogs"):
        return "sun"
    if parts[:2] == ("Moon", "MoonLogs"):
        return "moon"
    if len(parts) >= 2 and parts[0] == "Reports":
        k = parts[1].lower()
        return {"nights": "night", "spectra": "spectrum"}.get(k, k)
    return "report"


class ReportAlerts:
    def __init__(self, notifier, port: int = 8080, address: Callable[[], str] = own_address) -> None:
        self.notifier, self.port, self.address = notifier, port, address

    def link(self, rel: str) -> str:
        base = str(getattr(getattr(self.notifier, "settings", None), "link_base", "") or "").rstrip("/")
        if not base:
            base = f"http://{self.address()}:{self.port}"
        return f"{base}/#report={urllib.parse.quote(str(rel), safe='/')}"

    def done(self, kind: str, day: str, rel: str | None, summary: str = "", updated: bool = False,
             error: str = "") -> bool:
        """One alert for a finished (``rel``: its path under the data folder) or failed (``error``) report."""
        title = KIND_TITLES.get(kind, f"{kind.capitalize()} report" if kind else "Report")
        when = f" {day}" if day else ""
        try:
            if error or not rel:
                return bool(self.notifier.send(f"{title}{when} FAILED", (error or "no report was written")[:600],
                                               "bad"))
            text = (("Updated. " if updated else "") + (summary or "Ready.")).strip()
            return bool(self.notifier.send(f"{title}{when}" + (" (updated)" if updated else ""),
                                           f"{text} Tap to open it.", "report", link=self.link(rel)))
        except Exception as exc:  # noqa: BLE001 - an alert never fails a report
            log.warning("report alert (%s): %s", title, exc)
            return False
