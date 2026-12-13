"""The processing advisor's side on the rig.

The processing computer (the companion) looks at its own work and the NAS and sends a report here: proposals for
deeper multi-session pictures, findings (stalls, NAS saves, space, false failures) and the newest pictures with their
paths. The rig keeps the latest report, shows it to the assistant (/api/advisor: read-only, no secrets in it), and
records the user's decisions. A proposal runs only after the user approves it (the assistant's card or the page);
the companion asks for approved work and reports back. Nothing here deletes, moves a rig or changes a recipe.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Callable

KINDS = ("run_proposal", "retry_save")


class ProcessingAdvisor:
    def __init__(self, state_dir: Path, clock: Callable[[], float] = time.time) -> None:
        self._f = Path(state_dir) / "procadvisor.json"
        self._clock = clock
        self._lock = threading.Lock()
        self._d = {"report": None, "received": 0.0, "computer": "", "requests": []}
        if self._f.exists():
            try:
                self._d.update(json.loads(self._f.read_text()))
            except ValueError:
                pass

    def _save(self) -> None:
        tmp = self._f.with_name(self._f.name + ".part")
        tmp.write_text(json.dumps(self._d))
        tmp.replace(self._f)

    # ------------------------------------------------------------------ from the processing computer
    def receive(self, computer: str, report: dict) -> dict:
        if not isinstance(report, dict) or report.get("kind") != "astrocave-advisor-report":
            raise ValueError("not an advisor report")
        for p in report.get("proposals") or []:
            p.pop("lights", None)   # the computer keeps the file lists; the rig and the AI need the summary
        with self._lock:
            self._d.update(report=report, received=self._clock(), computer=computer)
            self._save()
        return {"ok": True, "waiting": self.waiting(computer)}

    def waiting(self, computer: str) -> list[dict]:
        return [r for r in self._d["requests"] if r["state"] == "approved"]

    def take(self, computer: str, rid: str) -> dict:
        with self._lock:
            r = self._get(rid)
            if r["state"] != "approved":
                raise ValueError(f"request {rid} is {r['state']}, not waiting")
            r.update(state="running", computer=computer, started=self._clock())
            self._save()
            return r

    def done(self, rid: str, ok: bool, result: dict | None = None) -> dict:
        with self._lock:
            r = self._get(rid)
            r.update(state="done" if ok else "failed", finished=self._clock(), result=result or {})
            self._save()
            return r

    # ------------------------------------------------------------------ the user (through the card or the page)
    def approve(self, kind: str, ref: str, by: str = "user", note: str = "") -> dict:
        """kind run_proposal: ref = a proposal id from the latest report; retry_save: ref = a work folder named in a
        finding. Refused for anything the report does not hold, and for a request already waiting."""
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {', '.join(KINDS)}")
        rep = self._d.get("report") or {}
        if kind == "run_proposal":
            match = [p for p in rep.get("proposals") or [] if p.get("id") == ref]
            if not match:
                raise ValueError(f"no proposal {ref!r} in the latest report (ask for a fresh report)")
            what = f"{match[0]['object']}: {match[0]['hours_total']} h {match[0]['family']} (+{match[0]['hours_add']} h)"
        else:
            match = [f for f in rep.get("findings") or [] if f.get("target") == ref
                     and f.get("kind") in ("save_stuck", "failed")]
            if not match:
                raise ValueError(f"no stuck or failed save of {ref!r} in the latest report")
            what = f"NAS save of {ref} again, on its own"
        with self._lock:
            if any(r["kind"] == kind and r["ref"] == ref and r["state"] in ("approved", "running")
                   for r in self._d["requests"]):
                raise ValueError("already approved and waiting or running")
            n = len(self._d["requests"]) + 1   # with the time: two approvals in one millisecond stay apart
            r = {"id": f"a{int(self._clock() * 1000):x}{n:04x}", "kind": kind, "ref": ref, "what": what, "by": by,
                 "note": note[:300], "state": "approved", "approved": self._clock()}
            self._d["requests"].append(r)
            self._d["requests"] = self._d["requests"][-200:]
            self._save()
            return r

    def cancel(self, rid: str) -> dict:
        with self._lock:
            r = self._get(rid)
            if r["state"] != "approved":
                raise ValueError(f"only a waiting request can be cancelled (this one is {r['state']})")
            r["state"] = "cancelled"
            self._save()
            return r

    def _get(self, rid: str) -> dict:
        for r in self._d["requests"]:
            if r["id"] == rid:
                return r
        raise KeyError(rid)

    def status(self) -> dict:
        rep = self._d.get("report")
        age = (self._clock() - self._d["received"]) / 60 if self._d["received"] else None
        return {"report": rep, "received_min_ago": round(age, 1) if age is not None else None,
                "computer": self._d["computer"], "requests": self._d["requests"][-30:],
                "note": ("no report yet: the processing computer sends one every 10 minutes while it runs"
                         if rep is None else "")}
