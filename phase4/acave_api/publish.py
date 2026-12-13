"""Publishing: if a picture is signed, it is published, with a members-only tier for restricted pictures.

AstroCave keeps only a small queue; everything public-facing is the publishing companion's, a separate program on
the user's own computer (never part of this release, never on a rig):

  1. Gallery: "Approve & sign for release" with a tier: public (a web-size copy goes public), members (the full
     picture for members only, each buyer's copy marked) or private (signed, kept, not published).
  2. The user confirms on the Sign for release page: the picture is signed, and that is the yes. A public or members
     picture joins this queue; a private one is only recorded.
  3. The publishing computer (paired with its own six-digit code, its key kept here as a hash) takes the next picture,
     fetches it, makes the copies, stages and publishes them, and reports where they went.
  4. The user can withdraw a picture: the companion takes it down and reports it removed.

The publishing computer's key opens only the calls in SCOPE (its queue, its pictures), never the mount, the roof,
plans, settings, installs or any other part of the rig. Nothing is handed out while a plan or a Sun watch runs, so a
night never shares the rig with publishing. Removing the computer ends its key at once.

The contract the companion is built against: docs/publish-contract.md.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
import threading
import time
from pathlib import Path, PurePosixPath
from typing import Callable

from .files import write_atomic

TIERS = ("public", "members", "private")
STATES = ("queued", "claimed", "staged", "published", "failed", "withdrawn", "removed", "private")
LIVE = ("claimed", "staged")          # being worked on by the computer
CODE_S, CODE_TRIES, ONLINE_S = 600, 5, 180
STALE_S = 3 * 3600                    # a claim with no word for this long goes back to the queue
# what a publishing computer's key opens (method, path pattern); everything else needs the rig's own password
SCOPE = (
    ("POST", r"/api/publish/(claim|heartbeat)"),
    ("POST", r"/api/publish/items/[0-9a-f]{12}/progress"),
    ("GET", r"/api/publish/items/[0-9a-f]{12}/(file|sidecar)"),
)


def _hash(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def _utc(t: float | None = None) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))


def allowed(method: str, path: str) -> bool:
    return any(method == m and re.fullmatch(p, path) for m, p in SCOPE)


class Publishing:
    def __init__(self, state_dir: Path, clock: Callable[[], float] = time.time,
                 busy: Callable[[], str] = lambda: "", record: Callable[[str], None] = lambda s: None) -> None:
        self.path = Path(state_dir) / "publish.json"
        self.clock, self.busy, self.record = clock, busy, record
        self.lock = threading.Lock()
        self._code: dict | None = None
        self.items: list[dict] = []
        self.computers: list[dict] = []
        try:
            d = json.loads(self.path.read_text())
            self.items, self.computers = list(d.get("items") or []), list(d.get("computers") or [])
        except FileNotFoundError:
            pass
        except (OSError, ValueError, AttributeError):
            self.path.replace(self.path.with_name(f"publish.bad-{int(time.time())}.json"))

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(self.path, json.dumps({"items": self.items, "computers": self.computers}, indent=1))
        try:
            self.path.chmod(0o600)
        except OSError:
            pass

    def _get(self, pid: str) -> dict:
        for it in self.items:
            if it["id"] == pid:
                return it
        raise KeyError(pid)

    def _requeue_stale(self) -> None:
        now = self.clock()
        for it in self.items:
            if it["state"] in LIVE and now - it.get("heard", 0) > STALE_S:
                it.update(state="queued", worker="", token="")
                it["log"].append(f"{_utc(now)} no word from the publishing computer for 3 h: back in the queue")

    # ------------------------------------------------------------------ the page and the signing step
    def status(self) -> dict:
        now = self.clock()
        with self.lock:
            self._requeue_stale()
            pairing = {"until_s": int(self._code["until"] - now)} if self._code and now < self._code["until"] else None
            items = [{k: v for k, v in it.items() if k != "token"} for it in reversed(self.items)]
            comps = [{**{k: v for k, v in c.items() if k != "key_sha256"},
                      "online": bool(c.get("heard")) and now - c["heard"] < ONLINE_S} for c in self.computers]
            return {"items": items, "computers": comps, "pairing": pairing, "tiers": list(TIERS)}

    def add(self, path: str, tier: str, serial: str = "", files: list | None = None, sign_id: str = "",
            who: str = "") -> dict:
        """A picture the user signed: queued for the publishing computer (public / members) or kept as private."""
        if tier not in TIERS:
            raise ValueError(f"tier must be one of {', '.join(TIERS)}")
        p = PurePosixPath(str(path or ""))
        if not p.parts or p.parts[0] != "Objects" or ".." in p.parts:
            raise ValueError("only a signed picture from Objects/<object>/ is published")
        with self.lock:
            for it in self.items:   # signed again: the same entry, not a second post
                if it["path"] == str(p) and it["state"] not in ("withdrawn", "removed", "failed"):
                    return {k: v for k, v in it.items() if k != "token"}
            now = self.clock()
            it = {"id": secrets.token_hex(6), "path": str(p), "object": p.parts[1] if len(p.parts) > 1 else "",
                  "tier": tier, "serial": serial, "files": [str(f) for f in (files or [])][:20], "sign_id": sign_id,
                  "state": "private" if tier == "private" else "queued", "created": _utc(now), "who": who,
                  "worker": "", "token": "", "heard": 0.0, "links": [], "note": "", "log": []}
            it["log"].append(f"{_utc(now)} signed {serial or ''}: {'kept private' if tier == 'private' else tier + ', queued'}")
            self.items.append(it)
            del self.items[:-500]
            self._save()
        self.record(f"publish: {p.name} signed {serial} -> {tier}")
        return {k: v for k, v in it.items() if k != "token"}

    def set_signed(self, path: str, signed: str) -> list[dict]:
        """The signed release copy (with its drawn signature line and star marks) is what goes out, not
        the picture it was made from. Every live entry of that picture serves it from now on; one already published
        is marked so its computer swaps the web copy."""
        out = []
        with self.lock:
            now = self.clock()
            for it in self.items:
                if it["path"] == str(path) and it["state"] not in ("withdrawn", "removed", "failed"):
                    if it.get("file") == signed:
                        continue
                    it["file"] = signed
                    if it["state"] == "published":   # out already without it: queued again so the copy is swapped
                        it.update(state="queued", refresh=True, token="")
                    it["log"].append(f"{_utc(now)} signed copy attached: {PurePosixPath(signed).name}"
                                     + (" (queued again: swap the web copy)" if it.get("refresh") else ""))
                    out.append({k: v for k, v in it.items() if k != "token"})
            if out:
                self._save()
        for it in out:
            self.record(f"publish: {it['path']} now goes out as its signed copy")
        return out

    def withdraw(self, pid: str) -> dict:
        """The user takes a picture back: not handed out any more; if it is out, the computer takes it down."""
        with self.lock:
            it = self._get(pid)
            if it["state"] in ("withdrawn", "removed"):
                raise ValueError(f"already {it['state']}")
            was = it["state"]
            it["state"] = "withdrawn"
            it["log"].append(f"{_utc(self.clock())} withdrawn from the page (was {was})")
            it["takedown"] = was in ("staged", "published", "claimed")
            self._save()
        self.record(f"publish: {it['path']} withdrawn (was {was})")
        return {k: v for k, v in it.items() if k != "token"}

    def start_pairing(self) -> dict:
        code = f"{secrets.randbelow(10**6):06d}"
        with self.lock:
            self._code = {"hash": _hash(code), "until": self.clock() + CODE_S, "tries": 0}
        return {"code": code, "until_s": CODE_S}

    def stop_pairing(self) -> None:
        with self.lock:
            self._code = None

    def remove_computer(self, cid: str) -> None:
        with self.lock:
            before = len(self.computers)
            self.computers = [c for c in self.computers if c["id"] != cid]
            if len(self.computers) == before:
                raise KeyError(cid)
            for it in self.items:   # its claims go back to the queue
                if it["state"] in LIVE and it.get("worker_id") == cid:
                    it.update(state="queued", worker="", token="")
            self._save()

    # ------------------------------------------------------------------ the publishing computer
    def pair(self, code: str, d: dict) -> dict:
        now = self.clock()
        with self.lock:
            c = self._code
            if not c or now >= c["until"]:
                self._code = None
                raise ValueError("no pairing code is open: on the rig's page, Processing → Publishing → Add a publishing computer")
            if not hmac.compare_digest(_hash(str(code or "").strip()), c["hash"]):
                c["tries"] += 1
                if c["tries"] >= CODE_TRIES:
                    self._code = None
                    raise ValueError("wrong code too many times: make a new one on the rig's page")
                raise ValueError("wrong code")
            self._code = None
            key = secrets.token_urlsafe(32)
            comp = {"id": secrets.token_hex(5), "name": re.sub(r"[^\w .()'-]", "", str(d.get("name") or ""))[:40]
                    or "publishing computer", "key_sha256": _hash(key), "paired": now, "heard": now,
                    "version": str(d.get("version") or "")[:20], "note": ""}
            self.computers.append(comp)
            self._save()
        self.record(f"publish: computer {comp['name']} paired")
        return {"id": comp["id"], "key": key, "name": comp["name"]}

    def who(self, key: str) -> dict | None:
        if not key:
            return None
        h = _hash(key)
        with self.lock:
            return next((c for c in self.computers if hmac.compare_digest(h, c["key_sha256"])), None)

    def heartbeat(self, comp: dict, d: dict) -> dict:
        with self.lock:
            comp["heard"] = self.clock()
            comp["version"] = str(d.get("version") or comp.get("version") or "")[:20]
            comp["note"] = str(d.get("note") or "")[:200]
        return {"name": comp["name"], "busy": self.busy()}

    def claim(self, comp: dict) -> dict:
        """The next picture to publish, and any the user withdrew that are out and must be taken down. Nothing while
        the rig is busy with a night or the Sun."""
        why = self.busy()
        with self.lock:
            self._requeue_stale()
            comp["heard"] = self.clock()
            takedowns = [{"id": it["id"], "path": it["path"], "links": it["links"]} for it in self.items
                         if it["state"] == "withdrawn" and it.get("takedown") and it.get("worker_id") == comp["id"]]
            if why:
                return {"item": None, "takedown": takedowns, "note": f"the rig is busy ({why}): later"}
            for it in self.items:
                if it["state"] == "queued":
                    now = self.clock()
                    it.update(state="claimed", worker=comp["name"], worker_id=comp["id"], heard=now,
                              token=secrets.token_hex(8))
                    it["log"].append(f"{_utc(now)} taken by {comp['name']}")
                    self._save()
                    return {"item": dict(it), "takedown": takedowns}
            return {"item": None, "takedown": takedowns}

    def progress(self, comp: dict, pid: str, d: dict) -> dict:
        """{token, state: staged | published | failed | removed, note?, links?}: what the computer did."""
        st = str(d.get("state") or "")
        if st not in ("staged", "published", "failed", "removed"):
            raise ValueError("state: staged, published, failed or removed")
        with self.lock:
            it = self._get(pid)
            if it.get("worker_id") != comp["id"]:
                raise PermissionError("not this computer's picture")
            if st == "removed":
                if it["state"] != "withdrawn":
                    raise ValueError("only a withdrawn picture is taken down")
                it["takedown"] = False
            else:
                if it["state"] not in LIVE and not (it["state"] == "published" and st == "published"):
                    raise ValueError(f"the picture is {it['state']}: stop working on it")
                if not hmac.compare_digest(str(d.get("token") or ""), it.get("token") or ""):
                    raise PermissionError("the picture was given back to the queue: stop working on it")
            now = self.clock()
            it["state"], it["heard"] = st, now
            if d.get("links"):
                it["links"] = [str(x)[:300] for x in d["links"]][:20]
            if st == "published":
                it.pop("refresh", None)
            it["note"] = str(d.get("note") or "")[:500]
            it["log"].append(f"{_utc(now)} {st}" + (f": {it['note']}" if it["note"] else ""))
            del it["log"][:-50]
            self._save()
        self.record(f"publish: {it['path']} {st}" + (f" ({', '.join(it['links'][:3])})" if it["links"] else ""))
        return {k: v for k, v in it.items() if k != "token"}

    def file_of(self, comp: dict, pid: str) -> str:
        """The gallery path a computer may fetch: only a picture it holds (or must take down)."""
        with self.lock:
            it = self._get(pid)
            if it.get("worker_id") != comp["id"] or it["state"] not in LIVE + ("published",):
                raise PermissionError("not a picture this computer is publishing")
            return it.get("file") or it["path"]   # the signed copy once the rig has it
