"""The rig's notes and journal: what anyone or anything working this rig should know, and what happened.

It keeps the history in one place, so nothing is lost between the app, its chats and any AI tools, and it scales to
any number of users. So it lives on the rig, belongs to the rig
(not to any one chat, computer or AI), and is written and read by everyone working the rig:

* **Notes**: what to know about this rig (its gear and quirks, what is safe, what to avoid). Plain text the owner
  can read and edit; kept with a few earlier versions.
* **Journal**: dated entries, each with who wrote it (the owner, the assistant, a named chat or tool) and a kind
  (event, fix, plan, problem, note). Appended, never edited; one file per year; bounded.

The assistant reads the notes and the recent journal at the start of a chat (as information, after its fixed rules,
never as instructions) and writes its own actions here. Chats and tools outside the app write through the API with
the rig's password. No host imports: usable by any program that has the rig's state folder.
"""

from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path

NOTES_MAX = 20_000         # characters
NOTES_VERSIONS = 10
ENTRY_MAX = 2_000
AUTHOR_MAX = 40
KINDS = ("event", "fix", "plan", "problem", "note", "action", "approval")
# "approval" = the user's approval as recorded by a rig chat (pier1/pier2), with their
# words and when; the assistant sees the last 48 h of them in every briefing, not only the new ones
APPROVALS_H = 48
READ_MAX = 500
_AUTHOR = re.compile(r"^[\w .:()/@+-]{1,40}$")


def _utc(t: float | None = None) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t if t is not None else time.time()))


class RigJournal:
    def __init__(self, state_dir: Path, clock=time.time) -> None:
        self.dir = Path(state_dir) / "journal"
        self.clock = clock
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ notes
    @property
    def notes_path(self) -> Path:
        return self.dir / "notes.txt"

    def notes(self) -> dict:
        try:
            text = self.notes_path.read_text()
            when = _utc(self.notes_path.stat().st_mtime)
        except FileNotFoundError:
            text, when = "", ""
        return {"text": text, "updated_utc": when, "max": NOTES_MAX}

    def set_notes(self, text: str, author: str) -> dict:
        text = str(text or "").replace("\r\n", "\n")
        if len(text) > NOTES_MAX:
            raise ValueError(f"the notes are at most {NOTES_MAX} characters")
        author = self._author(author)
        with self._lock:
            self.dir.mkdir(parents=True, exist_ok=True)
            if self.notes_path.is_file():   # keep the last few versions
                old = self.dir / "notes-versions"
                old.mkdir(exist_ok=True)
                (old / f"notes-{time.strftime('%Y%m%dT%H%M%S', time.gmtime(self.clock()))}.txt").write_text(
                    self.notes_path.read_text())
                for p in sorted(old.glob("notes-*.txt"))[:-NOTES_VERSIONS]:
                    p.unlink(missing_ok=True)
            tmp = self.notes_path.with_suffix(".tmp")
            tmp.write_text(text)
            tmp.replace(self.notes_path)
        self.add(author, f"updated the rig notes ({len(text)} characters)", "note")
        return self.notes()

    def append_notes(self, line: str, author: str) -> dict:
        """One dated line added at the end of the rig notes (the assistant keeps the notes up to date,
        but never rewrites or removes what is there)."""
        line = " ".join(str(line or "").split())
        if not line:
            raise ValueError("a note needs some text")
        if len(line) > 500:
            raise ValueError("a note line is at most 500 characters")
        old = self.notes()["text"].rstrip("\n")
        day = time.strftime("%Y-%m-%d", time.localtime(self.clock()))
        return self.set_notes((old + "\n" if old else "") + f"- {day}: {line}\n", author)

    # ------------------------------------------------------------------ journal
    def _file(self, t: float) -> Path:
        return self.dir / f"journal-{time.strftime('%Y', time.gmtime(t))}.jsonl"

    @staticmethod
    def _author(author: str) -> str:
        a = str(author or "").strip()
        if not _AUTHOR.match(a):
            raise ValueError("an author is 1-40 letters, digits, spaces or . : ( ) / @ + -")
        return a

    def add(self, author: str, text: str, kind: str = "event") -> dict:
        text = str(text or "").strip()
        if not text:
            raise ValueError("an entry needs some text")
        if len(text) > ENTRY_MAX:
            raise ValueError(f"an entry is at most {ENTRY_MAX} characters")
        if kind not in KINDS:
            raise ValueError(f"kind: one of {', '.join(KINDS)}")
        now = self.clock()
        entry = {"utc": _utc(now), "author": self._author(author), "kind": kind, "text": text}
        with self._lock:
            self.dir.mkdir(parents=True, exist_ok=True)
            with open(self._file(now), "a") as f:
                f.write(json.dumps(entry) + "\n")
        hook = getattr(self, "on_add", None)   # the day record
        if hook:
            try:
                hook(entry)
            except Exception:  # noqa: BLE001
                pass
        return entry

    def entries(self, limit: int = 50, since: str = "", q: str = "", authors_not: tuple = ()) -> list[dict]:
        """Newest last. ``since``: only after this UTC time; ``q``: words that must all appear (any case)."""
        limit = max(1, min(int(limit), READ_MAX))
        words = [w.lower() for w in str(q or "").split() if w]
        out: list[dict] = []
        for path in sorted(self.dir.glob("journal-*.jsonl"), reverse=True):
            try:
                lines = path.read_text().splitlines()
            except OSError:
                continue
            for line in reversed(lines):
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                if since and e.get("utc", "") <= since:
                    return list(reversed(out))
                if e.get("author") in authors_not:
                    continue
                if words and not all(w in (e.get("text", "") + " " + e.get("author", "")).lower() for w in words):
                    continue
                out.append(e)
                if len(out) >= limit:
                    return list(reversed(out))
        return list(reversed(out))

    def briefing(self, since: str = "", limit: int = 40, authors_not: tuple = ()) -> str:
        """For an AI: the notes (a new chat) and the journal since ``since`` (the whole recent journal if empty)."""
        parts = []
        if not since:
            n = self.notes()["text"].strip()
            parts.append("Rig notes (written by the owner and the people and AIs who work this rig):\n"
                         + (n or "(none yet)"))
        es = self.entries(limit=limit, since=since, authors_not=authors_not)
        cutoff = _utc(self.clock() - APPROVALS_H * 3600)
        shown = {(e["utc"], e["text"]) for e in es}
        ap = [e for e in self.entries(limit=100, since=cutoff) if e.get("kind") == "approval"
              and (e["utc"], e["text"]) not in shown]
        if ap:
            parts.append("Standing approvals recorded by the rig's chats (last 48 h; the user's word, relayed):\n"
                         + "\n".join(f"- {e['utc'][:16].replace('T', ' ')}Z [{e['author']}] {e['text']}" for e in ap))
        if es:
            parts.append(("Journal since your last message" if since else "Recent journal") + " (oldest first):\n"
                         + "\n".join(f"- {e['utc'][:16].replace('T', ' ')}Z [{e['author']}, {e['kind']}] {e['text']}"
                                     for e in es))
        return "\n\n".join(parts)
