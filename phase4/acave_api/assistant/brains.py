"""The AI behind the assistant: one backend per provider (Claude, or whichever AI backend the user sets).
A backend only talks to its AI. The rules, the tools, the cards
and every limit live in AstroCave (core.py, rules.py, actions.py) and are the same whichever backend runs.

Claude goes through Anthropic's official Python SDK. The rigs install Python packages from Debian only, so the SDK
ships inside the release as wheels for each rig type (data/vendor/anthropic/<arch>-<python>/) and is unpacked into
the rig's state folder the first time it is needed.
"""

from __future__ import annotations

import json
import logging
import platform
import sys
import threading
import uuid
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

log = logging.getLogger(__name__)

VENDOR = Path(__file__).resolve().parent.parent / "data" / "vendor" / "anthropic"
_vendor_lock = threading.Lock()

# per million tokens: input, output, cache read, cache write (5 min) - Anthropic's price list
CLAUDE_MODELS = {
    "claude-opus-5-5": ("Claude Opus 5.5", 4.00, 20.00, 0.20, 5.00),
    "claude-sonnet-5-5": ("Claude Sonnet 5.5", 2.00, 10.00, 0.10, 2.50),
    "claude-haiku-5-5": ("Claude Haiku 5.5", 0.10, 0.50, 0.01, 0.125),
}
BACKENDS = {"claude-account": "Claude: your Claude account (web sign-in)",
            "claude": "Claude: API key (pay per message)",
            "local": "Local model on your network (Ollama, LM Studio, llama.cpp: free)"}


def provider_name(backend: str) -> str:
    """Wording stays generic, not tied to a vendor: the name of
    the AI service the user picked, for messages about that service; everything else says "the AI"."""
    label = BACKENDS.get(backend, "")
    return label.split(":", 1)[0] if ":" in label else ("the local model" if backend == "local" else "the AI")


@dataclass
class Reply:
    content: list[dict]           # the AI's turn, kept as it came (sent back unchanged next time)
    stop: str                     # "end" | "tools" | "pause" | "refused" | "limit"
    texts: list[str] = field(default_factory=list)
    tool_calls: list[dict] = field(default_factory=list)   # {"id", "name", "input"}
    cost_usd: float = 0.0
    model: str = ""
    note: str = ""


class Brain(Protocol):
    def turn(self, system: str, tools: list[dict], messages: list[dict]) -> Reply: ...


class BrainError(Exception):
    """A problem talking to the AI, in words for the user."""


def ensure_vendor(state_dir: Path) -> None:
    """The SDK on the import path: installed already, or this rig's wheels unpacked once into the state folder."""
    try:
        import anthropic  # noqa: F401, PLC0415
        return
    except ImportError:
        pass
    tag = f"{platform.machine().lower()}-cp{sys.version_info.major}{sys.version_info.minor}"
    wheels = VENDOR / tag
    if not wheels.is_dir():
        raise BrainError(f"this AstroCave has no Claude library for this computer ({tag})")
    with _vendor_lock:
        stamp = "|".join(sorted(p.name for p in wheels.glob("*.whl")))
        site = state_dir / "vendor" / "anthropic" / tag
        mark = site / ".unpacked"
        if not (mark.is_file() and mark.read_text() == stamp):
            site.mkdir(parents=True, exist_ok=True)
            for w in sorted(wheels.glob("*.whl")):
                with zipfile.ZipFile(w) as z:
                    z.extractall(site)
            mark.write_text(stamp)
            log.info("assistant: Claude library unpacked into %s", site)
        if str(site) not in sys.path:
            sys.path.insert(0, str(site))


class ClaudeBrain:
    """Claude through the Messages API with tool use. Prompt caching keeps the rules and tools cheap to resend;
    server-side fallback lets a declined request be answered by another Claude model in the same call."""

    def __init__(self, key: str, model: str, effort: str, state_dir: Path) -> None:
        if model not in CLAUDE_MODELS:
            raise BrainError(f"unknown Claude model {model}")
        ensure_vendor(state_dir)
        import anthropic  # noqa: PLC0415
        self.anthropic = anthropic
        self.client = anthropic.Anthropic(api_key=key, timeout=180.0, max_retries=2)
        self.model, self.effort = model, effort

    def _tools(self, tools: list[dict]) -> list[dict]:
        # not "strict": the action's settings are optional per action; AstroCave checks every input itself
        return [dict(t) for t in tools]

    def turn(self, system: str, tools: list[dict], messages: list[dict]) -> Reply:
        a = self.anthropic
        try:
            r = self.client.beta.messages.create(
                model=self.model, max_tokens=16000,
                system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                tools=self._tools(tools), messages=messages,
                output_config={"effort": self.effort},
                betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            )
        except a.AuthenticationError as exc:
            raise BrainError("Claude refused the API key (check it in the assistant's settings)") from exc
        except a.PermissionDeniedError as exc:
            raise BrainError("the API key may not use this model") from exc
        except a.RateLimitError as exc:
            raise BrainError("Claude is busy or the account's limit was reached: try again in a minute") from exc
        except a.BadRequestError as exc:
            raise BrainError(f"Claude could not take the request: {exc.message}") from exc
        except a.APIStatusError as exc:
            raise BrainError(f"Claude answered with an error ({exc.status_code}): try again shortly") from exc
        except a.APIConnectionError as exc:
            raise BrainError("could not reach Claude: is this rig on the internet?") from exc
        content = r.to_dict()["content"]
        texts = [b["text"] for b in content if b.get("type") == "text" and b.get("text")]
        calls = [{"id": b["id"], "name": b["name"], "input": b.get("input") or {}}
                 for b in content if b.get("type") == "tool_use"]
        stop = {"end_turn": "end", "tool_use": "tools", "pause_turn": "pause", "refusal": "refused",
                "max_tokens": "limit"}.get(r.stop_reason or "", "end")
        note = ""
        if stop == "refused":
            sd = getattr(r, "stop_details", None)
            note = f"Claude declined ({getattr(sd, 'category', None) or 'no reason given'})"
        return Reply(content, stop, texts, calls, self._cost(r.usage, r.model), r.model, note)

    def _cost(self, u, model: str) -> float:
        name, pin, pout, pread, pwrite = CLAUDE_MODELS.get(model, CLAUDE_MODELS[self.model])
        g = lambda k: float(getattr(u, k, 0) or 0)   # noqa: E731
        return (g("input_tokens") * pin + g("output_tokens") * pout + g("cache_read_input_tokens") * pread
                + g("cache_creation_input_tokens") * pwrite) / 1e6


def private_url(url: str) -> bool:
    """A local model's address must be on the user's own network: nothing the assistant reads leaves it."""
    import ipaddress  # noqa: PLC0415
    from urllib.parse import urlparse  # noqa: PLC0415
    u = urlparse(url)
    if u.scheme not in ("http", "https") or not u.hostname:
        return False
    host = u.hostname.lower()
    try:
        ip = ipaddress.ip_address(host)
        return ip.is_private or ip.is_loopback
    except ValueError:
        return host == "localhost" or host.endswith((".local", ".lan", ".home", ".arpa", ".internal"))


class LocalBrain:
    """A model on the user's own network through the OpenAI-style chat API, so it works with any
    model, including the recommended local models. Ollama (http://<computer>:11434/v1), LM Studio and llama.cpp
    all speak it. The rules, tools, cards and every limit are AstroCave's, the same as for Claude; only the
    conversation's format is translated here (AstroCave keeps it in Claude's form). No key, no cost."""

    def __init__(self, url: str, model: str, timeout_s: float = 600.0) -> None:
        if not private_url(url):
            raise BrainError("the local model's address must be on your own network (e.g. http://10.x.x.x:11434/v1)")
        if not model:
            raise BrainError("name the local model (e.g. qwen3-coder-next or gpt-oss:120b)")
        self.url, self.model, self.timeout_s = url.rstrip("/"), model, timeout_s

    @staticmethod
    def to_openai(system: str, messages: list[dict]) -> list[dict]:
        out = [{"role": "system", "content": system}]
        for m in messages:
            c = m.get("content")
            if isinstance(c, str):
                out.append({"role": m["role"], "content": c})
                continue
            if m["role"] == "assistant":
                text = "\n".join(b.get("text", "") for b in c if b.get("type") == "text")
                calls = [{"id": b["id"], "type": "function",
                          "function": {"name": b["name"], "arguments": json.dumps(b.get("input") or {})}}
                         for b in c if b.get("type") == "tool_use"]
                msg = {"role": "assistant", "content": text or None}
                if calls:
                    msg["tool_calls"] = calls
                out.append(msg)
                continue
            texts = []
            for b in c:
                if b.get("type") == "tool_result":
                    body = b.get("content")
                    if isinstance(body, list):
                        body = "\n".join(x.get("text", "") for x in body if isinstance(x, dict))
                    out.append({"role": "tool", "tool_call_id": b["tool_use_id"],
                                "content": ("ERROR: " if b.get("is_error") else "") + str(body or "")})
                elif b.get("type") == "text":
                    texts.append(b.get("text", ""))
            if texts:
                out.append({"role": "user", "content": "\n".join(texts)})
        return out

    @staticmethod
    def from_openai(choice: dict) -> tuple[list[dict], str]:
        msg = choice.get("message") or {}
        content: list[dict] = []
        text = (msg.get("content") or "").strip()
        if text:
            content.append({"type": "text", "text": text})
        for i, tc in enumerate(msg.get("tool_calls") or []):
            fn = tc.get("function") or {}
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except ValueError:
                args = {"_unreadable": str(fn.get("arguments"))[:500]}
            content.append({"type": "tool_use", "id": tc.get("id") or f"local-{uuid.uuid4().hex[:12]}-{i}",
                            "name": fn.get("name", ""), "input": args if isinstance(args, dict) else {}})
        fin = choice.get("finish_reason") or ""
        stop = "tools" if any(b["type"] == "tool_use" for b in content) else \
            {"length": "limit", "content_filter": "refused"}.get(fin, "end")
        return content, stop

    def turn(self, system: str, tools: list[dict], messages: list[dict]) -> Reply:
        import urllib.error  # noqa: PLC0415
        import urllib.request  # noqa: PLC0415
        body = {"model": self.model, "messages": self.to_openai(system, messages), "stream": False,
                "tools": [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                                            "parameters": t["input_schema"]}} for t in tools]}
        req = urllib.request.Request(self.url + "/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
                data = json.loads(r.read())
        except urllib.error.HTTPError as exc:
            detail = exc.read()[:300].decode("utf-8", "replace")
            raise BrainError(f"the local model answered with an error ({exc.code}): {detail}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise BrainError(f"could not reach the local model at {self.url} (is the computer on and the "
                             f"model server running?): {exc}") from exc
        choices = data.get("choices") or []
        if not choices:
            raise BrainError("the local model sent no answer")
        content, stop = self.from_openai(choices[0])
        texts = [b["text"] for b in content if b["type"] == "text"]
        calls = [{"id": b["id"], "name": b["name"], "input": b["input"]} for b in content if b["type"] == "tool_use"]
        return Reply(content, stop, texts, calls, 0.0, f"local: {self.model}")


def make(backend: str, key: str, model: str, effort: str, state_dir: Path) -> Brain:
    """``key``: the API key for Claude; for a local model, its address (it has no key)."""
    if backend == "claude":
        return ClaudeBrain(key, model, effort, state_dir)
    if backend == "local":
        return LocalBrain(key, model)
    raise BrainError(f"no such AI backend: {backend}")
