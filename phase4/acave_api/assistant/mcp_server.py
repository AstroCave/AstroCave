"""AstroCave's tools for an AI command-line tool (Claude Code), as a minimal MCP server over stdio.

Claude Code starts this with ``python3 mcp_server.py`` (no AstroCave imports: it runs from an empty folder). It
offers exactly the assistant's tools (read the rig, request an action) and hands every call back to AstroCave over
loopback, where the assistant's core runs it with all its checks: the read list, the cards, the user's words, the
plan check, the audit. Nothing is decided here.

Environment: ACAVE_TOOL_URL (AstroCave's /api/assistant/tool), ACAVE_TOOL_TOKEN (in memory in AstroCave, good for
that one path only), ACAVE_TOOL_SPECS (a JSON file with the tool list).
"""

from __future__ import annotations

import json
import os
import sys
import threading
import urllib.error
import urllib.request

PROTOCOL = "2025-06-18"
_out = threading.Lock()


def send(msg: dict) -> None:
    with _out:
        sys.stdout.write(json.dumps(msg) + "\n")
        sys.stdout.flush()


def call_tool(name: str, args: dict) -> tuple[str, bool]:
    body = json.dumps({"name": name, "input": args}).encode()
    req = urllib.request.Request(os.environ["ACAVE_TOOL_URL"], data=body, method="POST",
                                 headers={"Authorization": "Bearer " + os.environ["ACAVE_TOOL_TOKEN"],
                                          "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=1200) as r:   # a card can wait 15 min for the user
            d = json.loads(r.read() or b"{}")
            return str(d.get("text", "")), bool(d.get("is_error"))
    except urllib.error.HTTPError as exc:
        return f"AstroCave refused the call (HTTP {exc.code})", True
    except (urllib.error.URLError, OSError, ValueError) as exc:
        return f"AstroCave could not be reached: {exc}", True


def handle(msg: dict, tools: list[dict]) -> None:
    mid, method = msg.get("id"), msg.get("method", "")
    if mid is None:
        return   # a notification (initialized, cancelled): nothing to answer
    if method == "initialize":
        want = (msg.get("params") or {}).get("protocolVersion") or PROTOCOL
        send({"jsonrpc": "2.0", "id": mid, "result": {
            "protocolVersion": want, "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": "astrocave", "version": "1"}}})
    elif method == "tools/list":
        send({"jsonrpc": "2.0", "id": mid, "result": {"tools": [
            {"name": t["name"], "description": t["description"], "inputSchema": t["input_schema"]} for t in tools]}})
    elif method == "tools/call":
        p = msg.get("params") or {}
        name = p.get("name", "")
        if name not in {t["name"] for t in tools}:
            send({"jsonrpc": "2.0", "id": mid, "result": {
                "content": [{"type": "text", "text": f"no such tool: {name}"}], "isError": True}})
            return

        def run() -> None:
            text, err = call_tool(name, p.get("arguments") or {})
            send({"jsonrpc": "2.0", "id": mid, "result": {"content": [{"type": "text", "text": text}],
                                                            "isError": err}})
        threading.Thread(target=run, daemon=True).start()   # a waiting card must not block pings
    elif method == "ping":
        send({"jsonrpc": "2.0", "id": mid, "result": {}})
    else:
        send({"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"not supported: {method}"}})


def main() -> None:
    with open(os.environ["ACAVE_TOOL_SPECS"]) as f:
        tools = json.load(f)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        handle(msg, tools)


if __name__ == "__main__":
    main()
