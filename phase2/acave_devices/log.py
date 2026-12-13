"""Structured logging: key=value text, or JSON lines with --log-json."""

from __future__ import annotations

import json
import logging
import sys
import time
from typing import Any

_RESERVED = set(vars(logging.LogRecord("", 0, "", 0, "", (), None))) | {"message", "asctime"}


def _fields(rec: logging.LogRecord) -> dict[str, Any]:
    return {k: v for k, v in vars(rec).items() if k not in _RESERVED and not k.startswith("_")}


class _Json(logging.Formatter):
    def format(self, rec: logging.LogRecord) -> str:
        return json.dumps({"ts": round(rec.created, 3), "level": rec.levelname.lower(), "event": rec.getMessage(),
                           **_fields(rec)}, default=str)


class _Text(logging.Formatter):
    def format(self, rec: logging.LogRecord) -> str:
        extra = " ".join(f"{k}={v}" for k, v in _fields(rec).items())
        ts = time.strftime("%H:%M:%S", time.localtime(rec.created))
        return f"{ts} {rec.levelname:<5} {rec.getMessage()}" + (f"  {extra}" if extra else "")


def setup(verbose: int = 0, json_lines: bool = False) -> None:
    h = logging.StreamHandler(sys.stderr)
    h.setFormatter(_Json() if json_lines else _Text())
    root = logging.getLogger()
    root.handlers[:] = [h]
    root.setLevel(logging.DEBUG if verbose else logging.INFO)


def event(logger: logging.Logger, name: str, level: int = logging.INFO, **fields: Any) -> None:
    logger.log(level, name, extra={(f"{k}_" if k in _RESERVED else k): v for k, v in fields.items()})
