"""Writing state files safely."""

from __future__ import annotations

import contextlib
import os
import tempfile
from pathlib import Path


def write_atomic(path: Path | str, text: str) -> None:
    """Replace ``path`` with ``text`` all at once (a reader sees the old file or the new one, never half).

    Each write has a temporary file of its own: two threads saving at the same moment (a worker and a Stop
    button, an old service still stopping) must not share one, or one of them finds it gone.
    """
    path = Path(path)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def merged_settings(cls, current, changes: dict):
    """A settings record with ``changes`` applied, every changed value checked against the field's declared type
    (without it, a word saved into on/off and number settings of flip, guide video, live stack and park care
    crashed autofocus and rotator). Numbers may come as numeric text; unknown names are refused."""
    import dataclasses  # noqa: PLC0415
    import types  # noqa: PLC0415
    import typing  # noqa: PLC0415
    from acave_devices.errors import ConfigError  # noqa: PLC0415

    hints = typing.get_type_hints(cls)
    known = {f.name for f in dataclasses.fields(cls)}
    unknown = sorted(set(changes) - known)
    if unknown:
        raise ConfigError(f"unknown setting(s): {', '.join(unknown)}")

    def fit(name: str, value, t):
        origin, args = typing.get_origin(t), typing.get_args(t)
        if origin in (typing.Union, types.UnionType):
            if value is None and type(None) in args:
                return None
            for a in (a for a in args if a is not type(None)):
                try:
                    return fit(name, value, a)
                except ConfigError:
                    continue
            raise ConfigError(f"{name}: {value!r} is not a valid value")
        base = origin or t
        if base is bool:
            if isinstance(value, bool):
                return value
            raise ConfigError(f"{name}: true or false, not {value!r}")
        if base in (int, float):
            if isinstance(value, bool):
                raise ConfigError(f"{name}: a number, not {value!r}")
            try:
                n = float(value) if isinstance(value, (int, float, str)) else None
            except ValueError:
                n = None
            if n is None or n != n or n in (float("inf"), float("-inf")):
                raise ConfigError(f"{name}: a number, not {value!r}")
            if base is int:
                if n != int(n):
                    raise ConfigError(f"{name}: a whole number, not {value!r}")
                return int(n)
            return n
        if base is str:
            if isinstance(value, str):
                return value
            raise ConfigError(f"{name}: text, not {value!r}")
        if base in (list, tuple):
            if not isinstance(value, (list, tuple)):
                raise ConfigError(f"{name}: a list, not {value!r}")
            return [fit(name, v, args[0]) for v in value] if args and args[0] is not typing.Any else list(value)
        if base is dict:
            if not isinstance(value, dict):
                raise ConfigError(f"{name}: a set of values, not {value!r}")
            return value
        return value

    out = dataclasses.asdict(current)
    for k, v in changes.items():
        out[k] = fit(k, v, hints[k])
    return cls(**out)
