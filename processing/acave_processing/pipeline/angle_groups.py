"""Keep one camera angle per mosaic panel.

IC 1805 panel 1-1 got 24 frames a quarter turn from its 31 earlier ones: the panel's stack had uneven depth across
it, and the mosaic a veil and a stripe where the two coverages met. AstroCave writes the camera angle of each light
frame's centring solve into its header (CAMANGLE, from 0.13.264). Here a panel whose frames hold angles more than
ANGLE_TOL_DEG apart keeps only its largest group; a frame turned 180 deg (a meridian flip) covers the same sky.
Frames without CAMANGLE (older, or from other software) cannot be told apart and are kept, with a note.
"""
from __future__ import annotations

ANGLE_TOL_DEG = 10.0


def angle_diff(a: float, b: float) -> float:
    return abs((a - b + 90.0) % 180.0 - 90.0)


def group(angles: list[float | None], tol: float = ANGLE_TOL_DEG) -> list[list[int]]:
    """Indices of frames that share an angle (within ``tol``), largest group first; frames with no angle last,
    in a group of their own."""
    groups: list[tuple[float, list[int]]] = []
    unknown: list[int] = []
    for i, a in enumerate(angles):
        if a is None:
            unknown.append(i)
            continue
        for g in groups:
            if angle_diff(a, g[0]) <= tol:
                g[1].append(i)
                break
        else:
            groups.append((a, [i]))
    out = sorted((g[1] for g in groups), key=len, reverse=True)
    return out + ([unknown] if unknown else [])


def one_angle(lights: list[str], read_angle) -> tuple[list[str], str]:
    """(the lights to stack, a note: "" when nothing was left out). ``read_angle(path)`` -> CAMANGLE or None."""
    angles = []
    for p in lights:
        try:
            v = read_angle(p)
            angles.append(float(v) if v is not None else None)
        except Exception:  # noqa: BLE001 - an unreadable header: angle unknown
            angles.append(None)
    known = [g for g in group(angles) if angles[g[0]] is not None]
    unknown = [i for i, a in enumerate(angles) if a is None]
    if len(known) <= 1:
        if known and unknown:
            return lights, (f"{len(unknown)} of {len(lights)} frames have no camera angle in their headers (older "
                            "frames): if they were shot at another angle the panel's depth will be uneven")
        return lights, ""
    keep = known[0]
    left = [i for g in known[1:] for i in g]
    note = (f"frames at {len(known)} camera angles ("
            + ", ".join(f"{len(g)} at {angles[g[0]]:.0f} deg" for g in known)
            + f"): stacking the {len(keep)} at {angles[keep[0]]:.0f} deg, leaving out {len(left)}")
    if unknown:
        note += f"; {len(unknown)} frames without an angle kept"
        keep = keep + unknown
    return [lights[i] for i in sorted(keep)], note
