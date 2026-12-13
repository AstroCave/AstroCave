"""The night replay video: the night's sky replayed as an annotated mp4.

From the day record (activity.py) a night becomes a short video, one picture for every ``step_s`` of the night:
  * left: the sky as a dome (north up, east left, as when looking up), the horizon line (trees, roof), the scope's
    pointing track so far and where it points now (from the one-a-minute "track" entries);
  * right: the latest frame made, with its name, filter, exposure and audit;
  * under it: the observatory cameras' latest sky pictures (Guardian), when there are any;
  * bottom: the time, the plan's step, focus, guiding error, sensor temperature, roof, weather, and captions for the
    alarms and actions of that moment.
The notes are drawn only on the video; frames and pictures are never marked. The site's coordinates are never shown.
No host imports: the app hands in the record, the thumbnails and the sky pictures.
"""

from __future__ import annotations

import math
import shutil
import subprocess
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

from PIL import Image, ImageDraw, ImageFont

W, H = 1280, 720
UNIT = "F"   # temperatures as the user's global choice (set by the app from the page's preference)
LABEL = {"mount": "mount", "focus": "focus", "roof": "roof", "sun": "Sun watch", "alarm": "alarm", "alert": "phone",
         "action": "", "note": "note"}
DOME_R = 250
DOME_C = (300, 318)
BG, INK, DIM, ACCENT, WARN = (10, 14, 20), (230, 235, 240), (140, 150, 165), (110, 190, 255), (255, 170, 80)


def _font(size: int):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf",
              "/Library/Fonts/Arial.ttf"):
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _dome_xy(alt: float, az: float) -> tuple[float, float]:
    """Alt/az to the dome picture: zenith in the middle, north up, east LEFT (looking up at the sky)."""
    r = DOME_R * (90.0 - max(-5.0, min(90.0, alt))) / 90.0
    a = math.radians(az)
    return DOME_C[0] - r * math.sin(a), DOME_C[1] - r * math.cos(a)


def _local(t: float) -> str:
    return datetime.fromtimestamp(t).strftime("%H:%M")


def _last(entries: list, t: float, kinds: tuple) -> dict | None:
    out = None
    for e in entries:
        if e.get("t", 0) > t:
            break
        if e.get("kind") in kinds:
            out = e
    return out


def frame(entries: list, t: float, title: str, horizon: list, thumb: Callable[[str], Image.Image | None],
          sky: Callable[[float], list], step_s: float) -> Image.Image:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    f_title, f_txt, f_small = _font(26), _font(18), _font(15)
    d.text((20, 10), title, fill=INK, font=f_title)
    d.text((W - 120, 12), _local(t), fill=ACCENT, font=f_title)
    # the dome
    cx, cy = DOME_C
    for alt in (0, 30, 60):
        r = DOME_R * (90 - alt) / 90
        d.ellipse((cx - r, cy - r, cx + r, cy + r), outline=(40, 50, 65))
    for lab, az in (("N", 0), ("E", 90), ("S", 180), ("W", 270)):
        x, y = _dome_xy(-4, az)
        d.text((x - 6, y - 10), lab, fill=DIM, font=f_txt)
    if horizon:
        pts = [_dome_xy(a, z) for z, a in sorted(horizon)]
        if len(pts) > 2:
            d.polygon(pts + [pts[0]], outline=(70, 110, 70))
    track = [e for e in entries if e.get("kind") == "track" and e.get("t", 0) <= t and (e.get("details") or {}).get("alt") is not None]
    path = [_dome_xy(e["details"]["alt"], e["details"]["az"]) for e in track if not e["details"].get("parked")]
    if len(path) > 1:
        d.line(path, fill=(80, 140, 200), width=2)
    if track:
        p = track[-1]["details"]
        x, y = _dome_xy(p["alt"], p["az"])
        d.ellipse((x - 7, y - 7, x + 7, y + 7), outline=WARN if p.get("parked") else ACCENT, width=3)
        d.text((cx - DOME_R, cy + DOME_R + 6),
               f"alt {p['alt']:.0f}°  az {p['az']:.0f}°  pier {str(p.get('pier') or '?').lower()}"
               + ("  (parked)" if p.get("parked") else ""), fill=INK, font=f_small)
    # the latest frame
    fe = _last(entries, t, ("file",))
    box = (700, 50, 1260, 360)
    d.rectangle(box, outline=(40, 50, 65))
    if fe:
        det = fe.get("details") or {}
        im = thumb(det.get("file", "")) if det.get("file") else None
        if im is not None:
            im = im.convert("RGB")
            im.thumbnail((box[2] - box[0] - 4, box[3] - box[1] - 40))
            img.paste(im, (box[0] + 2, box[1] + 2))
        h = det.get("header") or {}
        line = " · ".join(str(x) for x in (h.get("OBJECT") or det.get("target"), h.get("FILTER"),
                                           f"{h['EXPTIME']} s" if h.get("EXPTIME") else None,
                                           f"focus {h['FOCPOS']}" if h.get("FOCPOS") else None) if x)
        d.text((box[0] + 4, box[3] - 34), (line or fe.get("text", ""))[:70], fill=INK, font=f_small)
        au = det.get("audit")
        d.text((box[0] + 4, box[3] - 17), f"audit: {au if isinstance(au, str) else 'see record'}"[:70],
               fill=DIM if au == "ok" else WARN, font=f_small)
    else:
        d.text((box[0] + 10, box[1] + 10), "no frame yet", fill=DIM, font=f_txt)
    # the observatory cameras
    pics = sky(t) or []
    x0 = 700
    for p in pics[:2]:
        try:
            p = p.convert("RGB")
            p.thumbnail((276, 160))
            img.paste(p, (x0, 372))
            x0 += 284
        except Exception:  # noqa: BLE001 - a broken picture is left out
            continue
    # the strip
    y = H - 120
    d.rectangle((0, y - 6, W, H), fill=(16, 22, 30))
    plan = _last(entries, t, ("plan",))
    wx = _last(entries, t, ("weather",))
    roof = _last(entries, t, ("roof",))
    tr = track[-1]["details"] if track else {}
    bits = [f"plan: {plan['text'][:60]}" if plan else "plan: —",
            f"focus {tr.get('focus', '—')}", f"guiding {tr['rms']}\"" if tr.get("rms") is not None else "guiding —",
            (f"sensor {tr['ccd_c'] * 9 / 5 + 32:.0f} °F" if UNIT == "F" else f"sensor {tr['ccd_c']:.0f} °C")
            if isinstance(tr.get("ccd_c"), (int, float)) else "sensor —",
            f"roof {roof['text']}" if roof else "roof —"]
    d.text((20, y), "   ".join(bits), fill=INK, font=f_small)
    if wx:
        w = wx.get("details") or {}
        st = w.get("station") or {}
        d.text((20, y + 22), f"cloud {w.get('cloud_pct', '—')} %  (low {w.get('cloud_low', '—')} / mid {w.get('cloud_mid', '—')}"
               f" / high {w.get('cloud_high', '—')})   humidity {st.get('humidity', '—')} %", fill=DIM, font=f_small)
    caps = [e for e in entries if e.get("kind") in ("alarm", "alert", "action", "note", "mount", "focus", "roof", "sun")
            and t - step_s < e.get("t", 0) <= t][-3:]
    for i, e in enumerate(caps):
        col = WARN if e["kind"] in ("alarm", "alert") else ACCENT
        lab = LABEL.get(e["kind"], "")
        d.text((20, y + 46 + i * 20), f"{_local(e['t'])}  {lab + ': ' if lab else ''}{e['text'][:110]}  — {e.get('who', '')}"[:150],
               fill=col, font=f_small)
    return img


def render(entries: list, out: Path, title: str, horizon: list, thumb: Callable[[str], Image.Image | None],
           sky: Callable[[float], list], step_s: float = 120.0, fps: int = 8, progress=None) -> Path:
    """Write the MP4 (H.264, plays everywhere). Raises when there is nothing to show or ffmpeg is missing."""
    ts = [e["t"] for e in entries if e.get("t")]
    if not ts:
        raise ValueError("nothing recorded for that night")
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg is not installed on this computer")
    start, end = min(ts), max(ts)
    n = max(1, int((end - start) / step_s) + 1)
    work = Path(tempfile.mkdtemp(prefix="replay-"))
    try:
        for i in range(n):
            t = start + i * step_s
            frame(entries, t, title, horizon, thumb, sky, step_s).save(work / f"{i:05d}.png")
            if progress:
                progress(i + 1, n)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".part.mp4")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", str(work / "%05d.png"),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)],
                       check=True, timeout=1800)
        tmp.replace(out)
        return out
    finally:
        shutil.rmtree(work, ignore_errors=True)


class Replays:
    """One video at a time, in the background: {state, step, file} for the page."""

    def __init__(self, data_dir: Path, render_fn=render) -> None:
        self.dir = Path(data_dir) / "Replays"
        self.render_fn = render_fn
        self.job: dict = {"state": "idle"}

    def status(self) -> dict:
        vids = sorted(self.dir.glob("*.mp4"), reverse=True) if self.dir.exists() else []
        return {"job": dict(self.job), "videos": [{"file": f"Replays/{p.name}", "mb": round(p.stat().st_size / 1e6, 1)}
                                                  for p in vids[:60]]}

    def start(self, name: str, entries_fn, title: str, horizon: list, thumb, sky, step_s: float = 120.0) -> dict:
        import threading  # noqa: PLC0415
        if self.job.get("state") == "running":
            raise RuntimeError("a replay is being made: wait for it")
        out = self.dir / f"{name}.mp4"
        self.job = {"state": "running", "name": name, "step": "reading the record", "started": time.time()}

        def go() -> None:
            try:
                entries = entries_fn()
                self.job["step"] = f"{len(entries)} entries"

                def prog(i, n):
                    self.job["step"] = f"picture {i} of {n}"
                self.render_fn(entries, out, title, horizon, thumb, sky, step_s, progress=prog)
                self.job.update(state="done", step="done", file=f"Replays/{out.name}")
            except Exception as exc:  # noqa: BLE001 - shown on the page
                self.job.update(state="failed", step=str(exc)[:200])
        threading.Thread(target=go, name="replay", daemon=True).start()
        return dict(self.job)
