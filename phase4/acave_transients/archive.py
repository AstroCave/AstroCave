"""The archive check: a position looked for in every picture already taken (the TESS follow-up, step 1).

For a TESS candidate (or any position): which targets' frames cover it (coverage), then the follow pipeline
(acave_transients.run: every night stacked, plate solved and checked, AAVSO chart stars, a held-out check star, PSF
photometry with honest "fainter than" limits) on each of them, nearest first. The verdict sets the next step:

  seen          measured on one or more nights: the dates say whether before, during or after the event
  limits only   never seen: the deepest "fainter than" says how bright it was not (a TESS event brighter than that
                on one of those nights is ruled out)
  not covered   no picture holds the position: only the telescope can say (step 2: is it worth a night?)

Nothing is drawn on the pictures; nothing is sent anywhere but the AAVSO chart request the follow pipeline makes
(the position only).
"""

from __future__ import annotations

import html
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from . import coverage

MAX_TARGETS = 3   # the nearest targets covering it: each is a full follow run (minutes to an hour)


def verdict(per_target: list[dict]) -> dict:
    seen, limits = [], []
    for t in per_target:
        for r in t.get("rows") or []:
            if r.get("reportable") and r.get("detected") and r.get("mag") is not None:
                seen.append({"target": t["target"], "night": r["night"], "mid_utc": r.get("mid_utc"),
                             "mag": r["mag"], "err": r.get("err")})
            elif r.get("limit") is not None and not any(str(f).startswith("filter:") for f in r.get("flags") or []):
                limits.append({"target": t["target"], "night": r["night"], "mid_utc": r.get("mid_utc"),
                               "limit": r["limit"]})
    if seen:
        brightest = min(seen, key=lambda s: s["mag"])
        return {"kind": "seen", "seen": seen, "limits": limits,
                "text": f"seen on {len(seen)} night(s) in your pictures, brightest {brightest['mag']:.2f} "
                        f"on {brightest['night']} ({brightest['target']})"}
    if limits:
        deep = max(limits, key=lambda s: s["limit"])
        return {"kind": "limits", "seen": [], "limits": limits,
                "text": f"not seen on {len(limits)} night(s); the deepest: fainter than {deep['limit']:.1f} on "
                        f"{deep['night']} ({deep['target']})"}
    return {"kind": "none", "seen": [], "limits": [],
            "text": "no night of your pictures could be measured at this position"}


def run(name: str, ra: float, dec: float, roots: list[Path], work: Path,
        follow: Callable[[str, list[str], Path], dict], say: Callable[[str, float | None, str], None]) -> dict:
    """``follow(target, folders, out)``: the follow pipeline's result.json as a dict (or {"error": ...})."""
    say("indexing", 0.03, "reading where every folder of frames points (only folders that changed)")
    folders = coverage.index(roots, work.parent / "coverage_index.json")
    hits = coverage.by_target(coverage.covering(ra, dec, folders))
    say("coverage", 0.08, f"{len(folders)} folders of frames; {len(hits)} target(s) cover the position"
        + (": " + ", ".join(f"{h['target']} ({h['where']})" for h in hits[:6]) if hits else ""))
    result = {"object": name, "ra_deg": ra, "dec_deg": dec, "folders_indexed": len(folders), "covering": hits,
              "targets": [], "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    if not hits:
        result["verdict"] = {"kind": "not covered", "seen": [], "limits": [],
                             "text": "none of your pictures holds this position: only the telescope can say"}
        return result
    todo = hits[:MAX_TARGETS]
    for i, h in enumerate(todo):
        say("following", 0.1 + 0.85 * i / len(todo), f"{h['target']}: {h['frames']} frames, "
            f"{len(h['nights'])} night(s), {h['where']} the field")
        r = follow(h["target"], h["folders"], work / "".join(c if c.isalnum() else "_" for c in h["target"]))
        result["targets"].append({"target": h["target"], "where": h["where"], "frames": h["frames"],
                                  "nights": h["nights"], "error": r.get("error"), "rows": r.get("rows") or [],
                                  "check": r.get("check"), "chart": r.get("chart")})
    if len(hits) > len(todo):
        result["not_followed"] = [h["target"] for h in hits[len(todo):]]
    result["verdict"] = verdict(result["targets"])
    return result


def report(result: dict) -> str:
    """A plain page (the gallery shows it sandboxed): the verdict first, then every night measured."""
    e = html.escape
    v = result.get("verdict") or {}
    rows = []
    for t in result.get("targets") or []:
        if t.get("error"):
            rows.append(f"<tr><td>{e(t['target'])}</td><td colspan=4>could not be measured: {e(str(t['error']))}</td></tr>")
        for r in t.get("rows") or []:
            what = (f"<b>{r['mag']:.2f}</b> ± {r.get('err') or 0:.2f}" if r.get("reportable") and r.get("detected")
                    and r.get("mag") is not None else f"fainter than {r['limit']:.1f}" if r.get("limit") is not None
                    else "not measured")
            flags = "; ".join(str(f) for f in r.get("flags") or [])
            rows.append(f"<tr><td>{e(t['target'])}</td><td>{e(r['night'])}</td><td>{e(str(r.get('mid_utc') or ''))}</td>"
                        f"<td>{what}</td><td>{e(flags)}</td></tr>")
    cov = "".join(f"<li>{e(h['target'])}: {h['where']} the field, {h['from_middle_deg']:.2f}° from its middle, "
                  f"{h['frames']} frames, nights {e(', '.join(h['nights']) or '?')}</li>" for h in result.get("covering") or [])
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>Archive check: {e(result['object'])}</title>
<style>body{{font:15px/1.5 system-ui,sans-serif;margin:16px;max-width:900px}}table{{border-collapse:collapse;width:100%}}
td,th{{border-bottom:1px solid #ccc;padding:4px 6px;text-align:left;vertical-align:top}}.v{{font-size:18px;margin:12px 0}}</style>
</head><body><h1>Archive check: {e(result['object'])}</h1>
<p>RA {result['ra_deg']:.5f}°, Dec {result['dec_deg']:+.5f}° · {result['folders_indexed']} folders of your frames indexed ·
{e(result['utc'])}</p>
<p class="v"><b>{e(v.get('text', ''))}</b></p>
<h2>Your pictures that hold the position</h2><ul>{cov or '<li>none</li>'}</ul>
{('<p>Not followed (further from the middle): ' + e(', '.join(result['not_followed'])) + '</p>') if result.get('not_followed') else ''}
<h2>Every night measured</h2>
<table><tr><th>Target</th><th>Night</th><th>Mid-time (UTC)</th><th>Magnitude (CV)</th><th>Notes</th></tr>{''.join(rows) or '<tr><td colspan=5>none</td></tr>'}</table>
<p>Magnitudes against the AAVSO chart's comparison stars, with a check star held out; "fainter than" is a
conservative 3-sigma limit checked with an artificial star. Unfiltered (CV). Nothing was submitted anywhere.</p>
</body></html>"""


def main() -> None:   # python -m acave_transients.archive --name X --ra .. --dec .. --out DIR  (for a manual check)
    import argparse   # noqa: PLC0415
    import subprocess   # noqa: PLC0415
    import sys   # noqa: PLC0415

    from .service import ROOTS   # noqa: PLC0415
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--ra", type=float, required=True)
    ap.add_argument("--dec", type=float, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    def follow(target: str, folders: list[str], out: Path) -> dict:
        cmd = [sys.executable, "-m", "acave_transients.run", "--frames", target, "--object", a.name,
               "--ra", str(a.ra), "--dec", str(a.dec), "--out", str(out), *folders]
        p = subprocess.run(cmd, cwd=str(Path(__file__).resolve().parents[1]), capture_output=True, text=True)
        res = out / "result.json"
        return json.loads(res.read_text()) if p.returncode == 0 and res.exists() else \
            {"error": (p.stdout.strip().splitlines() or [f"stopped with code {p.returncode}"])[-1]}
    res = run(a.name, a.ra, a.dec, ROOTS, a.out, follow, lambda s, p, line: print(s, line, flush=True))
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "result.json").write_text(json.dumps(res, indent=1, default=float))
    (a.out / "report.html").write_text(report(res))
    print(res["verdict"]["text"])


if __name__ == "__main__":
    main()
