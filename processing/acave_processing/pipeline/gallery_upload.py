#!/usr/bin/env python3
"""Send a finished file (a 16-bit TIF, a video) into an AstroCave Gallery event, in pieces.

    gallery_upload.py FILE --event "2026-11-01 M 33" [--name "M 33 v6.tif"] (the paired rig, from AstroCave Processing)

Resumes on its own when a piece fails; nothing larger than one piece is held in the Pi memory.
"""
import argparse, json, os, re, sys, time, urllib.error, urllib.parse, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("file"); ap.add_argument("--event", required=True); ap.add_argument("--name")
import _env  # noqa: E402 - the companion: the paired rig and its key
a = ap.parse_args()
A = _env.RIG_URL
size = os.path.getsize(a.file)
name = a.name or os.path.basename(a.file)
# a finished picture of an object (Objects/<object>) carries its date in front of its name, so the
# object's folder lists its stacks by date
if a.event.startswith("Objects/") and not re.match(r"^\d{4}-\d{2}-\d{2}", name):
    name = f"{time.strftime('%Y-%m-%d')} {name}"


def call(method, path, body=None, raw=None, timeout=120):
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    h = {"Content-Type": "application/octet-stream" if raw is not None else "application/json", **_env.headers()}
    req = urllib.request.Request(A + path, data=data, headers=h, method=method)
    try:
        return json.loads(urllib.request.urlopen(req, timeout=timeout).read() or b"{}")
    except urllib.error.HTTPError as e:
        raise SystemExit(f"{method} {path}: {e.code} {e.read().decode()[:300]}")


s = call("POST", "/api/gallery/event/upload", {"event": a.event, "name": name, "size": size})
uid, chunk = s["id"], s["chunk_bytes"]
print(f"uploading {name} ({size / 1e6:.1f} MB) to {s['folder']} in {(size + chunk - 1) // chunk} pieces", flush=True)
t0, off = time.time(), 0
with open(a.file, "rb") as fh:
    while off < size:
        fh.seek(off); piece = fh.read(chunk)
        for attempt in range(5):
            try:
                off = call("POST", f"/api/gallery/event/upload/{uid}?offset={off}", raw=piece)["received"]
                break
            except (OSError, urllib.error.URLError, SystemExit) as e:   # resume from what arrived
                time.sleep(3 * (attempt + 1))
                off = call("GET", f"/api/gallery/event/upload/{uid}")["received"]
                fh.seek(off); piece = fh.read(chunk)
        else:
            raise SystemExit("gave up after 5 tries on one piece")
        print(f"  {off / size:6.1%}  {off / 1e6:7.1f} MB  {off / 1e6 / max(1e-6, time.time() - t0):5.1f} MB/s", flush=True)
done = call("POST", f"/api/gallery/event/upload/{uid}/finish", timeout=600)

# a finished picture's provenance sidecar (provenance.py) follows it into the object's folder, named to
# match the picture there, so Sign for release can be filled in from it. Small: one piece. Its failure never fails the
# picture's upload (said, and the sign page then asks for what is missing).
side = os.path.splitext(a.file)[0] + ".provenance.json"
if a.event.startswith("Objects/") and a.file.lower().endswith((".tif", ".tiff")) and os.path.isfile(side):
    try:
        sname = os.path.splitext(name)[0] + ".provenance.json"
        data = open(side, "rb").read()
        s2 = call("POST", "/api/gallery/event/upload", {"event": a.event, "name": sname, "size": len(data)})
        call("POST", f"/api/gallery/event/upload/{s2['id']}?offset=0", raw=data)
        d2 = call("POST", f"/api/gallery/event/upload/{s2['id']}/finish", timeout=120)
        print("provenance saved:", d2["saved"][0], flush=True)
    except (OSError, urllib.error.URLError, SystemExit, KeyError) as e:
        print(f"provenance not uploaded: {e}", flush=True)
print("saved:", done["saved"][0])
