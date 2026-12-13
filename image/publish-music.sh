#!/usr/bin/env bash
# Publish the music pack beside the releases: OUTDIR/music/ with every piece, the list (music.json, with
# credits), and music-manifest.json (each file's size and SHA-256) signed with the release key. The rigs fetch only
# what is new or changed (phase4/acave_api/musicpack.py), so new pieces need no new AstroCave version: run this alone.
# Usage: image/publish-music.sh [OUTDIR]     (default dist/; the library: $ACAVE_MUSIC_LIBRARY or ~/ACave-dev/music/library)
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; top="$(cd "$here/.." && pwd)"
out="${1:-$top/dist}"
mkdir -p "$out"
# The music is not in the package: it is published beside it as music/, one file per piece, the list and
# a manifest of every file (size, SHA-256) signed with the release key. Each rig fetches only what is new.
lib="${ACAVE_MUSIC_LIBRARY:-$HOME/ACave-dev/music/library}"
if [[ ! -f "$lib/music.json" ]]; then
  echo "music: no library at $lib (music.json): nothing published" >&2; exit 0
fi
if true; then
  mkdir -p "$out/music"
  rsync -a --delete --include='[0-9][0-9].m4a' --include='[0-9][0-9][0-9].m4a' --include='music.json' --include='CREDITS.md' \
    --exclude='*' "$lib/" "$out/music/"
  python3 - "$out/music" <<'PY'
import hashlib, json, re, sys
from pathlib import Path
d = Path(sys.argv[1])
lst = json.loads((d / "music.json").read_text())
listed = {x["file"] for x in lst}
files = {p.name: p for p in d.iterdir() if re.fullmatch(r"\d{2,3}\.m4a", p.name) or p.name == "music.json"}
missing = listed - set(files)
if missing:
    sys.exit(f"music: the list names pieces that are not in the library: {sorted(missing)}")
for extra in sorted(set(files) - listed - {"music.json"}):
    files.pop(extra).unlink()   # in the library but not listed: not published
man = {"files": {n: {"size": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for n, p in sorted(files.items())}}
(d / "music-manifest.json").write_text(json.dumps(man, indent=1) + "\n")
secs = sum(int(x.get("seconds") or 0) for x in lst)
print(f"music: {len(lst)} pieces, {secs / 3600:.1f} h, {sum(p.stat().st_size for p in files.values()) / 1e6:.0f} MB")
PY
fi

key="${RELEASE_KEY:-$HOME/ACave-dev/release-signing/release-ed25519.key}"
ossl="$(command -v /opt/homebrew/opt/openssl@3/bin/openssl || command -v openssl)"
if [[ -f "$key" ]]; then
  "$ossl" pkeyutl -sign -inkey "$key" -rawin -in "$out/music/music-manifest.json" -out "$out/music/music-manifest.json.sig"
  "$ossl" pkeyutl -verify -pubin -inkey "$top/phase4/acave_api/data/release-pubkey.pem" -rawin \
    -in "$out/music/music-manifest.json" -sigfile "$out/music/music-manifest.json.sig" >/dev/null
  echo "signed: $out/music/music-manifest.json.sig"
else
  echo "music: no release key ($key): the manifest is not signed, so no AstroCave will take it" >&2
  rm -f "$out/music/music-manifest.json.sig"
fi
