#!/usr/bin/env bash
# Build the package a new user downloads: dist/astrocave-VERSION.tar.gz (+ .sha256), made from the public
# source release (stage-release.sh: the allow-list only, checked for anything private). Nothing is uploaded.
# Usage: image/build-package.sh [OUTDIR]       (VERSION is read from phase4/acave_api/app.py)
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; top="$(cd "$here/.." && pwd)"
out="${1:-$top/dist}"
version="$(sed -n 's/^VERSION = "\([^"]*\)".*/\1/p' "$top/phase4/acave_api/app.py")"
[[ -n "$version" ]] || { echo "package: no VERSION in phase4/acave_api/app.py" >&2; exit 2; }
stage="$(mktemp -d)"; trap 'rm -rf "$stage"' EXIT
"$here/stage-release.sh" "$stage/release" "$version"
# Keep Looking Up's narration, recorded on the build computer (elevenlabs_eggs.py), rides along with each update: the voice pack
# (manifest.json + one MP3 per piece) and the year's highlights (highlights.json, klu_highlights.py) are not in git:
# they are added to the staged release here
pack="${KLU_VOICE_PACK:-$HOME/ACave-dev/klu-voice/pack}"
if [[ -f "$pack/manifest.json" || -f "$pack/highlights.json" ]]; then
  mkdir -p "$stage/release/phase4/acave_api/data/klu-voice"
  rsync -a --delete --include='manifest.json' --include='highlights.json' --include='*.mp3' --exclude='*' "$pack/" "$stage/release/phase4/acave_api/data/klu-voice/"
  git -C "$stage/release" add -A
  git -C "$stage/release" -c user.name="${RELEASE_NAME:-AstroCave}" -c user.email="${RELEASE_EMAIL:-noreply@astrocave.org}" \
    commit -q --amend --no-edit
  git -C "$stage/release" tag -f -a "v$version" -m "AstroCave $version" >/dev/null
  echo "voice pack: $(ls "$pack"/*.mp3 2>/dev/null | wc -l | tr -d ' ') pieces, highlights: $(python3 -c 'import json,sys;print(len(json.load(open(sys.argv[1]))))' "$pack/highlights.json" 2>/dev/null || echo 0) ($(du -sh "$pack" | cut -f1)) from $pack"
fi
# Anthropic's Python library for the assistant's Claude backend (MIT; the rigs install Python packages
# from Debian only): its wheels for each rig type, unpacked on the rig the first time the assistant runs
vend="${ANTHROPIC_WHEELS:-$HOME/ACave-dev/vendor/anthropic}"
if compgen -G "$vend/wheels-*/anthropic-*.whl" >/dev/null; then
  for w in "$vend"/wheels-*/; do
    tag="$(basename "$w")"; tag="${tag#wheels-}"
    mkdir -p "$stage/release/phase4/acave_api/data/vendor/anthropic/$tag"
    cp "$w"*.whl "$stage/release/phase4/acave_api/data/vendor/anthropic/$tag/"
  done
  git -C "$stage/release" add -A
  git -C "$stage/release" -c user.name="${RELEASE_NAME:-AstroCave}" -c user.email="${RELEASE_EMAIL:-noreply@astrocave.org}" \
    commit -q --amend --no-edit
  git -C "$stage/release" tag -f -a "v$version" -m "AstroCave $version" >/dev/null
  echo "assistant: Claude library wheels for $(cd "$vend" && ls -d wheels-* | sed 's/wheels-//' | tr '\n' ' ')"
else
  echo "assistant: WARNING no Claude library wheels in $vend: the assistant's Claude backend will not run on the rigs" >&2
fi
mkdir -p "$out"
# The music is not in the package: published beside it as a signed pack (publish-music.sh, also run alone when
# only the music changes)
"$here/publish-music.sh" "$out"
name="astrocave-$version"
git -C "$stage/release" archive --format=tar.gz --prefix="$name/" -o "$out/$name.tar.gz" "v$version"
(cd "$out" && shasum -a 256 "$name.tar.gz" >"$name.tar.gz.sha256")
echo "package: $out/$name.tar.gz ($(du -h "$out/$name.tar.gz" | cut -f1)), sha256 in $name.tar.gz.sha256"

# the update manifest the Pis check (latest.json), with this version's notes from CHANGELOG.md ("## VERSION"
# section), signed with the release key: AstroCave installs only what this key signed
python3 - "$top/CHANGELOG.md" "$version" "$out/$name.tar.gz" "$out/latest.json" <<'PY'
import hashlib, json, os, re, sys, time
log, version, pkg, dest = sys.argv[1:]
text = open(log).read()
m = re.search(r"^## " + re.escape(version) + r"\b.*?$(.*?)(?=^## |\Z)", text, re.M | re.S)
notes = [ln for ln in (m.group(1) if m else "").strip().splitlines()]
# recent versions' notes too: a Pi that skips versions shows everything newer than what it runs
changes = [{"version": v, "notes": body.strip().splitlines()}
           for v, body in re.findall(r"^## ([0-9][0-9.]*)\s*$(.*?)(?=^## |\Z)", text, re.M | re.S)][:15]
data = open(pkg, "rb").read()
json.dump({"version": version, "file": os.path.basename(pkg), "sha256": hashlib.sha256(data).hexdigest(),
           "size": len(data), "released": time.strftime("%Y-%m-%d"), "notes": notes, "changes": changes},
          open(dest, "w"), indent=1)
print(f"manifest: {dest} ({len(notes)} lines of notes{'' if notes else ': add a ## ' + version + ' section to CHANGELOG.md'})")
PY
key="${RELEASE_KEY:-$HOME/ACave-dev/release-signing/release-ed25519.key}"
ossl="$(command -v /opt/homebrew/opt/openssl@3/bin/openssl || command -v openssl)"
if [[ -s "$key" ]]; then
  "$ossl" pkeyutl -sign -inkey "$key" -rawin -in "$out/latest.json" -out "$out/latest.json.sig"
  "$ossl" pkeyutl -verify -pubin -inkey "$top/phase4/acave_api/data/release-pubkey.pem" -rawin \
    -in "$out/latest.json" -sigfile "$out/latest.json.sig" >/dev/null
  echo "signed: $out/latest.json.sig (checked against phase4/acave_api/data/release-pubkey.pem)"
else
  echo "package: no release key ($key): latest.json is not signed, so no AstroCave will install it" >&2
fi
