#!/usr/bin/env bash
# Build the public source release in DEST: only what image/release-allowlist.txt names, checked for anything
# that must never be published, as a new git repository with a single commit (no history: the private
# repository's history holds research material and personal details). Nothing is pushed anywhere.
# Usage: image/stage-release.sh DEST VERSION
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; top="$(cd "$here/.." && pwd)"
dest="${1:?usage: stage-release.sh DEST VERSION}"; version="${2:?usage: stage-release.sh DEST VERSION}"
[[ ! -e "$dest" || -z "$(ls -A "$dest" 2>/dev/null)" ]] || { echo "release: $dest is not empty" >&2; exit 2; }
mkdir -p "$dest"
while IFS= read -r line; do
  line="${line%%#*}"; line="${line//[[:space:]]/}"
  [[ -n "$line" ]] || continue
  if [[ "$line" == *"->"* ]]; then      # SOURCE->NAME: published under another name
    src="${line%%->*}"; name="${line##*->}"
    [[ -f "$top/$src" ]] || { echo "release: allow-listed $src is missing" >&2; exit 2; }
    mkdir -p "$dest/$(dirname "$name")"; cp -p "$top/$src" "$dest/$name"; continue
  fi
  [[ -e "$top/$line" ]] || { echo "release: allow-listed $line is missing" >&2; exit 2; }
  mkdir -p "$dest/$(dirname "$line")"
  rsync -a --exclude __pycache__ --exclude '*.pyc' --exclude .mypy_cache --exclude .ruff_cache --exclude .DS_Store \
    "$top/$line" "$dest/$(dirname "$line")/"
done <"$here/release-allowlist.txt"
# the same refusals as an image (tests are allowed here), then personal details
bad="$(find "$dest" \( -iname '*asiair*' -o -iname '*.zip' -o -iname '*.tar*' -o -iname '*.7z' -o -name evidence \
  -o \( -iname '*.pem' ! -path '*/acave_api/data/release-pubkey.pem' \) -o -iname '*.key' -o -iname '*.p12' -o -iname '*.plist' -o -name '.git' -o -name id_rsa \
  -o -name id_ed25519 -o -iname '*.psk' -o -name '*.db3' -o -name 'PI-STACK-DESIGN.md' \) -print)"
while IFS= read -r f; do
  [[ -n "$f" ]] || continue
  if [[ "$(basename "$f")" != acave-hotspot.nmconnection ]] || grep -Eq '^psk=[^@]' "$f"; then bad+=$'\n'"$f"; fi
done < <(find "$dest" -name '*.nmconnection')
# the one .pem allowed: the release key's public half (page updates check signatures with it), nothing private
pub="$dest/phase4/acave_api/data/release-pubkey.pem"
if [[ -f "$pub" ]] && { grep -q PRIVATE "$pub" || [[ "$(grep -c '^-----BEGIN PUBLIC KEY-----$' "$pub")" != 1 ]]; }; then
  bad+=$'\n'"$pub (must hold one public key and nothing else)"
fi
pattern="${RELEASE_PRIVATE_PATTERN:-}"   # e.g. the site's precise coordinates, home network, e-mail: never printed
if [[ -n "$pattern" ]]; then
  hits="$(grep -rIlE "$pattern" "$dest" --exclude='*.json' || true)"
  [[ -z "$hits" ]] || bad+=$'\n'"$hits"
fi
bad="$(sed '/^$/d' <<<"$bad")"
if [[ -n "$bad" ]]; then
  echo "release: these must not be published:" >&2; sed 's/^/  /' <<<"$bad" >&2; exit 1
fi
git -C "$dest" init -q -b main
git -C "$dest" add -A
git -C "$dest" -c user.name="${RELEASE_NAME:-AstroCave}" \
  -c user.email="${RELEASE_EMAIL:-noreply@astrocave.org}" \
  commit -q -m "AstroCave $version" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git -C "$dest" tag -a "v$version" -m "AstroCave $version"
echo "release: $(git -C "$dest" ls-files | wc -l | tr -d ' ') files in $dest, tagged v$version (not pushed)"
