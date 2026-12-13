#!/usr/bin/env bash
# Copy the allow-listed parts of the project into DEST (the source tree an image installs as /opt/acave/src),
# then check the result. Usage: image/stage.sh DEST
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; top="$(cd "$here/.." && pwd)"
dest="${1:?usage: stage.sh DEST}"
[[ ! -e "$dest" || -z "$(ls -A "$dest" 2>/dev/null)" ]] || { echo "stage: $dest is not empty" >&2; exit 2; }
mkdir -p "$dest"
while IFS= read -r line; do
  line="${line%%#*}"; line="${line//[[:space:]]/}"
  [[ -n "$line" ]] || continue
  [[ -e "$top/$line" ]] || { echo "stage: allow-listed $line is missing" >&2; exit 2; }
  mkdir -p "$dest/$(dirname "$line")"
  rsync -a --exclude __pycache__ --exclude '*.pyc' --exclude .mypy_cache --exclude .ruff_cache --exclude .DS_Store \
    "$top/$line" "$dest/$(dirname "$line")/"
done <"$here/allowlist.txt"
"$here/check-staged.sh" "$dest"
echo "staged $(find "$dest" -type f | wc -l | tr -d ' ') files in $dest"
