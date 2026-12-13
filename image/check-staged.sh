#!/usr/bin/env bash
# Refuse an image source tree that holds anything that must never ship: the ASIAIR research material,
# archives, keys, repositories, saved Wi-Fi networks or a filled-in secret. Usage: image/check-staged.sh DIR
set -euo pipefail
dir="${1:?usage: check-staged.sh DIR}"
bad="$(find "$dir" \( -iname '*asiair*' -o -iname '*.zip' -o -iname '*.tar*' -o -iname '*.7z' -o -name evidence \
  -o \( -iname '*.pem' ! -path '*/acave_api/data/release-pubkey.pem' \) -o -iname '*.key' -o -iname '*.p12' -o -iname '*.plist' -o -name '.git' -o -name id_rsa \
  -o -name id_ed25519 -o -iname '*.psk' -o -name '*.db3' -o -name tests \) -print)"
# NetworkManager files: only the hotspot template, with its passphrase still a placeholder
while IFS= read -r f; do
  [[ -n "$f" ]] || continue
  if [[ "$(basename "$f")" != acave-hotspot.nmconnection ]] || grep -Eq '^psk=[^@]' "$f"; then bad+=$'\n'"$f"; fi
done < <(find "$dir" -name '*.nmconnection')
bad="$(sed '/^$/d' <<<"$bad")"
if [[ -n "$bad" ]]; then
  echo "check-staged: these must not go into an image:" >&2; sed 's/^/  /' <<<"$bad" >&2; exit 1
fi
echo "check-staged: ok ($dir)"
