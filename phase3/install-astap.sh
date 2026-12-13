#!/usr/bin/env bash
# shellcheck disable=SC2034  # globals shared with sourced libraries
# Install the ASTAP command-line plate solver and one star database into /opt/astap.
# The database .deb is unpacked with dpkg-deb -x (data files only), so no maintainer scripts run.
set -Eeuo pipefail
PHASE3_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$PHASE3_DIR/../phase1/lib/common.sh"
source "$PHASE3_DIR/../phase1/lib/platform.sh"

SF=https://sourceforge.net/projects/astap-program/files
DB=d50 UPDATE=0 DEST=/opt/astap STATE=/var/lib/acave/astap.state
usage() { echo "Usage: sudo $0 [--db d05|d20|d50|d80] [--update] [--dry-run] [--root DIR]"; }
while (($#)); do
  case "$1" in
    --db) DB="$2"; shift ;;
    --update) UPDATE=1 ;;
    --dry-run) DRY_RUN=1 ;;
    --root) ACAVE_ROOT="$(cd "$2" && pwd)"; DRY_RUN=1; shift ;;
    --log-json) ACAVE_LOG_JSON=1 ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; ACAVE_EXIT=2 die args.unknown arg="$1" ;;
  esac; shift
done
case "$DB" in d05|d20|d50|d80) ;; *) ACAVE_EXIT=2 die astap.bad_db db="$DB" hint="one of d05 d20 d50 d80" ;; esac
require_root

arch="${ASTAP_ARCH:-$(uname -m)}"
[[ -n "$ACAVE_ROOT" && -z "${ASTAP_ARCH:-}" ]] && arch=aarch64
# ASTAP's own build names: Linux_aarch64 (Pi) and Linux_amd64 (PC)
case "$arch" in
  aarch64) astap_build=aarch64 ;;
  x86_64)  astap_build=amd64 ;;
  *) ACAVE_EXIT=3 die astap.unsupported_arch arch="$arch" ;;
esac
cli_url="$SF/linux_installer/astap_command-line_version_Linux_${astap_build}.zip/download"
db_url="$SF/star_databases/${DB}_star_database.deb/download"

if [[ "$UPDATE" == 0 && -x "$(p "$DEST/astap_cli")" ]] && compgen -G "$(p "$DEST")/${DB}_*.1476" >/dev/null; then
  info astap.up_to_date db="$DB" dest="$DEST"; exit 0
fi

act env DEBIAN_FRONTEND=noninteractive apt-get install --no-upgrade -y -q --no-install-recommends curl unzip
if [[ -z "$ACAVE_ROOT" && "$DRY_RUN" != 1 ]]; then
  avail_mb="$(df -Pm /opt | awk 'NR==2{print $4}')"
  (( avail_mb >= 2500 )) || ACAVE_EXIT=3 die astap.disk_space free_mb="$avail_mb" hint="need about 2.5 GB free for download + database"
fi

if [[ "$DRY_RUN" == 1 ]]; then
  printf '+ download %s\n+ download %s\n+ unpack into %s; link /usr/local/bin/astap_cli\n' "$cli_url" "$db_url" "$DEST"
  exit 0
fi

tmp="$(mktemp -d /var/tmp/acave-astap.XXXXXX)"; trap 'rm -rf "$tmp"' EXIT
curl -fsSL --retry 3 -o "$tmp/cli.zip" "$cli_url"
curl -fSL --retry 3 --progress-bar -o "$tmp/db.deb" "$db_url"
# The SourceForge files are unversioned "latest" builds: record what we installed.
sha_cli="$(sha256sum "$tmp/cli.zip" | cut -d' ' -f1)"; sha_db="$(sha256sum "$tmp/db.deb" | cut -d' ' -f1)"
unzip -tq "$tmp/cli.zip" >/dev/null || ACAVE_EXIT=1 die astap.bad_download file=cli.zip
dpkg-deb --info "$tmp/db.deb" >/dev/null || ACAVE_EXIT=1 die astap.bad_download file=db.deb

unzip -q -o "$tmp/cli.zip" astap_cli -d "$tmp/cli"
mkdir -p "$tmp/db"; dpkg-deb -x "$tmp/db.deb" "$tmp/db"
n="$(find "$tmp/db" -name "${DB}_*.1476" | wc -l)"
(( n > 0 )) || ACAVE_EXIT=1 die astap.no_database_files db="$DB"
install -d -m 755 "$DEST"
install -m 755 "$tmp/cli/astap_cli" "$DEST/astap_cli"
find "$tmp/db" -name "${DB}_*.1476" -exec install -m 644 {} "$DEST/" \;
ln -sf "$DEST/astap_cli" /usr/local/bin/astap_cli
"$DEST/astap_cli" -h >/dev/null 2>&1 || true   # prints usage; exit status varies by version
printf 'db=%s files=%s cli_sha256=%s db_sha256=%s\n' "$DB" "$n" "$sha_cli" "$sha_db" | write_file "$STATE" 644
info astap.installed db="$DB" files="$n" dest="$DEST" cli_sha256="$sha_cli" db_sha256="$sha_db"
