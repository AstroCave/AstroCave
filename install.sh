#!/usr/bin/env bash
# AstroCave installer: one command on a fresh 64-bit Raspberry Pi OS (Pi 4 / Pi 5).
#
#   sudo ./install.sh                 asks a few questions, then installs everything (2-4 h on a Pi 4)
#   sudo ./install.sh --yes           the same with the defaults (no data disk, SSH passwords kept)
#   sudo ./install.sh --dry-run       shows what each phase would do, changes nothing
#   sudo ./install.sh --status        how far an install got
#
# Options: --hostname NAME  --wifi-country CC  --data-device /dev/sdX|none (ERASES that disk)
#          --ssh-keys-only (turn SSH password logins off; only when the admin user has a key)
#          --no-follow (start the install and return; the page's updates use it)
#
# The work runs as a background job (systemd unit astrocave-install), so a dropped SSH connection or a closed
# laptop does not stop it; this window only follows its log (Ctrl-C stops watching, not installing). Run the
# same command again to watch it, or to carry on after a failure: finished phases are skipped.
set -euo pipefail

TOP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STATE=/var/lib/acave/install.state
ANSWERS=/etc/acave/install.answers
LOG=/var/log/astrocave-install.log
UNIT=astrocave-install
VERSION="$(sed -n 's/^VERSION = "\([^"]*\)".*/\1/p' "$TOP/phase4/acave_api/app.py")"

YES=0 DRY=0 RUN=0 STATUS=0 FOLLOW=1 HOSTNAME_ARG="" COUNTRY_ARG="" DATA_ARG="" KEYS_ONLY=""
while (($#)); do
  case "$1" in
    --yes|-y) YES=1 ;;
    --dry-run) DRY=1 ;;
    --status) STATUS=1 ;;
    --run-phases) RUN=1 ;;                       # internal: the background job
    --no-follow) FOLLOW=0 ;;                     # start it and return (updates from the page)
    --hostname) HOSTNAME_ARG="$2"; shift ;;
    --wifi-country) COUNTRY_ARG="$2"; shift ;;
    --data-device) DATA_ARG="$2"; shift ;;
    --ssh-keys-only) KEYS_ONLY=yes ;;
    -h|--help) sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "install: unknown option $1 (see --help)" >&2; exit 2 ;;
  esac
  shift
done

say() { printf '%s\n' "$*"; }
die() { printf 'install: %s\n' "$*" >&2; exit "${CODE:-1}"; }
done_phase() { [[ -f "$STATE" ]] && grep -qx "$1 $VERSION" "$STATE"; }

if ((STATUS)); then
  say "AstroCave $VERSION install"
  for p in phase1 phase2 phase3 phase4; do
    if done_phase "$p"; then say "  $p: done"; else say "  $p: not yet"; fi
  done
  systemctl is-active --quiet "$UNIT" 2>/dev/null && say "  running now: sudo journalctl -u $UNIT -f  (or: sudo ./install.sh)"
  exit 0
fi

[[ $EUID -eq 0 ]] || CODE=2 die "run it with sudo: sudo ./install.sh"
[[ -n "$VERSION" ]] || CODE=2 die "this folder is not a complete AstroCave package (no version found)"

# ------------------------------------------------------------------ the background job: the four phases
run_phases() {
  exec >>"$LOG" 2>&1
  export ACAVE_INSTALLER=1   # the phases leave out hints meant for running them by hand
  say "=== AstroCave $VERSION install started $(date '+%F %T')"
  # A reset mid-install can leave zero-filled files. While this runs, install.pending names the
  # package; at boot acave-install-resume runs phase 4 again from it once if it never reached "installed"
  mkdir -p /var/lib/acave
  echo "$TOP $VERSION" >/var/lib/acave/install.pending
  rm -f /var/lib/acave/install.pending.tried
  sync
  local -a p1=(--config /etc/acave/acave.conf)
  # shellcheck disable=SC1090
  source "$ANSWERS"
  # the phases take the admin user from sudo; this job runs without it (else they report "admin=none")
  [[ -n "${ADMIN_USER:-}" ]] && export SUDO_USER="$ADMIN_USER"
  [[ "${DATA_DEVICE:-}" == none || -z "${DATA_DEVICE:-}" ]] || p1+=(--format-data "$DATA_DEVICE")
  step() {   # name, then the command
    local name="$1"; shift
    if done_phase "$name"; then say "=== $name: already done for $VERSION, skipped"; return; fi
    say "=== $name: $* ($(date '+%T'))"
    if "$@"; then
      mkdir -p "$(dirname "$STATE")"; sed -i "/^$name /d" "$STATE" 2>/dev/null || true
      echo "$name $VERSION" >>"$STATE"; say "=== $name: done ($(date '+%T'))"
    else
      say "=== $name: FAILED. Fix what the lines above say, then run sudo ./install.sh again (finished phases are skipped)."
      say "=== AstroCave install stopped"
      exit 1
    fi
  }
  step phase1 "$TOP/phase1/provision.sh" "${p1[@]}"
  # a data disk is formatted once: a re-run after a later failure must never erase it again
  sed -i 's/^DATA_DEVICE=.*/DATA_DEVICE=none/' "$ANSWERS"
  step phase2 "$TOP/phase2/setup.sh" --start
  step phase3 "$TOP/phase3/setup.sh" --start
  step phase4 "$TOP/phase4/setup.sh" --start
  # the last package installed: acave-api-repair reinstalls acave-api's files from it if the service keeps failing
  echo "$TOP $VERSION" >/var/lib/acave/install.source
  # "What's new" on the page: this version's notes from the package's CHANGELOG.md (page updates bring the
  # signed manifest instead)
  python3 - "$TOP/CHANGELOG.md" "$VERSION" /var/lib/acave/updates/installed.json <<'PY' || true
import json, os, re, sys
log, version, dest = sys.argv[1:]
m = re.search(r"^## " + re.escape(version) + r"\b.*?$(.*?)(?=^## |\Z)", open(log).read(), re.M | re.S)
os.makedirs(os.path.dirname(dest), exist_ok=True)
json.dump({"version": version, "notes": m.group(1).strip().splitlines() if m else []}, open(dest, "w"))
PY
  chown -R acave:acave /var/lib/acave/updates 2>/dev/null || true
  # the web page walks a new user through gear, telescopes, location and password on the first visit
  if [[ ! -f /var/lib/acave/setup.json ]]; then
    echo '{"pending": true}' >/var/lib/acave/setup.json
    chown acave:acave /var/lib/acave/setup.json 2>/dev/null || true
  fi
  local host; host="$(hostname)"
  rm -f /var/lib/acave/install.pending
  sync
  say "=== AstroCave $VERSION installed ($(date '+%F %T'))"
  say "    Open http://$host.local:8080/ in a browser on the same network (or http://$(hostname -I | awk '{print $1}'):8080/)."
  say "    The page starts with a short setup: your gear, telescopes, location and a password."
  say "    For an encrypted page: Settings -> Secure connection, trust AstroCave's certificate, then https://$host.local/"
  say "    Reboot once to apply the boot settings: sudo reboot"
  say "=== AstroCave install finished"
}
if ((RUN)); then run_phases; exit 0; fi

# ------------------------------------------------------------------ checks a new user should hear about first
model="$( { tr -d '\0' </proc/device-tree/model; } 2>/dev/null || echo unknown)"   # a PC has no device tree
arch="$(uname -m)"
# in a subshell: /etc/os-release sets VERSION too (else the banner reads "AstroCave 13 (trixie) installer")
os_name="$(. /etc/os-release && echo "$PRETTY_NAME")"
os_major="$(. /etc/os-release && echo "${VERSION_ID%%.*}")"
say "AstroCave $VERSION installer"
os_id="$(. /etc/os-release && echo "$ID")"
if [[ "$arch" == x86_64 ]]; then
  # a PC (mini PC on the telescope) instead of a Pi: Ubuntu 24.04+ or Debian 12+
  pc_name="$(cat /sys/class/dmi/id/sys_vendor /sys/class/dmi/id/product_name 2>/dev/null | paste -sd' ' || true)"
  say "  board: ${pc_name:-PC}, $arch, $os_name"
  case "$os_id" in
    ubuntu) (( ${os_major:-0} >= 24 )) || CODE=3 die "needs Ubuntu 24.04 or later (this is $os_name)" ;;
    debian) (( ${os_major:-0} >= 12 )) || CODE=3 die "needs Debian 12 or later (this is $os_name)" ;;
    *) CODE=3 die "on a PC AstroCave needs Ubuntu 24.04+ or Debian 12+ (this is $os_name)" ;;
  esac
else
  say "  board: $model, $arch, $os_name"
  [[ "$arch" == aarch64 ]] || CODE=3 die "AstroCave needs 64-bit Raspberry Pi OS, or a PC with Ubuntu or Debian (this is $arch)"
  case "$model" in *"Raspberry Pi 4"*|*"Raspberry Pi 5"*|*"Compute Module 4"*|*"Compute Module 5"*) ;;   # also the 400 and 500
    *) CODE=3 die "AstroCave supports the Raspberry Pi 4 and 5, and PCs (this is: $model)" ;; esac
  (( ${os_major:-0} >= 12 )) || CODE=3 die "needs Raspberry Pi OS Bookworm (12) or later (this is $os_name)"
fi
ram_mb=$(awk '/MemTotal/{print int($2/1024)}' /proc/meminfo)
free_gb=$(df -BG --output=avail / | tail -1 | tr -dc '0-9')
((free_gb >= 8)) || CODE=3 die "needs at least 8 GB free on the system disk (has ${free_gb} GB)"
getent hosts deb.debian.org >/dev/null || CODE=3 die "no internet: the install downloads packages and sources"

if systemctl is-active --quiet "$UNIT" 2>/dev/null; then
  say "  an install is already running: following it (Ctrl-C stops watching, not installing)"
  exec tail -n 40 -f "$LOG" --pid="$(systemctl show -p MainPID --value "$UNIT")"
fi

if ((DRY)); then
  say "  dry run: each phase shows what it would do; nothing is changed"
  cfg=/etc/acave/acave.conf; [[ -f "$cfg" ]] || cfg="$TOP/phase1/config/acave.conf.example"
  "$TOP/phase1/provision.sh" --config "$cfg" --dry-run
  "$TOP/phase2/setup.sh" --dry-run
  "$TOP/phase3/setup.sh" --dry-run
  "$TOP/phase4/setup.sh" --dry-run
  exit 0
fi

# ------------------------------------------------------------------ the questions (answers kept for a re-run)
ask() {   # prompt, default -> REPLY
  local def="$2"
  if ((YES)) || [[ ! -t 0 ]]; then REPLY="$def"; return; fi
  read -r -p "  $1 [$def]: " REPLY || true
  REPLY="${REPLY:-$def}"
}
admin="${SUDO_USER:-}"
# an update started by the page (acave-update, as root) has no sudo user: the admin user from the last install's
# answers, else from phase 1's settings (an acave.conf set up by hand may leave it empty)
for f in "$ANSWERS" /etc/acave/acave.conf; do
  [[ -n "$admin" && "$admin" != root ]] && break
  [[ -r "$f" ]] && admin="$(sed -n 's/^ADMIN_USER=\([A-Za-z0-9._-]*\).*/\1/p' "$f" | head -1)"
done
[[ -n "$admin" && "$admin" != root ]] || CODE=2 die "run it as your normal user with sudo (not as root): sudo ./install.sh"
if [[ ! -f "$ANSWERS" && -f /etc/acave/acave.conf ]]; then
  # AstroCave was set up on this Pi before (by hand, or by an older installer): keep its settings, ask nothing,
  # and never format a disk (a capture disk in use would be offered for erasing otherwise)
  conf() { sed -n "s/^$1=\([^ #]*\).*/\1/p" /etc/acave/acave.conf | tr -d '"' | head -1; }
  mkdir -p /etc/acave
  cat >"$ANSWERS" <<EOF2
# taken from the existing /etc/acave/acave.conf on $(date '+%F %T'); delete this file to be asked again
ACAVE_NAME=$(conf ACAVE_HOSTNAME || true)
WIFI_COUNTRY=$(conf WIFI_COUNTRY || true)
DATA_DEVICE=none
ADMIN_USER=${admin:-$(conf ADMIN_USER || true)}
SSH_KEYS_ONLY=$([[ "$(conf SSH_DISABLE_PASSWORD || true)" == yes ]] && echo yes || echo no)
EOF2
  chmod 600 "$ANSWERS"
  say "  this Pi already has AstroCave settings (/etc/acave/acave.conf): keeping them, no questions"
elif [[ -f "$ANSWERS" ]]; then
  say "  using your answers from the last run ($ANSWERS)"
else
  say ""
  say "A few questions (Enter keeps the suggestion):"
  ask "Name of this AstroCave on the network (reachable as NAME.local)" "${HOSTNAME_ARG:-$(hostname)}"; host="$REPLY"
  [[ "$host" =~ ^[A-Za-z0-9][A-Za-z0-9-]{0,62}$ ]] || CODE=2 die "a name is letters, digits and dashes: $host"
  cur_cc="$(raspi-config nonint get_wifi_country 2>/dev/null || true)"
  # a PC: the country the Wi-Fi is set to now ("00" = not set)
  [[ -n "$cur_cc" ]] || cur_cc="$(iw reg get 2>/dev/null | sed -n 's/^country \([A-Z][A-Z]\):.*/\1/p' | head -1 || true)"   # iw may not be installed yet
  ask "Wi-Fi country (2 letters, e.g. US, GB, DE)" "${COUNTRY_ARG:-${cur_cc:-US}}"; cc="${REPLY^^}"
  [[ "$cc" =~ ^[A-Z]{2}$ ]] || CODE=2 die "a country is 2 letters: $cc"
  root_disk="$(lsblk -no PKNAME "$(findmnt -no SOURCE /)" 2>/dev/null || true)"
  disks="$(lsblk -dn -o NAME,SIZE,MODEL,TYPE | awk -v r="$root_disk" '$NF=="disk" && $1!=r && $1!~/^(mmcblk|zram|loop)/')"
  data="${DATA_ARG:-none}"
  if [[ -z "$DATA_ARG" && -n "$disks" ]]; then
    say "  Disks besides the system disk (a separate disk for captures; it will be ERASED):"
    sed 's/^/    \/dev\//' <<<"$disks"
    ask "Use one for captures? Type its name (e.g. /dev/sda), or none" none; data="$REPLY"
  fi
  if [[ "$data" != none ]]; then
    [[ -b "$data" ]] || CODE=2 die "$data is not a disk"
    if ((YES == 0)); then
      read -r -p "  Everything on $data will be ERASED. Type its name again to confirm: " again
      [[ "$again" == "$data" ]] || CODE=2 die "not confirmed; nothing was changed"
    fi
  fi
  keys=no
  if [[ -s "/home/$admin/.ssh/authorized_keys" ]]; then
    if [[ -n "$KEYS_ONLY" ]]; then keys=yes
    else ask "Turn off SSH password logins (you log in with your SSH key)? yes/no" no; keys="${REPLY,,}"; fi
  fi
  mkdir -p /etc/acave
  cat >"$ANSWERS" <<EOF
# answers given to install.sh on $(date '+%F %T'); delete this file to be asked again
ACAVE_NAME=$host
WIFI_COUNTRY=$cc
DATA_DEVICE=$data
ADMIN_USER=$admin
SSH_KEYS_ONLY=$keys
EOF
  chmod 600 "$ANSWERS"
fi
# shellcheck disable=SC1090
source "$ANSWERS"

# phase 1's configuration, from the template and the answers (an existing one is the owner's: kept as it is)
if [[ ! -f /etc/acave/acave.conf ]]; then
  sed -e "s/^ACAVE_HOSTNAME=[^ ]*/ACAVE_HOSTNAME=$ACAVE_NAME/" -e "s/^WIFI_COUNTRY=[^ ]*/WIFI_COUNTRY=$WIFI_COUNTRY/" \
      -e "s/^ADMIN_USER=[^ ]*/ADMIN_USER=$ADMIN_USER/" \
      -e "s/^SSH_DISABLE_PASSWORD=[^ ]*/SSH_DISABLE_PASSWORD=$([[ $SSH_KEYS_ONLY == yes ]] && echo yes || echo no)/" \
      -e "s#^DATA_DEVICE=[^ ]*#DATA_DEVICE=$([[ $DATA_DEVICE == none ]] || echo "$DATA_DEVICE")#" \
      "$TOP/phase1/config/acave.conf.example" >/etc/acave/acave.conf
  chmod 600 /etc/acave/acave.conf
  say "  wrote /etc/acave/acave.conf (all settings, with comments: sudo nano /etc/acave/acave.conf)"
else
  say "  keeping your /etc/acave/acave.conf"
fi

hours="about 1 h"; ((ram_mb < 3500)) && hours="about 3-4 h (a 2 GB Pi builds slowly)"; ((ram_mb >= 7000)) && hours="under 1 h"
if [[ -x /usr/bin/indiserver && -x /usr/bin/phd2 ]]; then
  hours="a few minutes if INDI and PHD2 are current (they are rebuilt only when this release needs newer ones)"
fi
say ""
say "Installing AstroCave $VERSION: $hours. It builds INDI and PHD2 from source and downloads the star database."
say "It keeps going if this window closes. To watch it again later: cd $TOP && sudo ./install.sh"
say ""
: >"$LOG"; chgrp adm "$LOG" 2>/dev/null || true; chmod 640 "$LOG"   # hotspot password inside: root + adm only
# IgnoreSIGPIPE=no: as in a login shell. systemd ignores SIGPIPE by default, and then a write into a closed pipe is
# an error: raspi-config's Wi-Fi country step failed that way on a Pi with two Wi-Fi adapters
systemd-run --unit="$UNIT" --collect --quiet -p KillMode=mixed -p TimeoutStopSec=60 -p IgnoreSIGPIPE=no \
  "$TOP/install.sh" --run-phases
sleep 1
((FOLLOW)) || { say "started: sudo journalctl -u $UNIT, or the log $LOG"; exit 0; }
say "Following the install log (Ctrl-C stops watching, not installing):"
pid="$(systemctl show -p MainPID --value "$UNIT" 2>/dev/null || echo 0)"
if [[ "${pid:-0}" -gt 0 ]]; then tail -n +1 -f "$LOG" --pid="$pid" || true; else cat "$LOG"; fi
grep -q "^=== AstroCave install finished" "$LOG" && exit 0
grep -q "^=== AstroCave install stopped" "$LOG" && exit 1
say "(still running: sudo ./install.sh to watch it again)"
