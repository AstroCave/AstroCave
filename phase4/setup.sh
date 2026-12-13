#!/usr/bin/env bash
# shellcheck disable=SC2034  # globals shared with sourced libraries
# AstroCave phase 4: acave-api (device control, mount safety, web UI on port 8080).
# Installs FastAPI/uvicorn from Debian packages, copies the service to /opt/acave/phase4 and writes
# the acave-api systemd unit. Needs phase 2 (acave_devices in /opt/acave/phase2).
set -Eeuo pipefail
PHASE4_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$PHASE4_DIR/../phase1/lib/common.sh"

START=0 SKIP_PACKAGES=0 GPS_DEVICE=auto GPS_ONLY=0
CONFIG=/etc/acave/api.toml
usage() { echo "Usage: sudo $0 [--start] [--skip-packages] [--config FILE] [--gps-device PATH|none] [--gps-only] [--dry-run]"; }
while (($#)); do
  case "$1" in
    --start) START=1 ;;
    --skip-packages) SKIP_PACKAGES=1 ;;
    --config) CONFIG="$2"; shift ;;
    --gps-device) GPS_DEVICE="$2"; shift ;;
    --gps-only) GPS_ONLY=1 ;;   # only the GPS step (a GPS plugged in later: acave-gps-hotplug.service)
    --dry-run) DRY_RUN=1 ;;
    --root) ACAVE_ROOT="$(cd "$2" && pwd)"; DRY_RUN=1; shift ;;
    --log-json) ACAVE_LOG_JSON=1 ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; ACAVE_EXIT=2 die args.unknown arg="$1" ;;
  esac; shift
done
require_root

# 3c. GPS receiver (optional): gpsd reads it, AstroCave reads gpsd. gpsd only gets the one device named here:
#     its USB auto-detection also claims common USB-serial chips (e.g. the CH340 in power boxes and mounts).
gps_setup() {
  local gps_was gps_now
  if [[ "$GPS_DEVICE" == auto ]]; then
    GPS_DEVICE="$(find "$(p /dev/serial/by-id)" -maxdepth 1 2>/dev/null | grep -iE 'gps|gnss|u-blox|ublox|sirf|globalsat' | head -1 || true)"
    GPS_DEVICE="${GPS_DEVICE#"${ACAVE_ROOT:-}"}"
  fi
  if [[ -n "$GPS_DEVICE" && "$GPS_DEVICE" != none ]]; then
    # an update does not restart gpsd and chrony when nothing about them changed (the restart dropped
    # the GPS fix and the time source for a while); only a changed setting, a new install or a stopped service does
    svc_down() { [[ -z "${ACAVE_ROOT:-}" ]] && ! systemctl is-active --quiet "$1"; }   # a test root: assume running
    gps_was="$({ cat "$(p /etc/default/gpsd)" "$(p /etc/chrony/conf.d/acave-gps.conf)" 2>/dev/null || true; } | cksum)"
    printf 'START_DAEMON="true"\nUSBAUTO="false"\nDEVICES="%s"\nGPSD_OPTIONS="-n"\n' "$GPS_DEVICE" | write_file /etc/default/gpsd 644
    if ! dpkg -s gpsd >/dev/null 2>&1 || [[ "${DRY_RUN:-0}" == 1 ]]; then
      act env DEBIAN_FRONTEND=noninteractive apt-get install --no-upgrade -y -q --no-install-recommends -o Dpkg::Options::=--force-confold gpsd
    fi
    # GPS time for the Pi (it has no clock battery and boots at a stale time): chrony uses internet time
    # servers when it can and the GPS (via gpsd's shared memory, NMEA: good to ~0.1 s) when it cannot.
    # chrony replaces systemd-timesyncd.
    if ! dpkg -s chrony >/dev/null 2>&1 || [[ "${DRY_RUN:-0}" == 1 ]]; then
      act env DEBIAN_FRONTEND=noninteractive apt-get install --no-upgrade -y -q --no-install-recommends chrony
    fi
    printf '%s\n' '# AstroCave: time from the GPS (gpsd shared memory 0, NMEA) when no internet time is available' \
      'refclock SHM 0 refid GPS poll 3 precision 1e-1 offset 0.1 delay 0.3' \
      '# the Pi starts with a stale clock: allow a step at any time if it is off by more than 1 s' \
      'makestep 1 -1' | write_file /etc/chrony/conf.d/acave-gps.conf 644
    gps_now="$({ cat "$(p /etc/default/gpsd)" "$(p /etc/chrony/conf.d/acave-gps.conf)" 2>/dev/null || true; } | cksum)"
    act systemctl enable gpsd.socket gpsd.service chrony.service
    if [[ "$gps_now" != "$gps_was" ]] || svc_down gpsd.service; then
      act systemctl restart gpsd.service
    fi
    if [[ "$gps_now" != "$gps_was" ]] || svc_down chrony.service; then
      act systemctl restart chrony.service
    fi
    info setup.gps device="$GPS_DEVICE" time="chrony: internet servers, GPS as fallback"
  else
    info setup.no_gps hint="plug in a USB GPS and run this again (or pass --gps-device /dev/serial/by-id/...)"
  fi
}
if [[ "$GPS_ONLY" == 1 ]]; then   # a GPS plugged in later: nothing else is touched
  gps_setup
  exit 0
fi

# 1. packages (Debian's builds: no pip, works offline from a local mirror)
if [[ "$SKIP_PACKAGES" == 0 ]]; then
  act apt-get install --no-upgrade -y --no-install-recommends python3-fastapi python3-uvicorn python3-websockets python3-numpy python3-pil python3-scipy python3-sgp4 ffmpeg zstd
else
  info setup.packages_skipped
fi
[[ -d "$(p /opt/acave/phase2/acave_devices)" ]] || [[ "${DRY_RUN:-0}" == 1 ]] \
  || ACAVE_EXIT=2 die setup.phase2_missing hint="install phase 2 first: cd ../phase2 && sudo ./setup.sh --skip-build"

# 2. configuration (never overwrite an edited file)
if [[ ! -f "$(p "$CONFIG")" ]]; then
  write_file "$CONFIG" 640 <"$PHASE4_DIR/config/api.toml.example"
  act chgrp acave "$CONFIG"   # the service reads it; it may hold the API token
  if [[ "${ACAVE_INSTALLER:-0}" == 1 ]]; then info setup.config_created file="$CONFIG" note="the page password is set in the web page's first-run setup"
  else warn setup.config_created file="$CONFIG" hint="set [server] token if other people use your network"; fi
fi

# a file cut short by a power loss while copying (empty .py files after a sudden reset, or zero-filled files
# after a reset mid-install: "source code string cannot contain null bytes")
CODE_DIRS=(acave_api spectrakit acave_sqm)
if [[ "${DRY_RUN:-0}" != 1 ]]; then
  damaged="$(cd "$PHASE4_DIR" && python3 "$PHASE4_DIR/update/acave-filecheck" bad "${CODE_DIRS[@]}" | head -5)" || true
  [[ -z "$damaged" ]] || ACAVE_EXIT=2 die setup.damaged_files files="$damaged" hint="this package is damaged (a reset while it was copied or unpacked?): download or copy AstroCave to the Pi again"
fi
# 3. service code
act install -d -m 755 /opt/acave/phase4
act rm -rf /opt/acave/phase4/acave_api /opt/acave/phase4/spectrakit /opt/acave/phase4/acave_sqm
act cp -R "$PHASE4_DIR/acave_api" /opt/acave/phase4/
act cp -R "$PHASE4_DIR/spectrakit" /opt/acave/phase4/   # Star Analyser module (host-free; acave_api uses it)
act cp -R "$PHASE4_DIR/acave_sqm" /opt/acave/phase4/    # sky brightness module (host-free; acave_api uses it)
act find /opt/acave/phase4 -name __pycache__ -prune -exec rm -rf {} +
# on the card before anything restarts, then read back against the package
act sync
if [[ "${DRY_RUN:-0}" != 1 ]]; then
  for d in "${CODE_DIRS[@]}"; do
    differ="$(python3 "$PHASE4_DIR/update/acave-filecheck" same "$PHASE4_DIR/$d" "/opt/acave/phase4/$d" | head -5)" || true
    [[ -z "$differ" ]] || ACAVE_EXIT=2 die setup.copy_differs files="$differ" hint="the copy to /opt/acave/phase4 does not match the package: run the install again"
  done
fi
printf '#!/bin/sh\nPYTHONPATH=/opt/acave/phase4:/opt/acave/phase2 exec python3 -m acave_api "$@"\n' \
  | write_file /usr/local/bin/acave-api 755
if [[ "${DRY_RUN:-0}" != 1 ]]; then
  PYTHONPATH=/opt/acave/phase4:/opt/acave/phase2 python3 -m acave_api --config "$CONFIG" --check \
    || ACAVE_EXIT=2 die setup.bad_config file="$CONFIG"
fi

# 3a. the compiled orbit library for the satellite worker (the distributions' python3-sgp4 runs as pure
#     Python; ~16 000 satellites took over 5 min a check on a mini PC, ~1 s compiled). Official PyPI wheels shipped in
#     the release (wheels/), hash-checked, unpacked into /opt/acave/pylib; only the worker uses that folder.
sgp4_wheel=""
case "$(uname -m)" in
  x86_64) sgp4_wheel="$(ls "$PHASE4_DIR"/wheels/sgp4-*-manylinux*x86_64*.whl 2>/dev/null | head -1)" ;;
  aarch64) sgp4_wheel="$(ls "$PHASE4_DIR"/wheels/sgp4-*-manylinux*aarch64*.whl 2>/dev/null | head -1)" ;;
esac
if [[ -n "$sgp4_wheel" ]] && (cd "$PHASE4_DIR/wheels" && grep -F " $(basename "$sgp4_wheel")" SHA256SUMS | sha256sum -c --status); then
  act rm -rf /opt/acave/pylib
  act install -d -m 755 /opt/acave/pylib
  act python3 -m zipfile -e "$sgp4_wheel" /opt/acave/pylib
  if [[ "${DRY_RUN:-0}" != 1 ]] && ! PYTHONPATH=/opt/acave/pylib python3 -c 'from sgp4.api import accelerated; assert accelerated'; then
    warn setup.sgp4_not_compiled hint="the satellite worker uses the system's slower sgp4"
    act rm -rf /opt/acave/pylib
  else
    info setup.sgp4 wheel="$(basename "$sgp4_wheel")"
  fi
else
  warn setup.sgp4_wheel_missing arch="$(uname -m)" hint="the satellite worker uses the system's slower sgp4"
fi

# 3c. smartd (drive health) "no drive it can check" (exit 17) is not a failure: eMMC / SD-only computers had a failed
#     service at every boot. Also in phase1; here so that an update brings it to rigs installed before.
printf '# AstroCave: "no devices to monitor" (exit 17) is not a failure (eMMC / SD only)\n[Service]\nType=simple\nSuccessExitStatus=17\n' \
  | write_file /etc/systemd/system/smartmontools.service.d/acave.conf 644
act systemctl daemon-reload
act systemctl reset-failed smartmontools.service || true

# 3d. announce the rig on the local network: AstroCave Processing on a PixInsight computer lists the rigs
#     it finds (_astrocave._tcp, the web page's port), so nobody types an address. avahi re-reads its services itself.
if [[ -d "$(p /etc/avahi)" || -n "${ACAVE_ROOT:-}" ]]; then
  web_port="$(sed -n 's/^port *= *\([0-9][0-9]*\).*/\1/p' "$(p "$CONFIG")" 2>/dev/null | head -1)"
  printf '%s\n' '<?xml version="1.0" standalone="no"?>' '<!DOCTYPE service-group SYSTEM "avahi-service.dtd">' \
    '<service-group>' '  <name replace-wildcards="yes">AstroCave on %h</name>' '  <service>' '    <type>_astrocave._tcp</type>' \
    "    <port>${web_port:-8080}</port>" '    <txt-record>path=/</txt-record>' '  </service>' '</service-group>' \
    | write_file /etc/avahi/services/astrocave.service 644
fi

# 3b. keep the system log across reboots (Raspberry Pi OS keeps it in RAM only), so a sudden reset
#     can be investigated afterwards; capped at 200 MB, written out every 10 s
printf '[Journal]\nStorage=persistent\nSystemMaxUse=200M\nSyncIntervalSec=10s\n' | write_file /etc/systemd/journald.conf.d/60-acave-persistent.conf 644
act install -d -m 2755 -g systemd-journal /var/log/journal
act systemctl restart systemd-journald

if [[ "$GPS_ONLY" == 0 ]]; then
  # a GPS plugged in after installation: udev starts acave-gps-hotplug.service, which runs this step (without it
  # a GPS plugged in after the install was not used until setup was run again by hand)
  write_file /usr/local/bin/acave-gps-setup 755 < <(printf '#!/bin/sh\nexec %q/setup.sh --gps-only --skip-packages\n' "$PHASE4_DIR")
  write_file /etc/systemd/system/acave-gps-hotplug.service 644 <"$PHASE4_DIR/systemd/acave-gps-hotplug.service"
  write_file /etc/udev/rules.d/71-acave-gps.rules 644 <"$PHASE4_DIR/systemd/71-acave-gps.rules"
  act udevadm control --reload
fi
gps_setup

# 4. https: the Pi's own certificate authority and a server certificate (tls/acave-tls), renewed daily if needed
write_file /usr/local/bin/acave-tls 755 <"$PHASE4_DIR/tls/acave-tls"
write_file /etc/systemd/system/acave-tls.service 644 <"$PHASE4_DIR/systemd/acave-tls.service"
write_file /etc/systemd/system/acave-tls.timer 644 <"$PHASE4_DIR/systemd/acave-tls.timer"
# the rig's name set on the page (acave_api/rigname.py) joins the certificate
write_file /etc/systemd/system/acave-tls-names.service 644 <"$PHASE4_DIR/systemd/acave-tls-names.service"
write_file /etc/systemd/system/acave-tls-names.path 644 <"$PHASE4_DIR/systemd/acave-tls-names.path"
act /usr/local/bin/acave-tls ensure || warn setup.tls_failed hint="the page stays on http; check: sudo acave-tls ensure"

# 5. updates from the page: a root helper re-checks the signed release before running its install.sh
write_file /usr/local/bin/acave-update 755 <"$PHASE4_DIR/update/acave-update"
write_file /etc/systemd/system/acave-update.service 644 <"$PHASE4_DIR/systemd/acave-update.service"
write_file /etc/systemd/system/acave-update.path 644 <"$PHASE4_DIR/systemd/acave-update.path"
# an install a reset cut short: phase 4 again at boot, and acave-api's files repaired once if it keeps failing
write_file /usr/local/bin/acave-filecheck 755 <"$PHASE4_DIR/update/acave-filecheck"
write_file /usr/local/bin/acave-install-check 755 <"$PHASE4_DIR/update/acave-install-check"
write_file /etc/systemd/system/acave-install-resume.service 644 <"$PHASE4_DIR/systemd/acave-install-resume.service"
write_file /etc/systemd/system/acave-api-repair.service 644 <"$PHASE4_DIR/systemd/acave-api-repair.service"

# the clock from the page's device, for a Pi in the field without internet or GPS time (clock/acave-clock)
write_file /usr/local/bin/acave-clock 755 <"$PHASE4_DIR/clock/acave-clock"
write_file /etc/systemd/system/acave-clock.service 644 <"$PHASE4_DIR/systemd/acave-clock.service"
write_file /etc/systemd/system/acave-clock.path 644 <"$PHASE4_DIR/systemd/acave-clock.path"
# the data drive chosen on the page (acave_api/diskprep.py): format if asked, fstab, mount, permissions
write_file /etc/systemd/system/acave-storage.service 644 <"$PHASE4_DIR/systemd/acave-storage.service"
write_file /etc/systemd/system/acave-storage.path 644 <"$PHASE4_DIR/systemd/acave-storage.path"
# settings imported from another rig (acave_api/settingsxfer.py): PHD2 profile, /etc/acave files if asked
write_file /etc/systemd/system/acave-settings.service 644 <"$PHASE4_DIR/systemd/acave-settings.service"
write_file /etc/systemd/system/acave-settings.path 644 <"$PHASE4_DIR/systemd/acave-settings.path"

# 6. systemd
write_file /etc/systemd/system/acave-api.service 644 <"$PHASE4_DIR/systemd/acave-api.service"
act systemctl daemon-reload
act systemctl enable acave-api.service acave-tls.service acave-install-resume.service
act sync   # every file above on the card before the service restarts
act systemctl enable --now acave-tls.timer acave-tls-names.path acave-update.path acave-clock.path acave-storage.path acave-settings.path
if [[ "$START" == 1 ]]; then
  act systemctl reset-failed acave-api.service || true   # a start limit hit during the copy must not refuse this start
  act systemctl restart acave-api.service
  if [[ "${ACAVE_INSTALLER:-0}" == 1 ]]; then info setup.started; else info setup.started hint="open https://$(hostname).local/ (or http://$(hostname).local:8080/) ; logs: journalctl -u acave-api"; fi
else
  info setup.done hint="start with: sudo systemctl start acave-api (or re-run with --start)"
fi
