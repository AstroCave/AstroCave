#!/usr/bin/env bash
# shellcheck disable=SC2034  # globals shared with sourced libraries
# AstroCave phase 2: device layer. Builds INDI (unless --skip-build), installs acave-devices,
# writes udev rules and systemd units, and starts indiserver.
set -Eeuo pipefail
PHASE2_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$PHASE2_DIR/../phase1/lib/common.sh"

SKIP_BUILD=0 START=0 BUILD_ARGS=()
CONFIG=/etc/acave/devices.toml
while (($#)); do
  case "$1" in
    --skip-build) SKIP_BUILD=1 ;;
    --start) START=1 ;;
    --config) CONFIG="$2"; shift ;;
    --indi-ref|--3rdparty-ref|--jobs) BUILD_ARGS+=("$1" "$2"); shift ;;
    --rebuild) BUILD_ARGS+=("$1") ;;
    --dry-run) DRY_RUN=1; BUILD_ARGS+=(--dry-run) ;;
    --root) ACAVE_ROOT="$(cd "$2" && pwd)"; DRY_RUN=1; BUILD_ARGS+=(--root "$2"); shift ;;
    --log-json) ACAVE_LOG_JSON=1; BUILD_ARGS+=(--log-json) ;;
    -h|--help) echo "Usage: sudo $0 [--skip-build] [--start] [--config FILE] [--indi-ref REF] [--jobs N] [--rebuild] [--dry-run]"; exit 0 ;;
    *) ACAVE_EXIT=2 die args.unknown arg="$1" ;;
  esac; shift
done
require_root

# python3 -m acave_devices from the repo copy, without installing anything into site-packages
devices() {
  local cfg; cfg="$(p "$CONFIG")"
  [[ -f "$cfg" ]] || cfg="$PHASE2_DIR/config/devices.toml.example"   # dry run before the config exists
  PYTHONPATH="$PHASE2_DIR" python3 -m acave_devices --config "$cfg" "$@"
}

# 1. INDI build
if [[ "$SKIP_BUILD" == 0 ]]; then "$PHASE2_DIR/install-indi.sh" "${BUILD_ARGS[@]}"; else info setup.build_skipped; fi

# 2. configuration (never overwrite an edited file)
if [[ ! -f "$(p "$CONFIG")" ]]; then
  write_file "$CONFIG" 644 <"$PHASE2_DIR/config/devices.toml.example"
  if [[ "${ACAVE_INSTALLER:-0}" == 1 ]]; then info setup.config_created file="$CONFIG" note="set from the web page's first-run setup"
  else warn setup.config_created file="$CONFIG" hint="edit it (device prefixes, SV241 udev pin), then re-run"; fi
fi
drivers="$(devices drivers)" || ACAVE_EXIT=2 die setup.bad_config file="$CONFIG"
info setup.drivers drivers="\"$drivers\""

# 3. acave-devices tool
act install -d -m 755 /opt/acave/phase2
act cp -R "$PHASE2_DIR/acave_devices" /opt/acave/phase2/
printf '#!/bin/sh\nPYTHONPATH=/opt/acave/phase2 exec python3 -m acave_devices "$@"\n' | write_file /usr/local/bin/acave-devices 755

# 4. udev rules (sort after libasi's 99-asi.rules so our 0660 permissions win)
devices udev-rules | write_file /etc/udev/rules.d/99-zz-acave.rules 644
act udevadm control --reload
act udevadm trigger --subsystem-match=tty --subsystem-match=usb
grep -q 'usb-0:.*svbony-powerbox' "$(p /etc/udev/rules.d/99-zz-acave.rules)" 2>/dev/null \
  && warn setup.powerbox_pinned hint="the power box is pinned to one USB socket (powerbox.udev_id_path): delete that line in $CONFIG so it is found on any socket"

# 5. systemd
indi_files() { { cat "$(p /etc/acave/indi.env)" "$(p /etc/systemd/system/acave-indi.service)" 2>/dev/null || true; } | cksum; }
indi_before="$(indi_files)"
printf 'ACAVE_INDI_DRIVERS="%s"\n' "$drivers" | write_file /etc/acave/indi.env 644
write_file /etc/systemd/system/acave-indi.service 644 <"$PHASE2_DIR/systemd/acave-indi.service"
write_file /etc/systemd/system/acave-devices.service 644 <"$PHASE2_DIR/systemd/acave-devices.service"
# the web page's setup proposes device configurations; this root unit validates and installs them
write_file /etc/systemd/system/acave-devices-apply.path 644 <"$PHASE2_DIR/systemd/acave-devices-apply.path"
write_file /etc/systemd/system/acave-devices-apply.service 644 <"$PHASE2_DIR/systemd/acave-devices-apply.service"
act systemctl daemon-reload
act systemctl enable acave-indi.service acave-devices.service
act systemctl enable --now acave-devices-apply.path
if [[ "$START" == 1 ]]; then
  # Restarting indiserver closes the power box's serial port, which reboots the box's controller and drops
  # every output and USB port for a moment: only when its drivers or unit changed, or it is not running.
  if [[ "$DRY_RUN" == 1 || "$indi_before" != "$(indi_files)" ]] || ! systemctl is-active --quiet acave-indi.service; then
    act systemctl restart acave-indi.service
  else
    info setup.indi_kept note="drivers unchanged: indiserver keeps running (no power box reset)"
  fi
  act systemctl restart acave-devices.service
  if [[ "${ACAVE_INSTALLER:-0}" == 1 ]]; then info setup.started; else info setup.started hint="check: acave-devices status; journalctl -u acave-devices"; fi
else
  info setup.done hint="start with: sudo systemctl start acave-indi acave-devices (or re-run with --start)"
fi
