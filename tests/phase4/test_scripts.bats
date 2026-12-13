#!/usr/bin/env bats
# phase 4 setup dry runs against a fake Pi tree.
PHASE4="$(cd "$BATS_TEST_DIRNAME/../../phase4" && pwd)"

setup() {
  R="$BATS_TEST_TMPDIR/root"
  mkdir -p "$R"/{proc/device-tree,etc/acave,opt/acave/phase2/acave_devices}
  printf 'Raspberry Pi 4 Model B Rev 1.1\0' >"$R/proc/device-tree/model"
}

@test "setup: Debian packages, config 640 for the service group, unit installed" {
  run "$PHASE4/setup.sh" --root "$R"
  [ "$status" -eq 0 ]
  [[ "$output" == *"python3-fastapi python3-uvicorn python3-websockets"* ]]
  [[ "$output" == *"chgrp acave /etc/acave/api.toml"* ]]
  grep -q 'home_is_safe = false' "$R/etc/acave/api.toml"
  grep -q 'ExecStart=/usr/bin/python3 -m acave_api' "$R/etc/systemd/system/acave-api.service"
  grep -q 'PYTHONPATH=/opt/acave/phase4:/opt/acave/phase2' "$R/usr/local/bin/acave-api"
}

@test "setup: keeps an edited config" {
  printf '[server]\nport = 9090\n' >"$R/etc/acave/api.toml"
  run "$PHASE4/setup.sh" --root "$R" --skip-packages
  [ "$status" -eq 0 ]
  grep -q 'port = 9090' "$R/etc/acave/api.toml"
  [[ "$output" == *"setup.packages_skipped"* ]]
}

@test "setup: unknown option exits 2" {
  run "$PHASE4/setup.sh" --root "$R" --bogus
  [ "$status" -eq 2 ]
}

@test "setup: a USB GPS gets gpsd, locked to that one device (no USB auto-detection)" {
  mkdir -p "$R/dev/serial/by-id"
  touch "$R/dev/serial/by-id/usb-1a86_USB_Serial-if00-port0" \
        "$R/dev/serial/by-id/usb-u-blox_AG_-_www.u-blox.com_u-blox_7_-_GPS_GNSS_Receiver-if00"
  run "$PHASE4/setup.sh" --root "$R" --skip-packages
  [ "$status" -eq 0 ]
  grep -qx 'USBAUTO="false"' "$R/etc/default/gpsd"
  grep -qx 'DEVICES="/dev/serial/by-id/usb-u-blox_AG_-_www.u-blox.com_u-blox_7_-_GPS_GNSS_Receiver-if00"' "$R/etc/default/gpsd"
  [[ "$output" == *"force-confold gpsd"* && "$output" == *"systemctl restart gpsd.service"* ]]
  grep -q '^refclock SHM 0 refid GPS' "$R/etc/chrony/conf.d/acave-gps.conf"
  grep -q '^makestep 1 -1' "$R/etc/chrony/conf.d/acave-gps.conf"
  [[ "$output" == *"install --no-upgrade -y -q --no-install-recommends chrony"* && "$output" == *"systemctl restart chrony.service"* ]]
}

@test "setup: a second run with the same GPS settings restarts neither gpsd nor chrony (an update)" {
  mkdir -p "$R/dev/serial/by-id"
  touch "$R/dev/serial/by-id/usb-u-blox_AG_-_www.u-blox.com_u-blox_7_-_GPS_GNSS_Receiver-if00"
  run "$PHASE4/setup.sh" --root "$R" --skip-packages
  [ "$status" -eq 0 ]
  run "$PHASE4/setup.sh" --root "$R" --skip-packages
  [ "$status" -eq 0 ]
  [[ "$output" != *"systemctl restart gpsd.service"* && "$output" != *"systemctl restart chrony.service"* ]]
  [[ "$output" == *"setup.gps"* ]]
}

@test "setup --gps-only: a GPS plugged in later gets gpsd, and nothing else is touched" {
  mkdir -p "$R/dev/serial/by-id"
  touch "$R/dev/serial/by-id/usb-u-blox_AG_-_www.u-blox.com_u-blox_7_-_GPS_GNSS_Receiver-if00"
  run "$PHASE4/setup.sh" --root "$R" --gps-only --skip-packages
  [ "$status" -eq 0 ]
  grep -qx 'DEVICES="/dev/serial/by-id/usb-u-blox_AG_-_www.u-blox.com_u-blox_7_-_GPS_GNSS_Receiver-if00"' "$R/etc/default/gpsd"
  [[ "$output" == *"setup.gps"* ]]
  [ ! -e "$R/etc/systemd/system/acave-api.service" ]           # the rest of setup did not run
  [[ "$output" != *"systemd-journald"* ]]
}

@test "setup: installs the GPS hot-plug rule and its helper" {
  run "$PHASE4/setup.sh" --root "$R" --skip-packages
  [ "$status" -eq 0 ]
  grep -q 'acave-gps-hotplug.service' "$R/etc/udev/rules.d/71-acave-gps.rules"
  grep -q -- '--gps-only' "$R/usr/local/bin/acave-gps-setup"
  [ -f "$R/etc/systemd/system/acave-gps-hotplug.service" ]
  [ -f "$R/etc/systemd/system/acave-storage.path" ]
}

@test "setup: no GPS, no gpsd" {
  run "$PHASE4/setup.sh" --root "$R" --skip-packages
  [ "$status" -eq 0 ]
  [ ! -e "$R/etc/default/gpsd" ]
  [ ! -e "$R/etc/chrony/conf.d/acave-gps.conf" ]
  [[ "$output" == *"setup.no_gps"* && "$output" != *"gpsd"*"install"* ]]
}

@test "setup: announces the rig on the local network for AstroCave Processing" {
  run "$PHASE4/setup.sh" --root "$R" --skip-packages
  [ "$status" -eq 0 ]
  grep -q "<type>_astrocave._tcp</type>" "$R/etc/avahi/services/astrocave.service"
  grep -q "<port>8080</port>" "$R/etc/avahi/services/astrocave.service"
}

@test "setup: the announcement carries the configured port" {
  mkdir -p "$R/etc/acave"; printf '[server]\nport = 9090\n' >"$R/etc/acave/api.toml"
  run "$PHASE4/setup.sh" --root "$R" --skip-packages
  grep -q "<port>9090</port>" "$R/etc/avahi/services/astrocave.service"
}

@test "setup: installs the reset-recovery helpers, and acave-api stops after repeated failures" {
  run "$PHASE4/setup.sh" --root "$R" --skip-packages
  [ "$status" -eq 0 ]
  [ -x "$R/usr/local/bin/acave-filecheck" ] && [ -x "$R/usr/local/bin/acave-install-check" ]
  grep -q "ConditionPathExists=/var/lib/acave/install.pending" "$R/etc/systemd/system/acave-install-resume.service"
  grep -q "acave-install-check repair" "$R/etc/systemd/system/acave-api-repair.service"
  grep -q "^OnFailure=acave-api-repair.service" "$R/etc/systemd/system/acave-api.service"
  grep -q "^StartLimitBurst=" "$R/etc/systemd/system/acave-api.service"
}
