#!/usr/bin/env bats
# acave-netfallback with one or two Wi-Fi adapters, against a fake nmcli.
load helpers

setup() {
  F="$BATS_TEST_TMPDIR"; mkdir -p "$F/bin" "$F/sys"
  export FAKE="$F" PATH="$F/bin:$PATH" ACAVE_SYS_NET="$F/sys"
  : >"$F/active"; : >"$F/log"
  printf 'HomeNet\n' >"$F/visible"
  cat >"$F/bin/logger" <<'SH'
#!/usr/bin/env bash
SH
  cat >"$F/bin/nmcli" <<'SH'
#!/usr/bin/env bash
# state: $FAKE/devs (wifi devices), $FAKE/active (NAME:DEVICE lines), $FAKE/visible (SSIDs in range)
a="$*"
case "$a" in
  "-t -f DEVICE,TYPE device") sed 's/$/:wifi/' "$FAKE/devs"; echo "eth0:ethernet" ;;
  "-t -f NAME,DEVICE connection show --active") cat "$FAKE/active" ;;
  "-t -f NAME,TYPE connection show") printf 'acave-hotspot:802-11-wireless\nHome:802-11-wireless\nWired connection 1:802-3-ethernet\n' ;;
  "-g 802-11-wireless.ssid connection show Home") echo HomeNet ;;
  "-t -f SSID device wifi list ifname "*) cat "$FAKE/visible" ;;
  "connection up "*" ifname "*)
    name="${a#connection up }"; name="${name% ifname *}"; dev="${a##* ifname }"
    grep -v -e "^$name:" -e ":$dev\$" "$FAKE/active" >"$FAKE/a2" || true; mv "$FAKE/a2" "$FAKE/active"
    echo "$name:$dev" >>"$FAKE/active"; echo "up $name $dev" >>"$FAKE/log" ;;
  "connection down "*)
    name="${a#connection down }"; grep -v "^$name:" "$FAKE/active" >"$FAKE/a2" || true; mv "$FAKE/a2" "$FAKE/active"
    echo "down $name" >>"$FAKE/log" ;;
  *) echo "fake nmcli: unexpected: $a" >&2; exit 9 ;;
esac
SH
  chmod +x "$F/bin/nmcli" "$F/bin/logger"
  mkdir -p "$F/sys/wlan0/device" "$F/sys/wlan1/device" "$F/drivers/brcmfmac" "$F/drivers/rt2800usb"
  ln -s "$F/drivers/brcmfmac" "$F/sys/wlan0/device/driver"
  ln -s "$F/drivers/rt2800usb" "$F/sys/wlan1/device/driver"
}

run_fb() { run "$PHASE1/templates/acave-netfallback.sh"; [ "$status" -eq 0 ] || { echo "$output"; return 1; }; }

@test "one adapter: hotspot when nothing is connected, known network when in range" {
  echo wlan0 >"$FAKE/devs"; : >"$FAKE/visible"
  run_fb
  grep -qx 'acave-hotspot:wlan0' "$FAKE/active"
  printf 'HomeNet\n' >"$FAKE/visible"
  run_fb
  grep -qx 'Home:wlan0' "$FAKE/active"
}

@test "two adapters: hotspot on the built-in one, home Wi-Fi on the extra one" {
  printf 'wlan1\nwlan0\n' >"$FAKE/devs"   # the USB adapter listed first
  run_fb
  grep -qx 'acave-hotspot:wlan0' "$FAKE/active"
  grep -qx 'Home:wlan1' "$FAKE/active"
  : >"$FAKE/log"; run_fb
  [ ! -s "$FAKE/log" ]   # nothing to change
}

@test "two adapters: home Wi-Fi on the built-in one is moved so the hotspot comes back" {
  printf 'wlan0\nwlan1\n' >"$FAKE/devs"; echo 'Home:wlan0' >"$FAKE/active"
  run_fb
  grep -qx 'Home:wlan1' "$FAKE/active"
  grep -qx 'acave-hotspot:wlan0' "$FAKE/active"
}

@test "two adapters: no known network in range keeps just the hotspot" {
  printf 'wlan0\nwlan1\n' >"$FAKE/devs"; : >"$FAKE/visible"
  run_fb
  [ "$(cat "$FAKE/active")" = 'acave-hotspot:wlan0' ]
}
