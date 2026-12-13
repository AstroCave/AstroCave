#!/usr/bin/env bats
# Image tooling: only allow-listed files ship; seal removes this Pi's identity; first boot makes a new one.
TOP="$(cd "$BATS_TEST_DIRNAME/../.." && pwd)"

setup() { T="$BATS_TEST_TMPDIR"; }

@test "stage copies the allow-list only, never the research material or tests" {
  run "$TOP/image/stage.sh" "$T/src"
  [ "$status" -eq 0 ]
  [ -f "$T/src/phase4/acave_api/app.py" ] && [ -f "$T/src/image/firstboot/acave-firstboot.sh" ]
  [ -z "$(find "$T/src" -iname '*asiair*' -o -name '*.zip' -o -name evidence -o -name tests -o -name __pycache__)" ]
  [ ! -e "$T/src/image/seal.sh" ]
}

@test "check-staged refuses research files, keys and filled-in Wi-Fi passwords" {
  mkdir -p "$T/a/phase1/templates" "$T/b" "$T/c"
  printf 'psk=@@PSK@@\n' >"$T/a/phase1/templates/acave-hotspot.nmconnection"
  run "$TOP/image/check-staged.sh" "$T/a"; [ "$status" -eq 0 ]
  touch "$T/b/ASIAIR-notes.md" "$T/b/x.zip" "$T/b/my_private.pem"
  run "$TOP/image/check-staged.sh" "$T/b"; [ "$status" -eq 1 ]
  [[ "$output" == *ASIAIR-notes.md* && "$output" == *x.zip* && "$output" == *my_private.pem* ]]
  printf 'psk=secret123\n' >"$T/c/acave-hotspot.nmconnection"; touch "$T/c/Home.nmconnection"
  run "$TOP/image/check-staged.sh" "$T/c"; [ "$status" -eq 1 ]
  [[ "$output" == *acave-hotspot.nmconnection* && "$output" == *Home.nmconnection* ]]
}

golden() {   # a fake set-up Pi under $R
  R="$T/root"
  mkdir -p "$R/etc/NetworkManager/system-connections" "$R/etc/ssh" "$R/etc/acave" "$R/var/lib/acave/.codex" \
    "$R/srv/acave/data/Autorun" "$R/home/owner/ACave" "$R/var/lib/samba/private" "$R/var/lib/dbus" "$R/var/log" \
    "$R/boot/firmware" "$R/proc/device-tree"
  printf 'id=acave-hotspot\nuuid=1111\nssid=ACave-1234\npsk=oldpassphrase\n' >"$R/etc/NetworkManager/system-connections/acave-hotspot.nmconnection"
  printf 'psk=homewifi\n' >"$R/etc/NetworkManager/system-connections/Home.nmconnection"
  touch "$R/etc/ssh/ssh_host_ed25519_key" "$R/etc/acave/hotspot.psk" "$R/etc/acave/api.toml" "$R/etc/acave/acave.conf" \
    "$R/var/lib/acave/mount-park.json" "$R/var/lib/acave/.codex/auth.json" "$R/srv/acave/data/Autorun/m31.fit" \
    "$R/home/owner/ACave/ASIAIR.zip" "$R/home/owner/.bash_history" "$R/var/lib/samba/private/passdb.tdb" \
    "$R/var/lib/dbus/machine-id" "$R/boot/firmware/config.txt"
  echo abcdef0123456789 >"$R/etc/machine-id"
  printf '10000000a1b2c3d4\0' >"$R/proc/device-tree/serial-number"
  printf '127.0.0.1 localhost\n127.0.1.1 pier1\n' >"$R/etc/hosts"
}

@test "seal refuses without the explicit confirmation" {
  "$TOP/image/stage.sh" "$T/src" >/dev/null
  run "$TOP/image/seal.sh" --source "$T/src" --dry-run
  [ "$status" -eq 2 ]
  [[ "$output" == *seal.not_confirmed* ]]
}

@test "seal removes this Pi's secrets and data and arranges first boot" {
  golden; "$TOP/image/stage.sh" "$T/src" >/dev/null
  run "$TOP/image/seal.sh" --source "$T/src" --yes-wipe-this-pi --root "$R" --remove-user owner
  [ "$status" -eq 0 ]
  kf="$R/etc/NetworkManager/system-connections/acave-hotspot.nmconnection"
  grep -qx 'psk=@@FIRSTBOOT@@' "$kf"; ! grep -q oldpassphrase "$kf"
  # the dry run prints what it deletes on a real Pi
  [[ "$output" == *"rm -f $R/etc/NetworkManager/system-connections/Home.nmconnection"* ]]
  [[ "$output" == *"rm -f $R/etc/ssh/ssh_host_ed25519_key"* ]]
  [[ "$output" == *"find $R/var/lib/acave -mindepth 1 -delete"* ]]
  [[ "$output" == *"find $R/srv/acave/data -mindepth 1 -delete"* ]]
  [[ "$output" == *"rm -rf $R/home/owner/ACave"* ]]
  [[ "$output" == *"userdel -r owner"* ]]
  [[ "$output" == *"truncate -s 0 $R/etc/machine-id"* ]]
  [[ "$output" == *"rm -f $R/etc/acave/api.toml"*"$R/etc/acave/acave.conf"* ]]
  [ -f "$R/etc/acave/firstboot-pending" ]
  [ -f "$R/etc/systemd/system/acave-firstboot.service" ]
  [[ "$output" == *"systemctl enable acave-firstboot.service"* ]]
}

@test "first boot: own hostname, hotspot passphrase and card note; runs once" {
  golden
  printf 'id=acave-hotspot\nuuid=1111\nssid=ACave-SETUP\npsk=@@FIRSTBOOT@@\n' >"$R/etc/NetworkManager/system-connections/acave-hotspot.nmconnection"
  rm "$R/etc/ssh/ssh_host_ed25519_key"; echo sealed >"$R/etc/acave/firstboot-pending"
  export ACAVE_ROOT="$R" DRY_RUN=1 ACAVE_SRC="$TOP" ACAVE_FIRSTBOOT_SETUP=0
  run "$TOP/image/firstboot/acave-firstboot.sh"
  [ "$status" -eq 0 ]
  kf="$R/etc/NetworkManager/system-connections/acave-hotspot.nmconnection"
  grep -qx 'ssid=ACave-C3D4' "$kf"
  psk="$(sed -n 's/^psk=//p' "$kf")"
  [ "${#psk}" -eq 16 ] && [ "$psk" != "@@FIRSTBOOT@@" ]
  ! grep -qx 'uuid=1111' "$kf"
  [ "$(cat "$R/etc/acave/hotspot.psk")" = "$psk" ]
  grep -q "passphrase: $psk" "$R/boot/firmware/astrocave.txt"
  grep -q 'http://astrocave-c3d4.local:8080/' "$R/boot/firmware/astrocave.txt"
  grep -qx '127.0.1.1 astrocave-c3d4' "$R/etc/hosts"
  [[ "$output" == *"hostnamectl set-hostname astrocave-c3d4"* && "$output" == *"ssh-keygen -A"* ]]
  [[ "$output" == *"rm -f $R/etc/acave/firstboot-pending"* ]]
  grep -q '"pending": true' "$R/var/lib/acave/setup.json"
  rm "$R/etc/acave/firstboot-pending"
  run "$TOP/image/firstboot/acave-firstboot.sh"
  [[ "$output" == *firstboot.not_pending* ]]
}
