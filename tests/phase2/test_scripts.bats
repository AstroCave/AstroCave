#!/usr/bin/env bats
# install-indi.sh and setup.sh dry runs against a fake Pi tree.
PHASE2="$(cd "$BATS_TEST_DIRNAME/../../phase2" && pwd)"

setup() {
  R="$BATS_TEST_TMPDIR/root"
  mkdir -p "$R"/{proc/device-tree,etc,.fixture}
  printf 'Raspberry Pi 4 Model B Rev 1.5\0' >"$R/proc/device-tree/model"
  printf 'MemTotal:        3884000 kB\n' >"$R/proc/meminfo"
  printf 'v2.0.9\nv2.1.7\nv2.1.10\nv2.1.9\nv2.2.0-rc1\n' >"$R/.fixture/indi_tags"
  printf 'v2.1.9\nv2.1.10\n' >"$R/.fixture/indi3_tags"
  touch "$R/.fixture/svbony_present"
}

@test "build_jobs scales with RAM and never exceeds CPUs" {
  source "$PHASE2/../phase1/lib/common.sh"
  source "$PHASE2/../phase1/lib/build.sh"
  [ "$(build_jobs 1900 4)" = 1 ]
  [ "$(build_jobs 3800 4)" = 2 ]
  [ "$(build_jobs 7800 4)" = 4 ]
  [ "$(build_jobs 7800 2)" = 2 ]
}

@test "latest resolves to the highest release tag (no release candidates)" {
  run "$PHASE2/install-indi.sh" --root "$R" --indi-ref latest
  [ "$status" -eq 0 ]
  [[ "$output" == *"indi=v2.1.10"* ]]
  [[ "$output" == *"jobs=2"* ]]                       # Pi 4 with 4 GB
  [[ "$output" == *"git clone -q --depth 1 --branch v2.1.10 https://github.com/indilib/indi.git"* ]]
  [[ "$output" == *"indi-3rdparty/libasi"* && "$output" == *"indi-3rdparty/indi-asi"* ]]
  [ "$(grep -c -- '-DFIX_WARNINGS=OFF' <<<"$output")" -eq 3 ]   # no -Werror for indi, libasi, indi-asi
  [[ "$output" == *"check /usr/bin/indi_svbony_powerbox"* && "$output" == *"check /usr/bin/indi_lx200am5"* ]]
  grep -qx 'indi=v2.1.10 3rdparty=v2.1.10' "$R/var/lib/acave/indi-build.state"
}

@test "default: INDI and indi-3rdparty both pinned to commits (fetched by id), never a newest tag" {
  run "$PHASE2/install-indi.sh" --root "$R"
  [ "$status" -eq 0 ]
  pin="$(sed -n 's/^INDI_PIN=//p' "$PHASE2/install-indi.sh")"
  [[ "$pin" =~ ^[0-9a-f]{40}$ ]]
  [[ "$output" == *"git -C /var/cache/acave/build/indi fetch -q --depth 1 origin $pin"* ]]
  [[ "$output" == *"git -C /var/cache/acave/build/indi checkout -q --force $pin"* ]]
  third="$(sed -n 's/^THIRD_PIN=\([0-9a-f]*\).*/\1/p' "$PHASE2/install-indi.sh")"
  [[ "$third" =~ ^[0-9a-f]{40}$ ]]
  [[ "$output" == *"git -C /var/cache/acave/build/indi-3rdparty checkout -q --force $third"* ]]
  [[ "$output" != *"--branch v2.1.10 https://github.com/indilib/indi-3rdparty.git"* ]]
  grep -qx "indi=$pin 3rdparty=$third" "$R/var/lib/acave/indi-build.state"
}

@test "2 GB Pi 4: one compile job and a temporary build swap file that is removed on exit" {
  printf 'MemTotal:        1888000 kB\n' >"$R/proc/meminfo"
  run "$PHASE2/install-indi.sh" --root "$R"
  [ "$status" -eq 0 ]
  [[ "$output" == *"jobs=1"* ]]
  [[ "$output" == *"swapon -p 10 /var/cache/acave/build.swap"* ]]
  [[ "$output" == *"swapoff /var/cache/acave/build.swap; rm -f /var/cache/acave/build.swap (on exit)"* ]]
}

@test "4 GB Pi 4: no build swap file" {
  run "$PHASE2/install-indi.sh" --root "$R"
  [ "$status" -eq 0 ]
  [[ "$output" != *"build.swap"* ]]
}

@test "a release without the SV241 driver is refused with a clear hint" {
  rm "$R/.fixture/svbony_present"
  run "$PHASE2/install-indi.sh" --root "$R" --indi-ref v2.0.9
  [ "$status" -eq 3 ]
  [[ "$output" == *indi.no_svbony_driver* && "$output" == *"#2311"* ]]
}

@test "AstroCave patches: applied to the INDI checkout before building, patch set recorded" {
  run "$PHASE2/install-indi.sh" --root "$R"
  [ "$status" -eq 0 ]
  [[ "$output" == *"git -C /var/cache/acave/build/indi apply --whitespace=nowarn"*"0001-lx200am5-show-custom-park.patch"* ]]
  [[ "$output" == *"0002-lx200am5-publish-status.patch"* ]]
  grep -q '^patches=0001-lx200am5-show-custom-park.patch,0002-lx200am5-publish-status.patch@[0-9a-f]\{12\}$' "$R/var/lib/acave/indi-patches.state"
}

@test "AstroCave patches changed on a built system: incremental rebuild and install, no fresh clone" {
  run "$PHASE2/install-indi.sh" --root "$R"
  mkdir -p "$R/var/cache/acave/build/indi/.git" "$R/var/cache/acave/build/build-indi"
  echo "patches=old" >"$R/var/lib/acave/indi-patches.state"
  run "$PHASE2/install-indi.sh" --root "$R"
  [ "$status" -eq 0 ]
  [[ "$output" == *"indi.patch_update"* ]]
  [[ "$output" == *"checkout -q --force $(sed -n 's/^INDI_PIN=//p' "$PHASE2/install-indi.sh")"* ]]
  [[ "$output" == *"cmake --build /var/cache/acave/build/build-indi -j"* ]]
  [[ "$output" == *"cmake --install /var/cache/acave/build/build-indi"* ]]
  [[ "$output" != *"git clone"* && "$output" != *"indi-3rdparty"* ]]
  run "$PHASE2/install-indi.sh" --root "$R"
  [[ "$output" == *indi.up_to_date* && "$output" != *patch_update* ]]
}

@test "second run with the same refs is a no-op" {
  run "$PHASE2/install-indi.sh" --root "$R"
  run "$PHASE2/install-indi.sh" --root "$R"
  [ "$status" -eq 0 ]; [[ "$output" == *indi.up_to_date* ]]
  [[ "$output" != *"git clone"* ]]
}

@test "setup.sh dry run: example config, udev rules, env file, units" {
  run "$PHASE2/setup.sh" --root "$R" --skip-build
  [ "$status" -eq 0 ]
  [[ "$output" == *setup.config_created* ]]
  grep -q 'SYMLINK+="zwo-mount"' "$R/etc/udev/rules.d/99-zz-acave.rules"
  grep -qx 'ACAVE_INDI_DRIVERS="indi_svbony_powerbox indi_asi_ccd indi_asi_focuser indi_asi_wheel indi_lx200am5 indi_asi_rotator"' "$R/etc/acave/indi.env"
  [ -f "$R/etc/systemd/system/acave-indi.service" ] && [ -f "$R/etc/systemd/system/acave-devices.service" ]
  [ -x "$R/usr/local/bin/acave-devices" ]
  grep -q 'ENV{ID_VENDOR_ID}=="1a86", ENV{ID_MODEL_ID}=="7523", SYMLINK+="svbony-powerbox"' "$R/etc/udev/rules.d/99-zz-acave.rules"
  [[ "$output" != *setup.powerbox_pinned* ]]
}

@test "setup.sh never overwrites an edited devices.toml" {
  mkdir -p "$R/etc/acave"
  sed 's/^usb_ids = \["1a86:7523"\]/udev_id_path = "platform-xhci-hcd.0-usb-0:1.4:1.0"/' \
    "$PHASE2/config/devices.toml.example" >"$R/etc/acave/devices.toml"
  run "$PHASE2/setup.sh" --root "$R" --skip-build
  [ "$status" -eq 0 ]
  grep -q 'platform-xhci-hcd.0-usb-0:1.4:1.0' "$R/etc/acave/devices.toml"
  grep -q 'usb-0:1.4:1.0", SYMLINK+="svbony-powerbox"' "$R/etc/udev/rules.d/99-zz-acave.rules"
  [[ "$output" == *setup.powerbox_pinned* ]]
}

@test "setup.sh rejects an invalid devices.toml" {
  mkdir -p "$R/etc/acave"
  printf '[powerbox]\ndc_on = [9]\n' >"$R/etc/acave/devices.toml"
  run "$PHASE2/setup.sh" --root "$R" --skip-build
  [ "$status" -eq 2 ]
}
