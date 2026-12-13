#!/usr/bin/env bats
# phase 3 install/setup dry runs against a fake Pi tree.
PHASE3="$(cd "$BATS_TEST_DIRNAME/../../phase3" && pwd)"

setup() {
  R="$BATS_TEST_TMPDIR/root"
  mkdir -p "$R"/{proc/device-tree,etc,.fixture}
  printf 'Raspberry Pi 4 Model B Rev 1.1\0' >"$R/proc/device-tree/model"
  printf 'MemTotal:        1888000 kB\n' >"$R/proc/meminfo"
  printf 'v2.6.12\nv2.6.14\nv2.6.13\nv2.7.0-dev1\n' >"$R/.fixture/phd2_tags"
}

@test "install-phd2: latest release, system INDI, open-source only, 1 job + build swap on 2 GB" {
  run "$PHASE3/install-phd2.sh" --root "$R"
  [ "$status" -eq 0 ]
  [[ "$output" == *"ref=v2.6.14"* && "$output" == *"jobs=1"* ]]
  [[ "$output" == *"-DUSE_SYSTEM_LIBINDI=1"* && "$output" == *"-DOPENSOURCE_ONLY=1"* ]]
  [[ "$output" == *"xvfb"* && "$output" == *"libwxgtk3.2-dev"* ]]
  [[ "$output" != *"libindi-dev"* ]]
  [[ "$output" == *"swapon -p 10"* ]]
  grep -qx 'phd2=v2.6.14' "$R/var/lib/acave/phd2-build.state"
  run "$PHASE3/install-phd2.sh" --root "$R"
  [[ "$output" == *"phd2.up_to_date"* ]]
}

@test "install-astap: picks the aarch64 CLI and the chosen database, rejects bad --db" {
  run "$PHASE3/install-astap.sh" --root "$R" --db d50
  [ "$status" -eq 0 ]
  [[ "$output" == *"astap_command-line_version_Linux_aarch64.zip"* && "$output" == *"d50_star_database.deb"* ]]
  run "$PHASE3/install-astap.sh" --root "$R" --db d99
  [ "$status" -eq 2 ]
}

@test "setup: config, tools, PHD2 profile via phd2 -l as acave, systemd unit" {
  run "$PHASE3/setup.sh" --root "$R" --skip-build --skip-astap
  [ "$status" -eq 0 ]
  [ -f "$R/etc/acave/guiding.toml" ]
  [ -x "$R/usr/local/bin/acave-guide" ] && [ -x "$R/usr/local/bin/acave-solve" ]
  head -1 "$R/var/lib/acave/acave-phd2-profile.txt" | grep -qx 'PHD Config 1'
  [[ "$output" == *"runuser -u acave -- env HOME=/var/lib/acave xvfb-run -a /usr/bin/phd2 -i 1 -l"* ]]
  grep -q 'xvfb-run' "$R/etc/systemd/system/acave-phd2.service"
  grep -q 'nolisten tcp' "$R/etc/systemd/system/acave-phd2.service"
}

@test "setup keeps an existing PHD2 config unless --reset-profile" {
  mkdir -p "$R/var/lib/acave" && touch "$R/var/lib/acave/.PHDGuidingV2"
  run "$PHASE3/setup.sh" --root "$R" --skip-build --skip-astap
  [[ "$output" == *"setup.phd2_profile_kept"* && "$output" != *"phd2 -i 1 -l"* ]]
  run "$PHASE3/setup.sh" --root "$R" --skip-build --skip-astap --reset-profile --profile simulator
  [[ "$output" == *"phd2 -i 1 -l"* ]]
  grep -q $'^/currentProfile\t3\t2$' "$R/var/lib/acave/acave-phd2-profile.txt"
}

@test "setup never overwrites an edited guiding.toml and rejects a broken one" {
  mkdir -p "$R/etc/acave" && printf '[guide]\nfocal_length_mm = 240\n' >"$R/etc/acave/guiding.toml"
  run "$PHASE3/setup.sh" --root "$R" --skip-build --skip-astap
  [ "$status" -eq 0 ]
  grep -q 'focal_length_mm = 240' "$R/etc/acave/guiding.toml"
  grep -q $'^/profile/1/frame/focalLength\t3\t240$' "$R/var/lib/acave/acave-phd2-profile.txt"
  printf '[guide]\nfocal = 1\n' >"$R/etc/acave/guiding.toml"
  run "$PHASE3/setup.sh" --root "$R" --skip-build --skip-astap --reset-profile
  [ "$status" -eq 2 ]
}

@test "install-astap: a PC (x86_64) downloads ASTAP's amd64 build" {
  R="$BATS_TEST_TMPDIR/root"; mkdir -p "$R"
  ASTAP_ARCH=x86_64 run "$BATS_TEST_DIRNAME/../../phase3/install-astap.sh" --root "$R"
  [ "$status" -eq 0 ]
  [[ "$output" == *"astap_command-line_version_Linux_amd64.zip"* ]]
}
