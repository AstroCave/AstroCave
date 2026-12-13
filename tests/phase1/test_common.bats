#!/usr/bin/env bats
load helpers

setup() {
  source "$PHASE1/lib/common.sh"
  ACAVE_ROOT="$BATS_TEST_TMPDIR/root"; mkdir -p "$ACAVE_ROOT/etc"
}

@test "set_block appends once and is idempotent" {
  printf 'keep me\n' >"$ACAVE_ROOT/etc/x.conf"
  printf 'a=1\n' | set_block /etc/x.conf
  printf 'a=1\n' | set_block /etc/x.conf
  [ "$(grep -c 'acave managed block >>>' "$ACAVE_ROOT/etc/x.conf")" -eq 1 ]
  grep -qx 'keep me' "$ACAVE_ROOT/etc/x.conf"
  grep -qx 'a=1' "$ACAVE_ROOT/etc/x.conf"
}

@test "set_block replaces the previous block content" {
  printf 'a=1\n' | set_block /etc/x.conf
  printf 'a=2\n' | set_block /etc/x.conf
  ! grep -qx 'a=1' "$ACAVE_ROOT/etc/x.conf"
  grep -qx 'a=2' "$ACAVE_ROOT/etc/x.conf"
}

@test "append_cmdline_arg adds once, updates the value, keeps a single line" {
  printf 'console=tty1 root=PARTUUID=x rootwait\n' >"$ACAVE_ROOT/etc/cmdline.txt"
  append_cmdline_arg /etc/cmdline.txt usbcore.usbfs_memory_mb=256
  append_cmdline_arg /etc/cmdline.txt usbcore.usbfs_memory_mb=256
  [ "$(grep -o 'usbcore.usbfs_memory_mb' "$ACAVE_ROOT/etc/cmdline.txt" | wc -l | tr -d ' ')" -eq 1 ]
  append_cmdline_arg /etc/cmdline.txt usbcore.usbfs_memory_mb=512
  grep -q 'usbcore.usbfs_memory_mb=512' "$ACAVE_ROOT/etc/cmdline.txt"
  ! grep -q 'usbfs_memory_mb=256' "$ACAVE_ROOT/etc/cmdline.txt"
  [ "$(wc -l <"$ACAVE_ROOT/etc/cmdline.txt" | tr -d ' ')" -eq 1 ]
  grep -q '^console=tty1 root=PARTUUID=x rootwait' "$ACAVE_ROOT/etc/cmdline.txt"
}

@test "load_config rejects unknown keys and malformed lines" {
  printf 'ACAVE_HOSTNAME=x\nBOGUS_KEY=1\n' >"$BATS_TEST_TMPDIR/c1"
  run load_config "$BATS_TEST_TMPDIR/c1"
  [ "$status" -eq 2 ]; [[ "$output" == *config.unknown_key* ]]
  printf 'echo hacked\n' >"$BATS_TEST_TMPDIR/c2"
  run load_config "$BATS_TEST_TMPDIR/c2"
  [ "$status" -eq 2 ]; [[ "$output" == *config.bad_line* ]]
}

@test "the example config loads cleanly" {
  load_config "$PHASE1/config/acave.conf.example"
  [ "$SERVICE_USER" = acave ]
  [ "$DATA_MOUNT" = /srv/acave/data ]
}

@test "set_block top: prepends, replaces in place on re-run, keeps the rest" {
  printf '[global]\nx=1\n' >"$ACAVE_ROOT/etc/t.conf"
  printf 'inc=a\n' | set_block /etc/t.conf top
  printf 'inc=b\n' | set_block /etc/t.conf top
  [ "$(head -2 "$ACAVE_ROOT/etc/t.conf" | tail -1)" = "inc=b" ]
  [ "$(grep -c 'acave managed block >>>' "$ACAVE_ROOT/etc/t.conf")" -eq 1 ]
  grep -q '^\[global\]' "$ACAVE_ROOT/etc/t.conf"
}

@test "act logs the real command line when it fails" {
  DRY_RUN=0
  run act false --some-arg
  [ "$status" -ne 0 ]
  [[ "$output" == *'act.failed rc=1 cmd="false --some-arg"'* ]]
}
