#!/usr/bin/env bats
# An install a reset cut short is finished at boot (phase 4 only, once), and a
# crash-looping acave-api gets its files reinstalled from the last package once per boot.
TOOL="$(cd "$BATS_TEST_DIRNAME/../../phase4/update" && pwd)/acave-install-check"

setup() {
  S="$BATS_TEST_TMPDIR/state"; PKG="$BATS_TEST_TMPDIR/astrocave-9.9.9"; BIN="$BATS_TEST_TMPDIR/bin"
  mkdir -p "$S" "$PKG/phase4" "$BIN"
  export ACAVE_STATE_DIR="$S" ACAVE_INSTALL_LOG="$BATS_TEST_TMPDIR/install.log" ACAVE_LOCK="$BATS_TEST_TMPDIR/lock"
  printf '#!/bin/sh\necho "setup.sh $*" >>"%s/calls"\nexit ${SETUP_RC:-0}\n' "$BATS_TEST_TMPDIR" >"$PKG/phase4/setup.sh"
  printf '#!/bin/sh\n[ "$1 $2" = "is-active --quiet" ] && exit ${INSTALL_RUNNING:-1}\necho "systemctl $*" >>"%s/calls"\n' \
    "$BATS_TEST_TMPDIR" >"$BIN/systemctl"
  printf '#!/bin/sh\nexit 0\n' >"$BIN/flock"
  chmod +x "$PKG/phase4/setup.sh" "$BIN/systemctl" "$BIN/flock"
  export PATH="$BIN:$PATH"
}

@test "boot: no marker, nothing happens" {
  run "$TOOL" boot
  [ "$status" -eq 0 ]
  [ ! -e "$BATS_TEST_TMPDIR/calls" ]
}

@test "boot: an unfinished install runs phase 4 again once and records it" {
  printf 'phase1 9.9.9\nphase2 9.9.9\nphase3 9.9.9\n' >"$S/install.state"
  echo "$PKG 9.9.9" >"$S/install.pending"
  run "$TOOL" boot
  [ "$status" -eq 0 ]
  grep -q -- "setup.sh --skip-packages" "$BATS_TEST_TMPDIR/calls"
  grep -qx "phase4 9.9.9" "$S/install.state"
  [ ! -e "$S/install.pending" ] && [ ! -e "$S/install.pending.tried" ]
}

@test "boot: phases 1-3 unfinished are left to the user, never run here" {
  printf 'phase1 9.9.9\n' >"$S/install.state"
  echo "$PKG 9.9.9" >"$S/install.pending"
  run "$TOOL" boot
  [ "$status" -eq 0 ]
  [ ! -e "$BATS_TEST_TMPDIR/calls" ]
  grep -q "phase2 of 9.9.9 did not finish" "$ACAVE_INSTALL_LOG"
}

@test "boot: a failed phase 4 is not retried at the next boot" {
  printf 'phase1 9.9.9\nphase2 9.9.9\nphase3 9.9.9\n' >"$S/install.state"
  echo "$PKG 9.9.9" >"$S/install.pending"
  SETUP_RC=1 run "$TOOL" boot
  [ -e "$S/install.pending.tried" ] && [ ! -e "$S/install.pending" ]
  ! grep -q "^phase4" "$S/install.state"
}

@test "repair: reinstalls once per boot, then starts acave-api" {
  echo "$PKG 9.9.9" >"$S/install.source"
  run "$TOOL" repair
  [ "$status" -eq 0 ]
  grep -q -- "setup.sh --skip-packages" "$BATS_TEST_TMPDIR/calls"
  grep -q "systemctl --no-block start acave-api.service" "$BATS_TEST_TMPDIR/calls"
  : >"$BATS_TEST_TMPDIR/calls"
  run "$TOOL" repair
  [ ! -s "$BATS_TEST_TMPDIR/calls" ]
  grep -q "not again" "$ACAVE_INSTALL_LOG"
}

@test "nothing runs while an install is running" {
  echo "$PKG 9.9.9" >"$S/install.source"
  INSTALL_RUNNING=0 run "$TOOL" repair
  [ "$status" -eq 0 ]
  [ ! -e "$BATS_TEST_TMPDIR/calls" ]
}
