#!/usr/bin/env bash
# Queries of live system state. When ACAVE_ROOT points at a test fixture, answers come from
# $ACAVE_ROOT/.fixture/<name> files instead, so the provisioning logic can be tested off-device.

_fixture() { local f; f="$(p "/.fixture/$1")"; [[ -n "$ACAVE_ROOT" && -f "$f" ]] && cat "$f"; }
_in_fixture() { [[ -n "$ACAVE_ROOT" ]]; }

root_source() {           # block device backing /
  if _in_fixture; then _fixture root_source; else findmnt -no SOURCE /; fi
}
dev_exists() {            # DEVICE -> 0 if it is a block device
  if _in_fixture; then grep -Fxq "$1" <(_fixture block_devices); else [[ -b "$1" ]]; fi
}
dev_mounted() {           # DEVICE -> 0 if it or any partition is mounted
  if _in_fixture; then grep -Fq "$1" <(_fixture mounted 2>/dev/null || true); else lsblk -nro MOUNTPOINT "$1" | grep -q .; fi
}
fs_label_uuid() {         # PARTITION -> "LABEL UUID" (empty if no filesystem)
  if _in_fixture; then _fixture "fs_$(basename "$1")" 2>/dev/null || true
  else blkid -o export "$1" 2>/dev/null | awk -F= '/^LABEL=/{l=$2} /^UUID=/{u=$2} END{if(u) print l, u}'; fi
}
user_exists() { if _in_fixture; then grep -q "^$1:" "$(p /etc/passwd)" 2>/dev/null; else id "$1" >/dev/null 2>&1; fi; }
user_home()   { if _in_fixture; then printf '/home/%s' "$1"; else getent passwd "$1" | cut -d: -f6; fi; }
nm_conn_exists() { if _in_fixture; then grep -Fxq "$1" <(_fixture nm_connections 2>/dev/null || true); else nmcli -t -f NAME connection show | grep -Fxq "$1"; fi; }
machine_arch() { if _in_fixture; then _fixture arch || echo aarch64; else uname -m; fi; }
