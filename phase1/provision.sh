#!/usr/bin/env bash
# shellcheck disable=SC2034,SC2153  # globals are shared with the sourced step files
# AstroCave phase 1: base image provisioning for Raspberry Pi 4 / 400 / CM4 and Pi 5 / 500 / CM5.
# Idempotent: safe to re-run. Destructive actions (formatting) require an explicit flag.
set -Eeuo pipefail

PHASE1_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "$PHASE1_DIR/lib/common.sh"
# shellcheck source=lib/platform.sh
source "$PHASE1_DIR/lib/platform.sh"
# shellcheck source=lib/sysquery.sh
source "$PHASE1_DIR/lib/sysquery.sh"
for f in "$PHASE1_DIR"/steps/*.sh; do
  # shellcheck disable=SC1090
  source "$f"
done

STEPS=(preflight packages users boot data network ssh samba firewall time overlay)

usage() {
  cat <<USAGE
Usage: sudo ./provision.sh [options]

  --config FILE          configuration (default: /etc/acave/acave.conf, else config/acave.conf.example)
  --only STEP[,STEP]     run only these steps (preflight always runs)
  --skip STEP[,STEP]     skip these steps
  --format-data DEVICE   ERASE DEVICE and create the AstroCave data filesystem (must equal DATA_DEVICE)
  --enable-overlay       make the root filesystem read-only (after phases 2-3 are installed)
  --disable-overlay      make the root filesystem writable again
  --force-unsupported    allow boards other than Pi 4 / Pi 5 families (treated as Pi 4)
  --dry-run              print actions without changing the system
  --root DIR             operate on a filesystem tree under DIR (testing; implies --dry-run for commands)
  --log-json             JSON-lines logs
  -h, --help

Steps: ${STEPS[*]}
USAGE
}

CONFIG="" ONLY="" SKIP="" FORMAT_DATA="" OVERLAY_ACTION="" FORCE_UNSUPPORTED=0
while (($#)); do
  case "$1" in
    --config) CONFIG="$2"; shift ;;
    --only) ONLY="$2"; shift ;;
    --skip) SKIP="$2"; shift ;;
    --format-data) FORMAT_DATA="$2"; shift ;;
    --enable-overlay) OVERLAY_ACTION=enable ;;
    --disable-overlay) OVERLAY_ACTION=disable ;;
    --force-unsupported) FORCE_UNSUPPORTED=1 ;;
    --dry-run) DRY_RUN=1 ;;
    --root) ACAVE_ROOT="$(cd "$2" && pwd)"; DRY_RUN=1; shift ;;
    --log-json) ACAVE_LOG_JSON=1 ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; ACAVE_EXIT=2 die args.unknown arg="$1" ;;
  esac
  shift
done

if [[ -z "$CONFIG" ]]; then
  if [[ -f "$(p /etc/acave/acave.conf)" ]]; then CONFIG="$(p /etc/acave/acave.conf)"
  else CONFIG="$PHASE1_DIR/config/acave.conf.example"; warn config.example_used file="$CONFIG"; fi
fi
load_config "$CONFIG"
ADMIN_USER="${ADMIN_USER:-${SUDO_USER:-}}"
[[ "$ADMIN_USER" == root ]] && ADMIN_USER=""
[[ -z "$FORMAT_DATA" || "$FORMAT_DATA" == "$DATA_DEVICE" ]] || ACAVE_EXIT=2 die args.format_mismatch format="$FORMAT_DATA" data_device="$DATA_DEVICE"
for s in ${ONLY//,/ } ${SKIP//,/ }; do
  [[ " ${STEPS[*]} " == *" $s "* ]] || ACAVE_EXIT=2 die args.unknown_step step="$s"
done

require_root
trap 'ACAVE_EXIT=1 die step.failed line="$LINENO" cmd="\"$BASH_COMMAND\""' ERR
info provision.start config="$CONFIG" dry_run="$DRY_RUN" root="${ACAVE_ROOT:-/}"

for step in "${STEPS[@]}"; do
  if [[ "$step" != preflight ]]; then
    [[ -n "$ONLY" && ",$ONLY," != *",$step,"* ]] && continue
    [[ ",$SKIP," == *",$step,"* ]] && { info step.skipped step="$step"; continue; }
  fi
  info step.begin step="$step"
  "step_$step"
done
if [[ "${ACAVE_INSTALLER:-0}" == 1 ]]; then info provision.done family="$FAMILY"   # install.sh asks for the one reboot at the end
else info provision.done family="$FAMILY" hint="reboot to apply boot settings, then run ./verify.sh"; fi
