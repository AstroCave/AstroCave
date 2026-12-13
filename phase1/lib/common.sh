#!/usr/bin/env bash
# Shared helpers for AstroCave provisioning: logging, dry-run command wrapper,
# root-prefixed paths (for tests), marker-delimited idempotent file blocks.
# shellcheck disable=SC2034  # variables are consumed by sourcing scripts

ACAVE_ROOT="${ACAVE_ROOT:-}"          # filesystem prefix; empty on a real Pi, a fixture dir in tests
DRY_RUN="${DRY_RUN:-0}"
ACAVE_LOG_JSON="${ACAVE_LOG_JSON:-0}"
MARK_BEGIN="# >>> acave managed block >>>"
MARK_END="# <<< acave managed block <<<"

_ts() { date +%Y-%m-%dT%H:%M:%S; }

log() {   # log LEVEL EVENT [key=value ...]
  local level="$1" ev="$2"; shift 2
  if [[ "$ACAVE_LOG_JSON" == 1 ]]; then
    local kv="" pair val
    for pair in "$@"; do
      val="${pair#*=}"
      [[ "$val" == \"*\" ]] && val="${val:1:${#val}-2}"          # drop the quoting used for text logs
      val="${val//\\/\\\\}"; val="${val//\"/\\\"}"; val="${val//$'\t'/ }"
      kv+=",\"${pair%%=*}\":\"${val}\""
    done
    printf '{"ts":"%s","level":"%s","event":"%s"%s}\n' "$(_ts)" "$level" "$ev" "$kv" >&2
  else
    printf '%s %-5s %s %s\n' "$(_ts)" "$level" "$ev" "$*" >&2
  fi
}
info() { log INFO "$@"; }
warn() { log WARN "$@"; }
die()  { log ERROR "$@"; exit "${ACAVE_EXIT:-1}"; }

# p PATH -> path inside ACAVE_ROOT
p() { printf '%s%s' "$ACAVE_ROOT" "$1"; }

# act CMD... : execute, or print in dry-run mode. A failure is logged with the real command line
# (the ERR trap would otherwise only see the literal "$@").
act() {
  if [[ "$DRY_RUN" == 1 ]]; then
    printf '+ %s\n' "$*"
  else
    local rc=0
    "$@" || rc=$?
    (( rc == 0 )) || log ERROR act.failed rc="$rc" cmd="\"$*\""
    return "$rc"
  fi
}

have() { command -v "$1" >/dev/null 2>&1; }

require_root() {
  [[ "$DRY_RUN" == 1 || "$(id -u)" == 0 ]] || ACAVE_EXIT=2 die preflight.not_root msg="run with sudo"
}

# write_file DEST MODE  (content on stdin); creates parent dirs; atomic replace
write_file() {
  local dest; dest="$(p "$1")"; local mode="$2" tmp
  if [[ "$DRY_RUN" == 1 && -z "$ACAVE_ROOT" ]]; then
    printf '+ write %s (mode %s)\n' "$1" "$mode"; cat >/dev/null; return 0
  fi
  mkdir -p "$(dirname "$dest")"
  tmp="$(mktemp "${dest}.XXXXXX")"
  cat >"$tmp"
  chmod "$mode" "$tmp"
  mv -f "$tmp" "$dest"
}

# set_block FILE  (block content on stdin): replace or append the acave-managed block
set_block() {   # FILE [top]  (block on stdin); "top" puts the block before any existing content
  local file; file="$(p "$1")"; local where="${2:-end}"
  local block; block="$(cat)"
  if [[ "$DRY_RUN" == 1 && -z "$ACAVE_ROOT" ]]; then
    printf '+ update managed block in %s\n' "$1"; return 0
  fi
  mkdir -p "$(dirname "$file")"; touch "$file"
  local tmp rest; tmp="$(mktemp "${file}.XXXXXX")"
  rest="$(awk -v b="$MARK_BEGIN" -v e="$MARK_END" '
    $0==b {skip=1; next} $0==e {skip=0; next} !skip {print}
  ' "$file" | sed -e :a -e '/^\n*$/{$d;N;ba' -e '}')"
  if [[ "$where" == top ]]; then
    rest="$(sed '/./,$!d' <<<"$rest")"   # drop blank lines left where the old block was
    printf '%s\n%s\n%s\n\n%s\n' "$MARK_BEGIN" "$block" "$MARK_END" "$rest" >"$tmp"
  else
    printf '%s\n\n%s\n%s\n%s\n' "$rest" "$MARK_BEGIN" "$block" "$MARK_END" >"$tmp"
  fi
  cat "$tmp" >"$file"; rm -f "$tmp"
}

# append_cmdline_arg FILE ARG : add a kernel arg to the single-line cmdline.txt once
append_cmdline_arg() {
  local file; file="$(p "$1")"; local arg="$2" key="${2%%=*}"
  [[ -f "$file" ]] || { warn boot.cmdline_missing file="$1"; return 0; }
  if grep -Eq "(^| )${key}(=| |$)" "$file"; then
    # replace an existing value for the same key
    if [[ "$DRY_RUN" == 1 && -z "$ACAVE_ROOT" ]]; then printf '+ set %s in %s\n' "$arg" "$1"; return 0; fi
    sed -E -i.bak "s#(^| )${key}(=[^ ]*)?( |$)#\1${arg}\3#" "$file" && rm -f "${file}.bak"
  else
    if [[ "$DRY_RUN" == 1 && -z "$ACAVE_ROOT" ]]; then printf '+ append %s to %s\n' "$arg" "$1"; return 0; fi
    local line; line="$(head -n1 "$file" | tr -d '\n')"
    printf '%s %s\n' "$line" "$arg" >"$file"
  fi
}

# load_config FILE : source a KEY=value file (shell syntax) after validating keys
load_config() {
  local file="$1" key
  [[ -f "$file" ]] || ACAVE_EXIT=2 die config.missing file="$file"
  while IFS= read -r line; do
    [[ "$line" =~ ^[[:space:]]*(#|$) ]] && continue
    key="${line%%=*}"
    [[ "$key" =~ ^[A-Z][A-Z0-9_]*$ ]] || ACAVE_EXIT=2 die config.bad_line line="$line"
    case " $ACAVE_CONFIG_KEYS " in *" $key "*) ;; *) ACAVE_EXIT=2 die config.unknown_key key="$key" ;; esac
  done <"$file"
  # shellcheck disable=SC1090
  source "$file"
}

ACAVE_CONFIG_KEYS="ACAVE_HOSTNAME WIFI_COUNTRY ADMIN_USER SERVICE_USER DATA_DEVICE DATA_FS DATA_MOUNT \
HOTSPOT_SSID HOTSPOT_PSK HOTSPOT_ADDRESS HOTSPOT_BAND HOTSPOT_CHANNEL HOTSPOT_FALLBACK_DELAY \
SSH_AUTHORIZED_KEYS_FILE SSH_DISABLE_PASSWORD SAMBA_ENABLE FIREWALL_ENABLE LAN_CIDRS \
PI4_RTC_HAT PI5_NVME_GEN3 USBFS_MEMORY_MB"
