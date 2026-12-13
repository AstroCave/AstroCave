#!/usr/bin/env bash
# AstroCave phase 3 self-test without any cameras. Runs a second, temporary PHD2 (instance 2, event port 4401)
# so the real acave-phd2 service and its settings are untouched.
#   1. builtin: PHD2's own camera+mount simulator - connect, calibrate, guide, RMS
#   2. indi:    PHD2 -> INDI guide-camera + telescope simulators on a private indiserver (port 7625)
#   3. solve:   ASTAP on a FITS file, if one is given with --fits
set -Eeuo pipefail
PHASE3_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$PHASE3_DIR/../phase1/lib/common.sh"

SECONDS_GUIDE=60 FITS="" RA="" DEC="" FOV="" SETUP="" ONLY="builtin,indi,solve"
SERVICE_USER=acave HOME_DIR=/var/lib/acave WORK=/var/lib/acave/selftest
while (($#)); do
  case "$1" in
    --seconds) SECONDS_GUIDE="$2"; shift ;;
    --fits) FITS="$2"; shift ;;
    --ra) RA="$2"; shift ;;
    --dec) DEC="$2"; shift ;;
    --fov) FOV="$2"; shift ;;
    --setup) SETUP="$2"; shift ;;
    --only) ONLY="$2"; shift ;;
    -h|--help) echo "Usage: sudo $0 [--only builtin,indi,solve] [--seconds N] [--fits FILE [--ra DEG --dec DEG] [--fov DEG | --setup NAME]]"; exit 0 ;;
    *) ACAVE_EXIT=2 die args.unknown arg="$1" ;;
  esac; shift
done
require_root
have phd2 && [[ -d /opt/acave/phase3/acave_guide ]] || ACAVE_EXIT=3 die selftest.not_installed hint="run phase3/setup.sh first"

pids=()
# Our processes, matched exactly so the real acave-phd2 (instance 1) and acave-indi (port 7624) are never touched.
# Killing only the xvfb-run wrapper would orphan PHD2, and a second "phd2 -i 2" then waits forever on an
# invisible "already running" dialog; so stop PHD2/indiserver themselves and let xvfb-run remove its Xvfb.
OURS=('phd2.bin -i 2( |$)' 'indiserver -p 7625( |$)')
stop_ours() {
  local pat i
  for pat in "${OURS[@]}"; do pkill -u "$SERVICE_USER" -f -- "$pat" 2>/dev/null || true; done
  for ((i = 0; i < 20; i++)); do
    pgrep -u "$SERVICE_USER" -f -- "${OURS[0]}|${OURS[1]}" >/dev/null || return 0
    sleep 0.5
  done
  for pat in "${OURS[@]}"; do pkill -KILL -u "$SERVICE_USER" -f -- "$pat" 2>/dev/null || true; done
}
cleanup() {
  stop_ours
  for p in "${pids[@]}"; do kill "$p" 2>/dev/null || true; done
  wait 2>/dev/null || true
}
trap cleanup EXIT
as_acave() { runuser -u "$SERVICE_USER" -- env HOME="$HOME_DIR" "$@"; }
# the installed copy: the acave user cannot read the admin's home directory
guide() { PYTHONPATH=/opt/acave/phase3 as_acave python3 -m acave_guide --port 4401 "$@"; }

wait_port() {   # PORT SECONDS
  local i
  for ((i = 0; i < $2; i++)); do (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null && return 0; sleep 1; done
  return 1
}

install -d -o "$SERVICE_USER" -g "$SERVICE_USER" "$WORK"
PYTHONPATH="$PHASE3_DIR" python3 -m acave_guide profile --current simulator >"$WORK/profile.txt"
chown "$SERVICE_USER:" "$WORK/profile.txt"
stop_ours   # leftovers from an interrupted earlier run
timeout 120 runuser -u "$SERVICE_USER" -- env HOME="$HOME_DIR" xvfb-run -a /usr/bin/phd2 -i 2 -l "$WORK/profile.txt" \
  || ACAVE_EXIT=1 die selftest.profile_load_failed hint="PHD2 -l did not finish; see ps -u $SERVICE_USER"
results=()

if [[ ",$ONLY," == *",indi,"* ]]; then
  # -u: indiserver also binds a fixed local socket (@/tmp/indiserver) that acave-indi already holds
  as_acave indiserver -p 7625 -u /tmp/acave-selftest-indiserver indi_simulator_guide indi_simulator_telescope >"$WORK/indiserver.log" 2>&1 &
  pids+=($!)
  wait_port 7625 20 || { tail -20 "$WORK/indiserver.log" >&2; ACAVE_EXIT=1 die selftest.indiserver_failed log="$WORK/indiserver.log"; }
fi

as_acave xvfb-run -a -s "-screen 0 1280x1024x24 -nolisten tcp" /usr/bin/phd2 -i 2 >"$WORK/phd2.log" 2>&1 &
pids+=($!)
wait_port 4401 60 || { tail -20 "$WORK/phd2.log" >&2; ACAVE_EXIT=1 die selftest.phd2_failed log="$WORK/phd2.log"; }
info selftest.phd2_up port=4401

run_test() {   # NAME CMD...
  local name="$1"; shift
  info selftest.begin test="$name"
  if "$@" | tee "$WORK/$name.json"; then results+=("PASS $name"); else results+=("FAIL $name"); fi
}
[[ ",$ONLY," == *",builtin,"* ]] && run_test builtin guide selftest --mode builtin --seconds "$SECONDS_GUIDE"
[[ ",$ONLY," == *",indi,"* ]] && run_test indi guide selftest --mode indi --seconds 20
if [[ ",$ONLY," == *",solve,"* ]]; then
  if [[ -n "$FITS" ]]; then
    hint=(); [[ -n "$RA" && -n "$DEC" ]] && hint=(--ra "$RA" --dec "$DEC")
    [[ -n "$FOV" ]] && hint+=(--fov "$FOV")
    [[ -n "$SETUP" ]] && hint+=(--setup "$SETUP")
    run_test solve env PYTHONPATH="$PHASE3_DIR" python3 -m acave_guide solve "$FITS" "${hint[@]}"
  else
    results+=("SKIP solve (no --fits FILE given)")
  fi
fi
printf '\n'; printf '%s\n' "${results[@]}"
[[ "${results[*]}" != *FAIL* ]]
