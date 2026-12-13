#!/usr/bin/env bash
# shellcheck disable=SC2034  # globals shared with sourced libraries
# Build and install PHD2 from source against the INDI that phase 2 installed in /usr.
# Debian's phd2 package would pull Debian's older libindi packages over ours, so it is not used.
set -Eeuo pipefail
PHASE3_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$PHASE3_DIR/../phase1/lib/common.sh"
source "$PHASE3_DIR/../phase1/lib/platform.sh"
BUILD_TAG=phd2
# shellcheck source=../phase1/lib/build.sh
source "$PHASE3_DIR/../phase1/lib/build.sh"

PHD2_REPO=https://github.com/OpenPHDGuiding/phd2.git
# From PHD2's own debian/control, minus libindi-dev (we link the INDI built in phase 2).
BUILD_DEPS=(build-essential cmake git pkg-config gettext zlib1g-dev libwxgtk3.2-dev libcfitsio-dev libopencv-dev
  libusb-1.0-0-dev libudev-dev libv4l-dev libnova-dev libcurl4-gnutls-dev libeigen3-dev libgtest-dev)
RUNTIME_DEPS=(xvfb xauth)    # PHD2 is a wxWidgets GUI app; it runs headless on a virtual X display

PHD2_REF=latest JOBS="" REBUILD=0 PREFIX=/usr
WORK=/var/cache/acave/build STATE=/var/lib/acave/phd2-build.state

usage() { echo "Usage: sudo $0 [--phd2-ref vX.Y.Z|latest] [--jobs N] [--rebuild] [--dry-run] [--root DIR]"; }
while (($#)); do
  case "$1" in
    --phd2-ref) PHD2_REF="$2"; shift ;;
    --jobs) JOBS="$2"; shift ;;
    --rebuild) REBUILD=1 ;;
    --dry-run) DRY_RUN=1 ;;
    --root) ACAVE_ROOT="$(cd "$2" && pwd)"; DRY_RUN=1; shift ;;
    --log-json) ACAVE_LOG_JSON=1 ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; ACAVE_EXIT=2 die args.unknown arg="$1" ;;
  esac; shift
done

require_root
[[ -n "$JOBS" ]] || JOBS="$(build_jobs "$(mem_total_mb)" "$(nproc 2>/dev/null || sysctl -n hw.ncpu)")"
[[ "$PHD2_REF" == latest ]] && PHD2_REF="$(latest_semver_tag "$PHD2_REPO" phd2_tags)"
[[ -n "$PHD2_REF" ]] || ACAVE_EXIT=3 die phd2.no_tag hint="could not list PHD2 release tags (network?)"
info phd2.plan ref="$PHD2_REF" jobs="$JOBS" prefix="$PREFIX"

if [[ -z "$ACAVE_ROOT" && "$DRY_RUN" != 1 ]] && ! pkg-config --exists libindi; then
  ACAVE_EXIT=3 die phd2.no_indi hint="install phase 2 first (INDI headers/libs in /usr)"
fi

if [[ "$REBUILD" == 0 && -f "$(p "$STATE")" && "$(cat "$(p "$STATE")")" == "phd2=$PHD2_REF" ]] \
   && { [[ -n "$ACAVE_ROOT" ]] || have phd2; }; then
  info phd2.up_to_date ref="$PHD2_REF"; exit 0
fi

act env DEBIAN_FRONTEND=noninteractive apt-get update -q \
  || warn apt.update_failed hint="package lists not refreshed (the package servers did not answer): installing from the lists already here"
act env DEBIAN_FRONTEND=noninteractive apt-get install --no-upgrade -y -q --no-install-recommends "${BUILD_DEPS[@]}" "${RUNTIME_DEPS[@]}"
# If the build folder is a link to a USB stick that is gone, "mkdir -p" fails with "File exists" and the
# install stops. A link to nowhere is replaced by a folder on the rig's own disk.
if [[ -L "$(p "$WORK")" && ! -e "$(p "$WORK")" ]]; then
  warn build.dead_link hint="$WORK pointed at $(readlink "$(p "$WORK")"), which is not there (USB stick gone?): building on the rig's own disk"
  act rm -f "$WORK"
fi
act mkdir -p "$WORK"
build_prepare 2500

git_fetch "$PHD2_REPO" "$PHD2_REF" "$WORK/phd2"
act mkdir -p "$WORK/build-phd2"
# Same switches as PHD2's debian/rules: system INDI/libusb/gtest, and no closed-source vendor camera SDKs
# (AstroCave reaches the cameras through INDI).
act cmake -S "$WORK/phd2" -B "$WORK/build-phd2" -DCMAKE_INSTALL_PREFIX="$PREFIX" -DCMAKE_BUILD_TYPE=Release \
  -DUSE_SYSTEM_LIBINDI=1 -DUSE_SYSTEM_GTEST=1 -DUSE_SYSTEM_LIBUSB=1 -DOPENSOURCE_ONLY=1
act cmake --build "$WORK/build-phd2" -j "$JOBS"
act cmake --install "$WORK/build-phd2"

if [[ "$DRY_RUN" == 1 ]]; then printf '+ check %s\n' "$PREFIX/bin/phd2"
elif [[ ! -x "$PREFIX/bin/phd2" ]]; then ACAVE_EXIT=1 die phd2.missing_binary path="$PREFIX/bin/phd2"; fi
printf 'phd2=%s\n' "$PHD2_REF" | write_file "$STATE" 644
info phd2.installed ref="$PHD2_REF"
