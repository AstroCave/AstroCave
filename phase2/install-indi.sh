#!/usr/bin/env bash
# shellcheck disable=SC2034  # globals shared with sourced libraries
# Build and install INDI core + ZWO drivers (indi-3rdparty libasi, indi-asi) from source.
# Distro packages predate the SVBony SV241 Pro driver (added to INDI in Dec 2025), so source is required.
set -Eeuo pipefail
PHASE2_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$PHASE2_DIR/../phase1/lib/common.sh"
source "$PHASE2_DIR/../phase1/lib/platform.sh"
BUILD_TAG=indi
# shellcheck source=../phase1/lib/build.sh
source "$PHASE2_DIR/../phase1/lib/build.sh"

INDI_REPO=https://github.com/indilib/indi.git
THIRD_REPO=https://github.com/indilib/indi-3rdparty.git
REQUIRED_BINARIES=(indiserver indi_svbony_powerbox indi_lx200am5 indi_asi_ccd indi_asi_focuser indi_asi_wheel)
BUILD_DEPS=(build-essential cmake git pkg-config libnova-dev libcfitsio-dev libusb-1.0-0-dev zlib1g-dev
  libgsl-dev libjpeg-dev libcurl4-gnutls-dev libtiff-dev libfftw3-dev libftdi1-dev libgps-dev libraw-dev
  libdc1394-dev libgphoto2-dev libboost-dev libboost-regex-dev libev-dev libudev-dev libzmq3-dev)  # XISF support is optional; libxisf-dev is not in every release

# INDI is pinned to a master commit: the ZWO mount's direct custom park (indilib/indi 790c53f, 2026-10-22) and
# the PowerInterface by-name fix (#2515) are not in a release yet. Back to "latest" once a release contains
# them. indi-3rdparty (ZWO cameras) is pinned too (THIRD_PIN). (Patches for the previous pin: patches/indi-a9a719c.)
INDI_PIN=96f9e53524116f976391a2c1aaa95a561eb6ea5b
# The ZWO drivers are pinned too, so a driver is never updated until it is fully tested. Following
# indi-3rdparty's newest tag meant any install after an upstream release rebuilt the camera driver with code
# nobody had tested. A new pin only after a test on the bench rig AND under imaging load; --3rdparty-ref still
# overrides it by hand.
THIRD_PIN=69c258c96626728703cc781c081c58346a9342fb   # v2.2.6, the tested build
INDI_REF=$INDI_PIN THIRD_REF="" JOBS="" REBUILD=0 PREFIX=/usr
WORK=/var/cache/acave/build STATE=/var/lib/acave/indi-build.state PATCH_STATE=/var/lib/acave/indi-patches.state
# AstroCave's patches to INDI (applied in name order after checkout): the ZWO mount driver gets a "park
# directly" route (no detour through home, which can hit a low roof), and power boxes switch the port
# a client names (not the one at that position); see patches/indi/*.patch.
PATCH_DIR="$PHASE2_DIR/patches/indi"

usage() { echo "Usage: sudo $0 [--indi-ref vX.Y.Z|latest] [--3rdparty-ref REF] [--jobs N] [--rebuild] [--dry-run] [--root DIR]"; }
while (($#)); do
  case "$1" in
    --indi-ref) INDI_REF="$2"; shift ;;
    --3rdparty-ref) THIRD_REF="$2"; shift ;;
    --jobs) JOBS="$2"; shift ;;
    --rebuild) REBUILD=1 ;;
    --dry-run) DRY_RUN=1 ;;
    --root) ACAVE_ROOT="$(cd "$2" && pwd)"; DRY_RUN=1; shift ;;
    --log-json) ACAVE_LOG_JSON=1 ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; ACAVE_EXIT=2 die args.unknown arg="$1" ;;
  esac; shift
done


latest_tag() { latest_semver_tag "$INDI_REPO" indi_tags; }

source_has_svbony() {   # SRC_DIR
  if [[ -n "$ACAVE_ROOT" ]]; then [[ -f "$(p /.fixture/svbony_present)" ]]
  elif [[ "$DRY_RUN" == 1 ]]; then printf '+ check %s exists (after clone)\n' "$1/drivers/power/svbony_powerbox.cpp"
  else [[ -f "$1/drivers/power/svbony_powerbox.cpp" ]]; fi
}

fetch() { git_fetch "$@"; }

patches() { compgen -G "$PATCH_DIR/*.patch" | sort; }
patch_id() {   # one line naming the patch set, e.g. "patches=0001-x.patch@1a2b3c4d5e6f" (or "patches=none")
  local list; list="$(patches)"
  if [[ -z "$list" ]]; then echo "patches=none"; return; fi
  printf 'patches=%s@%s\n' "$(xargs -n1 basename <<<"$list" | paste -sd, -)" "$(while read -r f; do cat "$f"; done <<<"$list" | sha256sum | cut -c1-12)"
}

apply_patches() {   # SRC_DIR (a clean checkout of the tag)
  local f
  for f in $(patches); do
    act git -C "$1" apply --whitespace=nowarn "$f"
    info indi.patched patch="$(basename "$f")"
  done
}

# Fast path when INDI itself is current and only AstroCave's patches changed: reset the sources to the tag,
# re-apply the patches, rebuild incrementally (only the changed files compile) and install.
update_patched_driver() {
  [[ -d "$(p "$WORK/indi")/.git" && -d "$(p "$WORK/build-indi")" ]] || return 1
  info indi.patch_update "$(patch_id)"
  act git -C "$WORK/indi" checkout -q --force "$INDI_REF"
  apply_patches "$WORK/indi"
  act cmake --build "$WORK/build-indi" -j "$JOBS"
  act cmake --install "$WORK/build-indi"
  act ldconfig
  patch_id | write_file "$PATCH_STATE" 644
  info indi.patch_installed "$(patch_id)" hint="restart the drivers: sudo systemctl restart acave-indi"
}

cmake_build() {   # SRC BUILD_DIR [extra cmake args]
  local src="$1" bld="$2"; shift 2
  act mkdir -p "$bld"
  # FIX_WARNINGS=OFF: INDI defaults to -Werror, and newer GCC (14 on Trixie) warns about code that older
  # compilers accepted (e.g. -Wstringop-overread in the AstroTrac driver), which would stop the whole build.
  act cmake -S "$src" -B "$bld" -DCMAKE_INSTALL_PREFIX="$PREFIX" -DCMAKE_BUILD_TYPE=Release -DFIX_WARNINGS=OFF "$@"
  act cmake --build "$bld" -j "$JOBS"
  act cmake --install "$bld"
}


require_root
MODEL="$(board_model)"; FAMILY="$(board_family "$MODEL")"
[[ "$FAMILY" != unsupported ]] || warn indi.unsupported_board model="\"$MODEL\""
[[ -n "$JOBS" ]] || JOBS="$(build_jobs "$(mem_total_mb)" "$(nproc 2>/dev/null || sysctl -n hw.ncpu)")"
[[ "$INDI_REF" == latest ]] && INDI_REF="$(latest_tag)"
[[ -n "$INDI_REF" ]] || ACAVE_EXIT=3 die indi.no_tag hint="could not list INDI release tags (network?)"
if [[ -z "$THIRD_REF" ]]; then
  # an INDI commit (the pin, or one given by hand) builds the pinned ZWO drivers, never indi-3rdparty's newest tag;
  # an INDI release tag given by hand (--indi-ref vX.Y.Z|latest) builds the same tag of indi-3rdparty
  if [[ "$INDI_REF" =~ ^[0-9a-f]{40}$ ]]; then THIRD_REF="$THIRD_PIN"; else THIRD_REF="$INDI_REF"; fi
fi
info indi.plan indi="$INDI_REF" thirdparty="$THIRD_REF" jobs="$JOBS" family="$FAMILY" prefix="$PREFIX"

want="indi=$INDI_REF 3rdparty=$THIRD_REF"
if [[ "$REBUILD" == 0 && -f "$(p "$STATE")" && "$(cat "$(p "$STATE")")" == "$want" ]]; then
  missing=0; for b in "${REQUIRED_BINARIES[@]}"; do have "$b" || missing=1; done
  if [[ "$missing" == 0 || -n "$ACAVE_ROOT" ]]; then
    if [[ -f "$(p "$PATCH_STATE")" && "$(cat "$(p "$PATCH_STATE")")" == "$(patch_id)" ]]; then
      info indi.up_to_date "$want" "$(patch_id)"; exit 0
    fi
    update_patched_driver && exit 0
    warn indi.no_build_tree hint="no previous build tree in $WORK; doing a full build"
  fi
fi

act env DEBIAN_FRONTEND=noninteractive apt-get update -q \
  || warn apt.update_failed hint="package lists not refreshed (the package servers did not answer): installing from the lists already here"
act env DEBIAN_FRONTEND=noninteractive apt-get install --no-upgrade -y -q --no-install-recommends "${BUILD_DEPS[@]}"
# If the build folder is a link to a USB stick that is gone, "mkdir -p" fails with "File exists" and the
# install stops. A link to nowhere is replaced by a folder on the rig's own disk.
if [[ -L "$(p "$WORK")" && ! -e "$(p "$WORK")" ]]; then
  warn build.dead_link hint="$WORK pointed at $(readlink "$(p "$WORK")"), which is not there (USB stick gone?): building on the rig's own disk"
  act rm -f "$WORK"
fi
act mkdir -p "$WORK"
build_prepare 3000

fetch "$INDI_REPO" "$INDI_REF" "$WORK/indi"
source_has_svbony "$WORK/indi" || ACAVE_EXIT=3 die indi.no_svbony_driver ref="$INDI_REF" \
  hint="this INDI release predates the SV241 Pro driver (merged Dec 2025, indilib/indi#2311); use a newer --indi-ref"
apply_patches "$WORK/indi"
cmake_build "$WORK/indi" "$WORK/build-indi" -DINDI_BUILD_UNITTESTS=OFF
act ldconfig

fetch "$THIRD_REPO" "$THIRD_REF" "$WORK/indi-3rdparty"
cmake_build "$WORK/indi-3rdparty/libasi" "$WORK/build-libasi"
cmake_build "$WORK/indi-3rdparty/indi-asi" "$WORK/build-indi-asi"
act ldconfig

missing=()
for b in "${REQUIRED_BINARIES[@]}"; do
  if [[ "$DRY_RUN" == 1 ]]; then printf '+ check %s\n' "$PREFIX/bin/$b"; elif [[ ! -x "$PREFIX/bin/$b" ]]; then missing+=("$b"); fi
done
(( ${#missing[@]} == 0 )) || ACAVE_EXIT=1 die indi.missing_binaries missing="${missing[*]}"
printf '%s\n' "$want" | write_file "$STATE" 644
patch_id | write_file "$PATCH_STATE" 644
info indi.installed "$want" binaries="${REQUIRED_BINARIES[*]}"
