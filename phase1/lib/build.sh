#!/usr/bin/env bash
# Shared helpers for source builds on the Pi (INDI in phase 2, PHD2 in phase 3).
# Needs common.sh (act, info, p). Callers set BUILD_SWAP, BUILD_SWAP_MB, LOW_MEM_MB and a log prefix BUILD_TAG.
: "${BUILD_SWAP:=/var/cache/acave/build.swap}" "${BUILD_SWAP_MB:=2048}" "${LOW_MEM_MB:=3000}" "${BUILD_TAG:=build}"

# build_jobs MEM_MB NPROC -> parallel compile jobs that won't exhaust RAM (~1.5 GB per C++ job worst case)
build_jobs() {
  local mem="$1" cpus="$2" j
  if (( mem < 3000 )); then j=1; elif (( mem < 6000 )); then j=2; else j=4; fi
  (( j > cpus )) && j="$cpus"
  echo "$j"
}

# latest_semver_tag REPO_URL FIXTURE_NAME : highest vX.Y.Z tag (no release candidates)
latest_semver_tag() {
  local tags
  if [[ -n "$ACAVE_ROOT" && -f "$(p "/.fixture/$2")" ]]; then tags="$(cat "$(p "/.fixture/$2")")"
  else tags="$(git ls-remote --tags --refs "$1" 'v*' | awk -F/ '{print $NF}')"; fi
  grep -E '^v[0-9]+\.[0-9]+\.[0-9]+$' <<<"$tags" | sort -V | tail -n1
}

# Low-RAM boards (2 GB Pi 4): the stock zram swap lives in RAM too, so one big C++ translation unit can
# still hit the OOM killer. Add a temporary on-disk swap file for the build (lower priority than zram,
# so it is only touched under real pressure) and always remove it again.
build_swap_on() {
  act fallocate -l "${BUILD_SWAP_MB}M" "$BUILD_SWAP"
  act chmod 600 "$BUILD_SWAP"
  act mkswap -q "$BUILD_SWAP"
  act swapon -p 10 "$BUILD_SWAP"
  info "$BUILD_TAG.build_swap" file="$BUILD_SWAP" size_mb="$BUILD_SWAP_MB" reason="RAM below ${LOW_MEM_MB} MB"
}
build_swap_off() {
  [[ "$DRY_RUN" == 1 ]] && { printf '+ swapoff %s; rm -f %s (on exit)\n' "$BUILD_SWAP" "$BUILD_SWAP"; return 0; }
  [[ -f "$BUILD_SWAP" ]] || return 0
  swapoff "$BUILD_SWAP" 2>/dev/null || true
  rm -f "$BUILD_SWAP"
}

# build_prepare EXTRA_FREE_MB : disk check (+swap space on low-RAM boards) and temporary swap
build_prepare() {
  local need_mb="$1" avail_mb low=0
  (( $(mem_total_mb) < LOW_MEM_MB )) && low=1
  need_mb=$(( need_mb + low * BUILD_SWAP_MB ))
  if [[ -z "$ACAVE_ROOT" && "$DRY_RUN" != 1 ]]; then
    avail_mb="$(df -Pm /var/cache | awk 'NR==2{print $4}')"
    (( avail_mb >= need_mb )) || ACAVE_EXIT=3 die "$BUILD_TAG.disk_space" free_mb="$avail_mb" hint="need about $need_mb MB free in /var/cache"
  fi
  if (( low )); then
    build_swap_off                     # leftover from an interrupted run
    trap build_swap_off EXIT
    build_swap_on
  fi
}

# git_fetch REPO REF DIR : shallow clone, or move an existing clone to REF
git_fetch() {   # REPO REF DIR (REF: a tag, a branch, or a full 40-character commit id)
  # a pinned tag or commit is a "detached HEAD": without this git prints a paragraph of advice that reads
  # like an error to someone installing
  export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=advice.detachedHead GIT_CONFIG_VALUE_0=false
  if [[ "$2" =~ ^[0-9a-f]{40}$ ]]; then
    [[ -d "$(p "$3")/.git" ]] || { act git init -q "$3"; act git -C "$3" remote add origin "$1"; }
    act git -C "$3" fetch -q --depth 1 origin "$2"
    act git -C "$3" checkout -q --force "$2"
    return
  fi
  if [[ -d "$(p "$3")/.git" ]]; then
    act git -C "$3" fetch --depth 1 origin "refs/tags/$2:refs/tags/$2"
    act git -C "$3" checkout -q --force "$2"
  else
    act git clone -q --depth 1 --branch "$2" "$1" "$3"
  fi
}
