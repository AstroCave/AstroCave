#!/usr/bin/env bash
# shellcheck disable=SC2034  # globals shared with sourced libraries
# AstroCave phase 3: guiding and plate solving. Builds PHD2 (unless --skip-build), installs ASTAP + a star
# database (unless --skip-astap), installs acave-guide / acave-solve, writes PHD2's profile and the
# acave-phd2 systemd unit.
set -Eeuo pipefail
PHASE3_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$PHASE3_DIR/../phase1/lib/common.sh"

SKIP_BUILD=0 SKIP_ASTAP=0 START=0 RESET_PROFILE=0 CURRENT=gear BUILD_ARGS=() ASTAP_ARGS=()
CONFIG=/etc/acave/guiding.toml SERVICE_USER=acave SERVICE_HOME=/var/lib/acave
usage() { echo "Usage: sudo $0 [--skip-build] [--skip-astap] [--db d05|d20|d50|d80] [--start] [--reset-profile]" \
               "[--profile gear|simulator|indi-simulator] [--config FILE] [--phd2-ref REF] [--jobs N] [--dry-run]"; }
while (($#)); do
  case "$1" in
    --skip-build) SKIP_BUILD=1 ;;
    --skip-astap) SKIP_ASTAP=1 ;;
    --db) ASTAP_ARGS+=(--db "$2"); shift ;;
    --start) START=1 ;;
    --reset-profile) RESET_PROFILE=1 ;;
    --profile) CURRENT="$2"; shift ;;
    --config) CONFIG="$2"; shift ;;
    --phd2-ref|--jobs) BUILD_ARGS+=("$1" "$2"); shift ;;
    --rebuild) BUILD_ARGS+=("$1") ;;
    --dry-run) DRY_RUN=1; BUILD_ARGS+=(--dry-run); ASTAP_ARGS+=(--dry-run) ;;
    --root) ACAVE_ROOT="$(cd "$2" && pwd)"; DRY_RUN=1; BUILD_ARGS+=(--root "$2"); ASTAP_ARGS+=(--root "$2"); shift ;;
    --log-json) ACAVE_LOG_JSON=1; BUILD_ARGS+=(--log-json); ASTAP_ARGS+=(--log-json) ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; ACAVE_EXIT=2 die args.unknown arg="$1" ;;
  esac; shift
done
case "$CURRENT" in gear|simulator|indi-simulator) ;; *) ACAVE_EXIT=2 die args.bad_profile profile="$CURRENT" ;; esac
require_root

guide() {   # run acave_guide from this checkout
  local cfg; cfg="$(p "$CONFIG")"
  [[ -f "$cfg" ]] || cfg="$PHASE3_DIR/config/guiding.toml.example"
  PYTHONPATH="$PHASE3_DIR" python3 -m acave_guide --config "$cfg" "$@"
}

# 1. PHD2 and ASTAP
if [[ "$SKIP_BUILD" == 0 ]]; then "$PHASE3_DIR/install-phd2.sh" "${BUILD_ARGS[@]}"; else info setup.build_skipped; fi
if [[ "$SKIP_ASTAP" == 0 ]]; then "$PHASE3_DIR/install-astap.sh" "${ASTAP_ARGS[@]}"; else info setup.astap_skipped; fi

# 2. configuration (never overwrite an edited file)
if [[ ! -f "$(p "$CONFIG")" ]]; then
  write_file "$CONFIG" 644 <"$PHASE3_DIR/config/guiding.toml.example"
  if [[ "${ACAVE_INSTALLER:-0}" == 1 ]]; then info setup.config_created file="$CONFIG" note="set from the web page's first-run setup"
  else warn setup.config_created file="$CONFIG" hint="check [guide] focal_length_mm (guide scope) and the camera name"; fi
fi
guide profile >/dev/null || ACAVE_EXIT=2 die setup.bad_config file="$CONFIG"

# 3. tools
act install -d -m 755 /opt/acave/phase3
act cp -R "$PHASE3_DIR/acave_guide" /opt/acave/phase3/
printf '#!/bin/sh\nPYTHONPATH=/opt/acave/phase3 exec python3 -m acave_guide "$@"\n' | write_file /usr/local/bin/acave-guide 755
printf '#!/bin/sh\nPYTHONPATH=/opt/acave/phase3 exec python3 -m acave_guide solve "$@"\n' | write_file /usr/local/bin/acave-solve 755

# 4. PHD2 profile. `phd2 -l` replaces PHD2's whole settings store (including calibration), so only on
#    first install or when asked. PHD2 keeps its settings in ~/.PHDGuidingV2 (wxFileConfig).
phd2_cfg="$SERVICE_HOME/.PHDGuidingV2"
if [[ "$RESET_PROFILE" == 1 || ! -e "$(p "$phd2_cfg")" ]]; then
  guide profile --current "$CURRENT" | write_file "$SERVICE_HOME/acave-phd2-profile.txt" 644
  act chown "$SERVICE_USER:$SERVICE_USER" "$SERVICE_HOME/acave-phd2-profile.txt"
  act systemctl stop acave-phd2.service 2>/dev/null || true
  act runuser -u "$SERVICE_USER" -- env HOME="$SERVICE_HOME" xvfb-run -a /usr/bin/phd2 -i 1 -l "$SERVICE_HOME/acave-phd2-profile.txt"
  info setup.phd2_profile current="$CURRENT" file="$SERVICE_HOME/acave-phd2-profile.txt"
else
  info setup.phd2_profile_kept file="$phd2_cfg" hint="--reset-profile regenerates it (clears PHD2 calibration)"
  # profiles made before 0.13.44: let PHD2 reuse its calibration after a restart (needs PHD2 stopped)
  act systemctl stop acave-phd2.service 2>/dev/null || true
  act env PYTHONPATH="$PHASE3_DIR" python3 -m acave_guide phd2-option restore_calibration on --file "$(p "$phd2_cfg")" \
    || warn setup.phd2_option_failed option=restore_calibration
  act env PYTHONPATH="$PHASE3_DIR" python3 -m acave_guide phd2-option calibration_step_ms auto --file "$(p "$phd2_cfg")" \
    || warn setup.phd2_option_failed option=calibration_step_ms
  # the guide scope's focal length from guiding.toml (PHD2's pixel scale); the calibration is kept
  act env PYTHONPATH="$PHASE3_DIR" python3 -m acave_guide phd2-option focal_length_mm auto --file "$(p "$phd2_cfg")" \
    || warn setup.phd2_option_failed option=focal_length_mm
fi

# 5. systemd
write_file /etc/systemd/system/acave-phd2.service 644 <"$PHASE3_DIR/systemd/acave-phd2.service"
# the web page's requests to point PHD2 at the rig's guide camera / mount / scope (acave_guide/gearapply.py)
write_file /etc/systemd/system/acave-phd2-apply.path 644 <"$PHASE3_DIR/systemd/acave-phd2-apply.path"
write_file /etc/systemd/system/acave-phd2-apply.service 644 <"$PHASE3_DIR/systemd/acave-phd2-apply.service"
act systemctl daemon-reload
act systemctl enable acave-phd2.service
act systemctl enable --now acave-phd2-apply.path
if [[ "$START" == 1 ]]; then
  act systemctl restart acave-phd2.service
  if [[ "${ACAVE_INSTALLER:-0}" == 1 ]]; then info setup.started; else info setup.started hint="check: acave-guide status; journalctl -u acave-phd2"; fi
else
  info setup.done hint="start with: sudo systemctl start acave-phd2 (or re-run with --start); test: sudo ./selftest.sh"
fi
