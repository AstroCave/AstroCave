#!/usr/bin/env bash
# Optional read-only root (raspi-config overlay). Off by default because phases 2-3 install software.
step_overlay() {
  if [[ "$FAMILY" == pc && -n "$OVERLAY_ACTION" ]]; then
    ACAVE_EXIT=2 die overlay.not_on_pc hint="the read-only root is a Raspberry Pi OS feature (raspi-config)"
  fi
  case "$OVERLAY_ACTION" in
    enable)
      [[ -n "$DATA_DEVICE" ]] || ACAVE_EXIT=2 die overlay.needs_data_volume hint="with the overlay on, anything written to the root filesystem (including captures) is lost at reboot"
      act raspi-config nonint do_overlayfs 0
      info overlay.enabled reboot_required=yes hint="disable with --disable-overlay before installing software" ;;
    disable)
      act raspi-config nonint do_overlayfs 1
      info overlay.disabled reboot_required=yes ;;
    *) info overlay.unchanged hint="--enable-overlay after phases 2-3 are installed" ;;
  esac
}
