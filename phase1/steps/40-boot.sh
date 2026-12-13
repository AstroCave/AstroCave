#!/usr/bin/env bash
# config.txt managed block with [pi4]/[pi5] filters + kernel cmdline for ZWO USB buffers.
render_boot_block() {
  local rtc="# (no RTC HAT configured)" gen="# (PCIe gen 2, the certified default)"
  [[ "$PI4_RTC_HAT" == ds3231 ]] && rtc="dtoverlay=i2c-rtc,ds3231"
  [[ "$PI5_NVME_GEN3" == yes ]] && gen="dtparam=pciex1_gen=3"
  sed -e "s|@@PI4_RTC_OVERLAY@@|$rtc|" -e "s|@@PI5_PCIE_GEN@@|$gen|" "$PHASE1_DIR/templates/config.txt.block"
}
# A PC boots through GRUB: the same kernel argument goes into a drop-in that update-grub reads, and is set at once
# (usbfs_memory_mb can be changed at run time), so the cameras get their buffers before the reboot too.
PC_GRUB_DROPIN=/etc/default/grub.d/60-acave.cfg
step_boot_pc() {
  printf '# AstroCave: USB buffers for the ZWO cameras (written by provision.sh)\nGRUB_CMDLINE_LINUX_DEFAULT="$GRUB_CMDLINE_LINUX_DEFAULT usbcore.usbfs_memory_mb=%s"\n' \
    "$USBFS_MEMORY_MB" | write_file "$PC_GRUB_DROPIN" 644
  act update-grub
  if [[ "$DRY_RUN" == 1 ]]; then printf '+ echo %s > /sys/module/usbcore/parameters/usbfs_memory_mb\n' "$USBFS_MEMORY_MB"
  else echo "$USBFS_MEMORY_MB" >/sys/module/usbcore/parameters/usbfs_memory_mb 2>/dev/null || warn boot.usbfs_now_failed; fi
  info boot.configured grub="$PC_GRUB_DROPIN" usbfs_memory_mb="$USBFS_MEMORY_MB"
}
step_boot() {
  [[ "$FAMILY" == pc ]] && { step_boot_pc; return; }
  render_boot_block | set_block "$BOOT_DIR/config.txt"
  append_cmdline_arg "$BOOT_DIR/cmdline.txt" "usbcore.usbfs_memory_mb=$USBFS_MEMORY_MB"
  info boot.configured config="$BOOT_DIR/config.txt" reboot_required=yes
  if [[ "$FAMILY" == pi5 && "$DATA_DEVICE" == /dev/nvme* ]]; then
    info boot.eeprom hint="to boot from NVMe: sudo rpi-eeprom-config --edit -> BOOT_ORDER=0xf416 (NVMe, SD, USB)"
  elif [[ -n "$DATA_DEVICE" ]]; then
    info boot.eeprom hint="booting stays on the current device; data lives on $DATA_DEVICE"
  fi
}
