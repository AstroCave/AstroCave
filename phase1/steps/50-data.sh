#!/usr/bin/env bash
# Data volume: partition/format only when explicitly requested, mount by UUID, create the
# ASIAIR-compatible folder layout (Autorun, Plan, Stacked, GuidingDarkLibrary, log).
DATA_LABEL=ACAVE-DATA
DATA_DIRS=(Autorun Plan Stacked "Stacked/DSO/Master Dark" "Stacked/DSO/Master Flat" "Stacked/DSO/Master Bias" GuidingDarkLibrary log Live Preview)

fstab_line() {   # UUID FS MOUNT
  local opts="defaults,noatime,nofail,x-systemd.device-timeout=60s,x-systemd.mount-timeout=20min"   # room for a disk check after a power loss
  [[ "$2" == exfat ]] && opts="$opts,uid=$SERVICE_USER,gid=$SERVICE_USER,umask=002"
  printf 'UUID=%s %s %s %s 0 2\n' "$1" "$3" "$2" "$opts"
}

refuse_if_system_disk() {   # DEVICE
  local rootdisk; rootdisk="$(disk_of "$(root_source)")"
  [[ "$1" != "$rootdisk" ]] || ACAVE_EXIT=2 die data.is_system_disk device="$1" hint="the data device must not be the disk the OS runs from"
}

step_data() {
  local part label uuid
  if [[ -z "$DATA_DEVICE" ]]; then
    warn data.no_device hint="captures stay on the root filesystem; the read-only overlay will be refused"
    act mkdir -p "$DATA_MOUNT"
  else
    dev_exists "$DATA_DEVICE" || ACAVE_EXIT=2 die data.missing device="$DATA_DEVICE"
    refuse_if_system_disk "$DATA_DEVICE"
    part="$(first_partition "$DATA_DEVICE")"
    read -r label uuid <<<"$(fs_label_uuid "$part")"
    if [[ "$label" != "$DATA_LABEL" ]]; then
      [[ "$FORMAT_DATA" == "$DATA_DEVICE" ]] || ACAVE_EXIT=2 die data.not_formatted device="$DATA_DEVICE" \
        hint="no $DATA_LABEL filesystem found; re-act with --format-data $DATA_DEVICE to ERASE it and create one"
      ! dev_mounted "$DATA_DEVICE" || ACAVE_EXIT=2 die data.in_use device="$DATA_DEVICE" hint="unmount it first"
      warn data.formatting device="$DATA_DEVICE" fs="$DATA_FS"
      act parted -s "$DATA_DEVICE" mklabel gpt mkpart acave-data 1MiB 100%
      act udevadm settle
      if [[ "$DATA_FS" == exfat ]]; then act mkfs.exfat -L "$DATA_LABEL" "$part"
      else act mkfs.ext4 -F -L "$DATA_LABEL" -m 1 "$part"; fi
      read -r label uuid <<<"$(fs_label_uuid "$part")"
      [[ -n "$uuid" ]] || uuid="<uuid-after-format>"
    fi
    fstab_line "$uuid" "$DATA_FS" "$DATA_MOUNT" | set_block /etc/fstab
    act mkdir -p "$DATA_MOUNT"
    act systemctl daemon-reload
    act mount "$DATA_MOUNT"
  fi
  local d
  for d in "${DATA_DIRS[@]}"; do act mkdir -p "$DATA_MOUNT/$d"; done
  if [[ "$DATA_FS" != exfat || -z "$DATA_DEVICE" ]]; then
    act chown -R "$SERVICE_USER:$SERVICE_USER" "$DATA_MOUNT"
    act chmod -R g+rwX,o-w "$DATA_MOUNT"
    act find "$DATA_MOUNT" -type d -exec chmod g+s {} +
  fi
  info data.ready mount="$DATA_MOUNT" device="${DATA_DEVICE:-rootfs}"
}
