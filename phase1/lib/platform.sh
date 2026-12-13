#!/usr/bin/env bash
# Platform detection. Pure functions read from $ACAVE_ROOT-prefixed paths so tests can use fixtures.

# board_model -> the device-tree model string (NULs stripped); on a PC (no device tree) the firmware's maker and
# product names, marked "(PC)", e.g. "<maker> <model> (PC)" (AstroCave also runs on mini PCs)
board_model() {
  local f; f="$(p /proc/device-tree/model)"
  if [[ -r "$f" ]]; then tr -d '\0' <"$f"; return; fi
  local d; d="$(p /sys/class/dmi/id)"
  if [[ -r "$d/product_name" ]]; then
    local v n; v="$(tr -d '\n' <"$d/sys_vendor" 2>/dev/null || true)"; n="$(tr -d '\n' <"$d/product_name")"
    # makers that leave the vendor generic (e.g. "Fanless Mini PC") still name the product
    printf '%s (PC)' "$(printf '%s %s' "$v" "$n" | sed 's/^ *//; s/  */ /g')"
    return
  fi
  printf 'unknown'
}

# board_family MODEL -> pi5 | pi4 | pc | unsupported
board_family() {
  case "$1" in
    # "Raspberry Pi 5*" also covers the Pi 500; "Raspberry Pi 4*" covers the Pi 400.
    "Raspberry Pi 5"*|"Raspberry Pi Compute Module 5"*) echo pi5 ;;
    "Raspberry Pi 4"*|"Raspberry Pi Compute Module 4"*) echo pi4 ;;
    *" (PC)") echo pc ;;
    *) echo unsupported ;;
  esac
}

# board_serial -> last 8 hex digits of the SoC serial (for unique default names); a PC: of its machine id
board_serial() {
  local f; f="$(p /proc/device-tree/serial-number)"
  if [[ -r "$f" ]]; then tr -d '\0' <"$f" | tail -c 8
  elif [[ -r "$(p /etc/machine-id)" ]]; then tr -d '\n' <"$(p /etc/machine-id)" | tail -c 8
  else printf '00000000'; fi
}

mem_total_mb() {
  awk '/^MemTotal:/ {printf "%d", $2/1024}' "$(p /proc/meminfo)" 2>/dev/null || echo 0
}

os_codename() {   # subshell so os-release variables don't leak into the caller
  # shellcheck disable=SC1090
  ( . "$(p /etc/os-release)" 2>/dev/null && printf '%s' "${VERSION_CODENAME:-unknown}" ) || printf 'unknown'
}

# Bookworm and later keep firmware files in /boot/firmware; older releases used /boot.
boot_dir() {
  if [[ -f "$(p /boot/firmware/config.txt)" ]]; then echo /boot/firmware; else echo /boot; fi
}

# os_supported CODENAME ARCH -> 0 if Raspberry Pi OS Bookworm-or-later on arm64, or on a PC (x86_64) Debian 12+
# or Ubuntu 24.04+
os_supported() {
  local codename="$1" arch="$2"
  case "$arch" in
    aarch64|arm64) case "$codename" in bookworm|trixie|forky) return 0 ;; esac ;;
    x86_64|amd64) case "$codename" in bookworm|trixie|forky|noble|oracular|plucky|questing|resolute) return 0 ;; esac ;;
  esac
  return 1
}

# family_psu_note FAMILY -> human guidance on the Pi's own supply
family_psu_note() {
  case "$1" in
    pi5) echo "Pi 5: use a 5V/5A USB-C PD supply (27 W) to get full USB current for cameras and the SSD" ;;
    pi4) echo "Pi 4: use a 5.1V/3A USB-C supply; power the SSD and cameras from a powered hub or the SV241" ;;
    pc)  echo "PC: give it a steady supply of its own; a 12 V line shared with the mount dips when the mount slews" ;;
    *)   echo "unsupported board" ;;
  esac
}

# data_device_ok FAMILY DEVICE -> 0 if the data device type makes sense for the board
# Pi 4 has no PCIe slot (only the CM4 does), so an nvme device there implies a USB-NVMe bridge (shows as sdX).
data_device_ok() {
  local family="$1" dev="$2"
  [[ -z "$dev" ]] && return 0
  case "$dev" in
    /dev/nvme*) [[ "$family" == pi5 || "$family" == pc ]] || [[ "$(board_model)" == *"Compute Module 4"* ]] ;;
    /dev/sd*|/dev/mmcblk*) return 0 ;;
    *) return 1 ;;
  esac
}

# disk_of PARTITION -> parent disk (/dev/nvme0n1p2 -> /dev/nvme0n1, /dev/sda1 -> /dev/sda, /dev/mmcblk0p2 -> /dev/mmcblk0)
disk_of() {
  local d="$1"
  case "$d" in
    /dev/nvme*n*p*|/dev/mmcblk*p*) printf '%s' "${d%p*}" ;;
    /dev/sd*) printf '%s' "${d%%[0-9]*}" ;;
    *) printf '%s' "$d" ;;
  esac
}

# first_partition DISK -> /dev/nvme0n1p1 or /dev/sda1
first_partition() {
  case "$1" in
    /dev/nvme*|/dev/mmcblk*) printf '%sp1' "$1" ;;
    *) printf '%s1' "$1" ;;
  esac
}

# fake-hwclock >= 0.13 (Trixie) ships fake-hwclock-load.service + fake-hwclock-save.timer and masks the
# old fake-hwclock.service; Bookworm still has the single fake-hwclock.service.
fake_hwclock_units() {
  local d
  for d in /usr/lib/systemd/system /lib/systemd/system; do
    [[ -e "$(p "$d/fake-hwclock-load.service")" ]] && { echo "fake-hwclock-load.service fake-hwclock-save.timer"; return; }
  done
  echo fake-hwclock.service
}
