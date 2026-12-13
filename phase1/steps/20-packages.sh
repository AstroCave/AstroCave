#!/usr/bin/env bash
step_packages() {
  local pkgs=(network-manager avahi-daemon nftables openssh-server rsync jq curl git
              python3-venv python3-pip i2c-tools usbutils smartmontools exfatprogs parted)
  [[ "$SAMBA_ENABLE" == yes ]] && pkgs+=(samba)
  [[ "$FAMILY" == pi5 || "$FAMILY" == pc ]] && pkgs+=(nvme-cli)
  [[ "$FAMILY" == pc ]] && pkgs+=(iw)          # sets the Wi-Fi country (no raspi-config on a PC)
  [[ "$FAMILY" == pi4 && "$PI4_RTC_HAT" == none ]] && pkgs+=(fake-hwclock)
  info packages.install count="${#pkgs[@]}"
  act env DEBIAN_FRONTEND=noninteractive apt-get update -q \
  || warn apt.update_failed hint="package lists not refreshed (the package servers did not answer): installing from the lists already here"
  act env DEBIAN_FRONTEND=noninteractive apt-get install --no-upgrade -y -q --no-install-recommends "${pkgs[@]}"
  # brltty (braille displays; Ubuntu and Debian desktops ship it) claims CH340/CH341 USB serial chips at boot and
  # unbinds the serial driver: the SV241 power box then has no tty and reads as disconnected.
  # Purging a package that is not installed is a no-op.
  act env DEBIAN_FRONTEND=noninteractive apt-get purge -y -q brltty
  # smartd (drive health) exits with status 17 when it finds no drive it can check (eMMC, SD cards, most USB card
  # readers): a failed service at every boot. That exit is normal here; with a SATA or NVMe
  # drive it keeps watching it as before. Type simple, because under the stock Type=notify an exit before
  # smartd says "ready" counts as failed whatever its status.
  write_file /etc/systemd/system/smartmontools.service.d/acave.conf 644 <<'CONF'
# AstroCave: "no devices to monitor" (exit 17) is not a failure (eMMC / SD only)
[Service]
Type=simple
SuccessExitStatus=17
CONF
  act systemctl daemon-reload
}

