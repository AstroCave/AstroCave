#!/usr/bin/env bats
load helpers

setup() {
  source "$PHASE1/lib/common.sh"; source "$PHASE1/lib/platform.sh"
  ACAVE_ROOT="$BATS_TEST_TMPDIR/root"
}

@test "board_family maps every supported model and rejects others" {
  [ "$(board_family 'Raspberry Pi 5 Model B Rev 1.0')" = pi5 ]
  [ "$(board_family 'Raspberry Pi 500 Rev 1.0')" = pi5 ]
  [ "$(board_family 'Raspberry Pi Compute Module 5 Rev 1.0')" = pi5 ]
  [ "$(board_family 'Raspberry Pi 4 Model B Rev 1.5')" = pi4 ]
  [ "$(board_family 'Raspberry Pi 400 Rev 1.1')" = pi4 ]
  [ "$(board_family 'Raspberry Pi Compute Module 4 Rev 1.0')" = pi4 ]
  [ "$(board_family 'Raspberry Pi 3 Model B Plus Rev 1.3')" = unsupported ]
  [ "$(board_family 'ZWO AirPlus-RK3568 (Linux)')" = unsupported ]
}

@test "board_model strips the device-tree NUL terminator" {
  make_root "$ACAVE_ROOT" "Raspberry Pi 4 Model B Rev 1.5"
  [ "$(board_model)" = "Raspberry Pi 4 Model B Rev 1.5" ]
  [ "$(board_serial)" = "c0ffee42" ]
}

@test "os_supported: 64-bit Bookworm or later only" {
  os_supported bookworm aarch64
  os_supported trixie arm64
  ! os_supported bullseye aarch64
  ! os_supported bookworm armv7l
}

@test "disk_of and first_partition handle sd, nvme and mmc names" {
  [ "$(disk_of /dev/sda1)" = /dev/sda ]
  [ "$(disk_of /dev/nvme0n1p2)" = /dev/nvme0n1 ]
  [ "$(disk_of /dev/mmcblk0p2)" = /dev/mmcblk0 ]
  [ "$(first_partition /dev/sda)" = /dev/sda1 ]
  [ "$(first_partition /dev/nvme0n1)" = /dev/nvme0n1p1 ]
}

@test "data_device_ok: NVMe only on Pi 5 (and CM4), USB SSD everywhere" {
  make_root "$ACAVE_ROOT" "Raspberry Pi 4 Model B Rev 1.5"
  ! data_device_ok pi4 /dev/nvme0n1
  data_device_ok pi4 /dev/sda
  data_device_ok pi4 ""
  data_device_ok pi5 /dev/nvme0n1
  ! data_device_ok pi5 /dev/loop0
  make_root "$ACAVE_ROOT" "Raspberry Pi Compute Module 4 Rev 1.0"
  data_device_ok pi4 /dev/nvme0n1
}

@test "boot_dir prefers /boot/firmware (Bookworm) and falls back to /boot" {
  make_root "$ACAVE_ROOT" "Raspberry Pi 5 Model B Rev 1.0"
  [ "$(boot_dir)" = /boot/firmware ]
  rm "$ACAVE_ROOT/boot/firmware/config.txt"
  [ "$(boot_dir)" = /boot ]
}

@test "a PC: model from the firmware's names, family pc, serial from the machine id" {
  make_pc_root "$ACAVE_ROOT" "Fanless Mini PC" "Model X2"
  [ "$(board_model)" = "Fanless Mini PC Model X2 (PC)" ]
  [ "$(board_family "$(board_model)")" = pc ]
  [ "$(board_serial)" = "89abcd99" ]
}

@test "os_supported: a PC needs x86_64 with Debian 12+ or Ubuntu 24.04+" {
  os_supported noble x86_64
  os_supported bookworm amd64
  os_supported trixie x86_64
  ! os_supported jammy x86_64
  ! os_supported noble aarch64      # Ubuntu on a Pi is not a supported setup
  ! os_supported noble i686
}

@test "a PC may keep captures on an NVMe drive" {
  make_pc_root "$ACAVE_ROOT"
  data_device_ok pc /dev/nvme0n1
  data_device_ok pc /dev/sda
}
