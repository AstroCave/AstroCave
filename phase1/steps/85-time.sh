#!/usr/bin/env bash
# Pi 5: on-board RTC (needs a coin cell). Pi 4: optional DS3231 HAT, else fake-hwclock. A PC has its own clock.

step_time() {
  local units
  act timedatectl set-ntp true
  case "$FAMILY:$PI4_RTC_HAT" in
    pc:*)         info time.rtc source="the PC's own battery-backed clock" ;;
    pi5:*)        info time.rtc source="Pi 5 on-board RTC" hint="fit the official RTC battery to keep time without network" ;;
    pi4:ds3231)   read -ra units <<<"$(fake_hwclock_units)"
                  act systemctl disable --now "${units[@]}" 2>/dev/null || true
                  info time.rtc source="DS3231 HAT (i2c-rtc overlay, active after reboot)" ;;
    pi4:*)        read -ra units <<<"$(fake_hwclock_units)"
                  act systemctl enable "${units[@]}"
                  warn time.rtc source="fake-hwclock" units="${units[*]}" hint="time is approximate after power loss until NTP/GPS sync; plate solving and GoTo need correct time" ;;
  esac
}
