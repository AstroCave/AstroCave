#!/usr/bin/env bash
# Service account for later phases (INDI, PHD2, acave-api) + admin membership.
step_users() {
  local groups="dialout,plugdev,video,i2c,gpio" g have_groups=()
  # i2c and gpio exist on Raspberry Pi OS only (a PC has neither): join the groups this system has
  for g in ${groups//,/ }; do
    if [[ -n "$ACAVE_ROOT" ]] || getent group "$g" >/dev/null; then have_groups+=("$g"); fi
  done
  groups="$(IFS=,; printf '%s' "${have_groups[*]}")"
  if user_exists "$SERVICE_USER"; then
    info users.exists user="$SERVICE_USER"
  else
    act useradd --system --create-home --home-dir "/var/lib/$SERVICE_USER" --shell /usr/sbin/nologin "$SERVICE_USER"
  fi
  act usermod -aG "$groups" "$SERVICE_USER"
  [[ -n "$ADMIN_USER" ]] && act usermod -aG "$SERVICE_USER" "$ADMIN_USER"
  info users.ready service="$SERVICE_USER" admin="${ADMIN_USER:-none}" groups="$groups"
}
