#!/usr/bin/env bash
# Install admin keys; disable password logins only when a key is present (never lock the owner out).
step_ssh() {
  local home keys_dst
  [[ -n "$ADMIN_USER" ]] || { warn ssh.no_admin hint="set ADMIN_USER or act via sudo"; return 0; }
  home="$(user_home "$ADMIN_USER")"; keys_dst="$home/.ssh/authorized_keys"
  if [[ -n "$SSH_AUTHORIZED_KEYS_FILE" ]]; then
    [[ -f "$SSH_AUTHORIZED_KEYS_FILE" ]] || ACAVE_EXIT=2 die ssh.keyfile_missing file="$SSH_AUTHORIZED_KEYS_FILE"
    grep -Eq '^(ssh-(ed25519|rsa)|ecdsa-sha2-|sk-)' "$SSH_AUTHORIZED_KEYS_FILE" || ACAVE_EXIT=2 die ssh.not_a_public_key file="$SSH_AUTHORIZED_KEYS_FILE"
    act install -d -m 700 -o "$ADMIN_USER" -g "$ADMIN_USER" "$home/.ssh"
    local existing=""; [[ -f "$(p "$keys_dst")" ]] && existing="$(cat "$(p "$keys_dst")")"
    { [[ -n "$existing" ]] && printf '%s\n' "$existing"; grep -vxF -f <(printf '%s\n' "$existing") "$SSH_AUTHORIZED_KEYS_FILE" || true; } \
      | write_file "$keys_dst" 600
    act chown "$ADMIN_USER:$ADMIN_USER" "$keys_dst"
  fi
  local nkeys=0
  [[ -f "$(p "$keys_dst")" ]] && nkeys="$(grep -cE '^(ssh-|ecdsa-|sk-)' "$(p "$keys_dst")" || true)"
  if [[ "$SSH_DISABLE_PASSWORD" == yes && "$nkeys" -gt 0 ]]; then
    printf 'PasswordAuthentication no\nKbdInteractiveAuthentication no\nPermitRootLogin no\nX11Forwarding no\n' \
      | write_file /etc/ssh/sshd_config.d/10-acave.conf 644
    act sshd -t
    act systemctl reload ssh
    info ssh.key_only admin="$ADMIN_USER" keys="$nkeys"
  else
    warn ssh.password_still_enabled admin="$ADMIN_USER" keys="$nkeys" hint="add a key (SSH_AUTHORIZED_KEYS_FILE) to switch to key-only login"
  fi
  act systemctl enable ssh
}
