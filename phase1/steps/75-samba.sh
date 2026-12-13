#!/usr/bin/env bash
step_samba() {
  [[ "$SAMBA_ENABLE" == yes ]] || { info samba.disabled; return 0; }
  sed -e "s|@@DATA_MOUNT@@|$DATA_MOUNT|" -e "s|@@SERVICE_GROUP@@|$SERVICE_USER|g" "$PHASE1_DIR/templates/smb.conf.block" \
    | write_file /etc/samba/smb.conf.d/acave.conf 644
  # At the end of smb.conf, under its own [global] header: the include is then read in global context
  # (not inside the stock [print$] share) and its settings come after Debian's, so ours win
  # (e.g. "map to guest = never" over the stock "bad user").
  set_block /etc/samba/smb.conf <<<$'[global]\ninclude = /etc/samba/smb.conf.d/acave.conf'
  act testparm -s --suppress-prompt
  act systemctl enable --now smbd
  info samba.ready share=acave-data path="$DATA_MOUNT" access="members of group $SERVICE_USER"
  [[ -n "$ADMIN_USER" ]] && info samba.password hint="set a share password once: sudo smbpasswd -a $ADMIN_USER"
  return 0
}
