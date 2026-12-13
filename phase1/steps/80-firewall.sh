#!/usr/bin/env bash
render_nftables() {
  local v4="" v6="" c
  for c in $LAN_CIDRS; do if [[ "$c" == *:* ]]; then v6+="${v6:+, }$c"; else v4+="${v4:+, }$c"; fi; done
  [[ -n "$v4" ]] || v4="127.0.0.0/8"; [[ -n "$v6" ]] || v6="::1/128"
  sed -e "s|@@LAN4@@|$v4|" -e "s|@@LAN6@@|$v6|" "$PHASE1_DIR/templates/nftables.conf"
}
step_firewall() {
  [[ "$FIREWALL_ENABLE" == yes ]] || { warn firewall.disabled; return 0; }
  render_nftables | write_file /etc/nftables.conf 755
  # local openings (kept across installs: this folder is never written by AstroCave)
  act mkdir -p /etc/acave/firewall.d
  act nft -c -f /etc/nftables.conf
  act systemctl enable --now nftables
  act systemctl restart nftables
  # the template starts with "flush ruleset", which also removes Tailscale's own rules: it puts them back on restart
  # (for rigs reached over Tailscale)
  if systemctl list-unit-files tailscaled.service >/dev/null 2>&1 && systemctl is-active --quiet tailscaled; then
    act systemctl restart tailscaled
  fi
  info firewall.ready open="22,5353/udp,80/443/8080(LAN+Tailscale),139/445(LAN),53/67(hotspot)" closed="7624(INDI),4400(PHD2)" local="$(ls /etc/acave/firewall.d/*.nft 2>/dev/null | xargs -n1 basename 2>/dev/null | tr '\n' ' ')"
}
