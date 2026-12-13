#!/usr/bin/env bash
# Mount a USB drive, a Samba share or an NFS share at boot, for AstroCave's remote storage ("folder").
#
#   sudo ./remote-mount.sh usb LABEL [MOUNTPOINT]            a drive by its filesystem label (e.g. ASTRO)
#   sudo ./remote-mount.sh smb //HOST/SHARE USER [MOUNTPOINT] asks for the password (not shown, not echoed);
#                                                            USER "guest": a share open to everyone
#   sudo ./remote-mount.sh nfs HOST:/EXPORT [MOUNTPOINT]
#   sudo ./remote-mount.sh remove [MOUNTPOINT]
#
# MOUNTPOINT defaults to /mnt/astro. Each makes a systemd .mount + .automount pair (mounted on first use, so
# a missing drive or share never delays boot) with the files owned by the acave service user. The Samba
# password goes to /etc/acave/remote-smb.cred, readable by root only. Then, in AstroCave: Settings ->
# Remote storage -> "USB drive, Samba or NFS share", folder = MOUNTPOINT.
set -Eeuo pipefail

die() { echo "remote-mount: $*" >&2; exit 2; }
[[ $EUID -eq 0 ]] || die "run with sudo"
what="${1:-}"; shift || true
mp_default=/mnt/astro
svc_user=acave

unit_name() { systemd-escape --path --suffix="$2" "$1"; }

write_units() {   # $1 what  $2 where  $3 type  $4 options
  local mnt auto
  mnt="$(unit_name "$2" mount)"; auto="$(unit_name "$2" automount)"
  mkdir -p "$2"; chmod 755 "$2"
  cat > "/etc/systemd/system/$mnt" <<EOF
[Unit]
Description=AstroCave remote storage at $2
After=network-online.target
Wants=network-online.target

[Mount]
What=$1
Where=$2
Type=$3
Options=$4
TimeoutSec=30

[Install]
WantedBy=multi-user.target
EOF
  cat > "/etc/systemd/system/$auto" <<EOF
[Unit]
Description=AstroCave remote storage at $2 (mounted on first use)

[Automount]
Where=$2
TimeoutIdleSec=0

[Install]
WantedBy=multi-user.target
EOF
  systemctl daemon-reload
  systemctl enable --now "$auto"
  ls "$2" > /dev/null 2>&1 || true   # first use: mounts it
  # the automount point itself is always a mount (autofs): look for the real filesystem under it
  if findmnt -n -o FSTYPE --mountpoint "$2" | grep -vqx autofs; then
    echo "mounted at $2: in AstroCave set Remote storage -> folder -> $2"
  else
    echo "set up, but $2 did not mount: see  journalctl -u $mnt -n 20" >&2
    return 1
  fi
}

need() { command -v "$1" > /dev/null || { echo "installing $2"; apt-get install -y --no-install-recommends "$2"; }; }
ids() { echo "uid=$(id -u $svc_user),gid=$(id -g $svc_user)"; }

case "$what" in
  usb)
    label="${1:-}"; mp="${2:-$mp_default}"
    [[ -n "$label" ]] || die "give the drive's label (see: lsblk -o NAME,LABEL,FSTYPE,SIZE)"
    dev="/dev/disk/by-label/$label"
    [[ -e "$dev" ]] || die "no drive labelled $label is plugged in (see: lsblk -o NAME,LABEL,FSTYPE,SIZE)"
    fs="$(blkid -o value -s TYPE "$dev")"
    case "$fs" in
      vfat|exfat|ntfs|ntfs3) opts="nofail,noatime,$(ids),umask=022" ;;
      *) opts="nofail,noatime" ;;
    esac
    write_units "$dev" "$mp" auto "$opts" || exit 1
    [[ "$fs" =~ ^(vfat|exfat|ntfs|ntfs3)$ ]] || chown "$svc_user:$svc_user" "$mp"
    ;;
  smb)
    share="${1:-}"; user="${2:-}"; mp="${3:-$mp_default}"
    [[ "$share" == //*/* && -n "$user" ]] || die "usage: smb //HOST/SHARE USER [MOUNTPOINT]"
    need mount.cifs cifs-utils
    if [[ "$user" == guest ]]; then   # a share open to everyone (some NAS boxes have one by default)
      login="guest"
    else
      read -r -s -p "Password for $user on $share: " pw; echo
      install -d -m 0755 /etc/acave
      (umask 077; printf 'username=%s\npassword=%s\n' "$user" "$pw" > /etc/acave/remote-smb.cred)
      chmod 600 /etc/acave/remote-smb.cred
      unset pw
      login="credentials=/etc/acave/remote-smb.cred"
    fi
    # SMB 1 by a .local name fails ("No such device or address"): use the address, on port 445
    host="${share#//}"; host="${host%%/*}"; rest="${share#//"$host"}"
    ip="$(getent ahostsv4 "$host" | awk 'NR==1 {print $1}')"
    [[ -n "$ip" ]] || die "cannot find $host on the network"
    base="$login,$(ids),file_mode=0644,dir_mode=0755,_netdev,nofail,iocharset=utf8"
    # older NAS boxes may speak only an older SMB: newest first, then older ones
    for v in "" ",vers=3.0" ",vers=2.1" ",vers=2.0" ",vers=1.0,port=445" ",vers=1.0,port=139,servern=${host%%.*}"; do
      echo "trying SMB${v:+ ${v#,vers=}}..."
      if write_units "//$ip$rest" "$mp" cifs "$base$v" 2> /dev/null; then
        [[ "$v" == *vers=1.0* ]] && echo "note: the NAS only speaks SMB 1 (old); if its settings offer SMB 2/3, turn that on and run this again"
        exit 0
      fi
      systemctl stop "$(unit_name "$mp" automount)" "$(unit_name "$mp" mount)" 2> /dev/null || true
    done
    die "could not mount $share: check the share name, the user and password, or try the user guest (see: journalctl -k | grep CIFS)"
    ;;
  nfs)
    exp="${1:-}"; mp="${2:-$mp_default}"
    [[ "$exp" == *:/* ]] || die "usage: nfs HOST:/EXPORT [MOUNTPOINT]"
    need mount.nfs nfs-common
    write_units "$exp" "$mp" nfs "_netdev,nofail,noatime" || exit 1
    ;;
  remove)
    mp="${1:-$mp_default}"
    for u in "$(unit_name "$mp" automount)" "$(unit_name "$mp" mount)"; do
      systemctl disable --now "$u" 2> /dev/null || true
      rm -f "/etc/systemd/system/$u"
    done
    systemctl daemon-reload
    echo "removed the mount at $mp (the folder and anything in it stay)"
    ;;
  *) sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
