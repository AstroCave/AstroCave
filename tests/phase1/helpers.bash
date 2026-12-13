# Shared bats helpers: build a fake Raspberry Pi filesystem tree for provision.sh --root.
PHASE1="$(cd "$BATS_TEST_DIRNAME/../../phase1" && pwd)"

# make_root DIR MODEL [ARCH] [CODENAME]
make_root() {
  local r="$1" model="$2" arch="${3:-aarch64}" codename="${4:-bookworm}"
  mkdir -p "$r"/{proc/device-tree,etc,boot/firmware,home/pi,.fixture}
  printf '%s\0' "$model" >"$r/proc/device-tree/model"
  printf '10000000c0ffee42\0' >"$r/proc/device-tree/serial-number"
  printf 'MemTotal:        8045056 kB\n' >"$r/proc/meminfo"
  printf 'PRETTY_NAME="Debian GNU/Linux 12 (%s)"\nVERSION_CODENAME=%s\nID=debian\n' "$codename" "$codename" >"$r/etc/os-release"
  printf '# stock config\ndtparam=audio=on\n[cm4]\notg_mode=1\n[all]\n' >"$r/boot/firmware/config.txt"
  printf 'console=serial0,115200 console=tty1 root=PARTUUID=abcd-02 rootfstype=ext4 fsck.repair=yes rootwait\n' >"$r/boot/firmware/cmdline.txt"
  printf 'root:x:0:0::/root:/bin/bash\npi:x:1000:1000::/home/pi:/bin/bash\n' >"$r/etc/passwd"
  printf 'proc /proc proc defaults 0 0\nPARTUUID=abcd-02 / ext4 defaults,noatime 0 1\n' >"$r/etc/fstab"
  printf '127.0.0.1 localhost\n' >"$r/etc/hosts"
  printf '%s\n' "$arch" >"$r/.fixture/arch"
  printf '/dev/mmcblk0p2\n' >"$r/.fixture/root_source"
  printf '/dev/mmcblk0\n/dev/sda\n/dev/nvme0n1\n' >"$r/.fixture/block_devices"
}

# write_conf FILE KEY=VAL...   (starts from the example config)
write_conf() {
  local f="$1"; shift
  cp "$PHASE1/config/acave.conf.example" "$f"
  local kv
  for kv in "$@"; do
    local k="${kv%%=*}"
    grep -v "^${k}=" "$f" >"$f.tmp"; mv "$f.tmp" "$f"
    printf '%s\n' "$kv" >>"$f"
  done
}

provision() { SUDO_USER=pi run "$PHASE1/provision.sh" "$@"; }

# make_pc_root DIR [VENDOR] [PRODUCT] [CODENAME]: a fake x86 PC (no device tree; firmware names in DMI)
make_pc_root() {
  local r="$1" vendor="${2:-Fanless Mini PC}" product="${3:-Model X2}" codename="${4:-noble}"
  make_root "$r" unused x86_64 "$codename"
  rm -rf "$r/proc/device-tree" "$r/boot/firmware"
  mkdir -p "$r/sys/class/dmi/id"
  printf '%s\n' "$vendor" >"$r/sys/class/dmi/id/sys_vendor"
  printf '%s\n' "$product" >"$r/sys/class/dmi/id/product_name"
  printf '0123456789abcdef0123456789abcd99\n' >"$r/etc/machine-id"
  printf 'PRETTY_NAME="Ubuntu 24.04.5 LTS"\nVERSION_CODENAME=%s\nID=ubuntu\nVERSION_ID="24.04"\n' "$codename" >"$r/etc/os-release"
  printf '/dev/mmcblk0p3\n' >"$r/.fixture/root_source"
}
