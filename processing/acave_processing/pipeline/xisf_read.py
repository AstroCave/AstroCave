"""Read an uncompressed XISF image (float32 / uint16, planar) into numpy: (channels, h, w)."""
import re, struct, sys
import numpy as np

def read(path, step=1):
    with open(path, "rb") as f:
        sig = f.read(8); n = struct.unpack("<I", f.read(4))[0]; f.read(4); hdr = f.read(n).decode("utf-8", "replace")
    m = re.search(r'<Image\b([^>]*)>', hdr); a = m.group(1)
    geom = [int(x) for x in re.search(r'geometry="([^"]+)"', a).group(1).split(":")]
    fmt = re.search(r'sampleFormat="([^"]+)"', a).group(1)
    loc = re.search(r'location="attachment:(\d+):(\d+)"', a)
    if re.search(r'compression="', a):
        raise SystemExit("compressed XISF: not handled")
    w, h, c = geom[0], geom[1], geom[2] if len(geom) > 2 else 1
    dt = {"Float32": "<f4", "UInt16": "<u2", "Float64": "<f8"}[fmt]
    mm = np.memmap(path, dtype=dt, mode="r", offset=int(loc.group(1)), shape=(c, h, w))
    return np.asarray(mm[:, ::step, ::step]) if step > 1 else mm

if __name__ == "__main__":
    for p in sys.argv[1:]:
        x = read(p, 4); print(p.split("/")[-1], x.shape, [f"{np.median(ch):.2e}" for ch in x])
