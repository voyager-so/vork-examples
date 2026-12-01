"""Minimal Radiance .hdr (RGBE, new-style RLE) reader -> float32 HxWx3."""
import numpy as np
def read_hdr(path):
    data = open(path, 'rb').read()
    i = data.index(b'\n\n') + 2
    j = data.index(b'\n', i); res = data[i:j].split(); i = j + 1
    H, Wd = int(res[1]), int(res[3])
    out = np.zeros((H, Wd, 4), np.uint8)
    for y in range(H):
        assert data[i] == 2 and data[i + 1] == 2
        i += 4
        for c in range(4):
            x = 0
            while x < Wd:
                n = data[i]; i += 1
                if n > 128:
                    n -= 128; out[y, x:x + n, c] = data[i]; i += 1
                else:
                    out[y, x:x + n, c] = np.frombuffer(data, np.uint8, n, i); i += n
                x += n
    e = out[..., 3].astype(np.int32)
    f = np.where(e > 0, np.ldexp(1.0, e - 136), 0.0)
    return (out[..., :3] * f[..., None]).astype(np.float32)


def write_hdr(path, img):
    """Flat (non-RLE) Radiance RGBE writer."""
    img = np.asarray(img, np.float32)
    H, Wd, _ = img.shape
    m = img.max(-1)
    e = np.ceil(np.log2(np.maximum(m, 1e-32)))
    e = np.where(m < 1e-32, -128, e)
    sc = np.divide(256.0, np.exp2(e), out=np.zeros_like(m), where=m >= 1e-32)
    rgbe = np.zeros((H, Wd, 4), np.uint8)
    rgbe[..., :3] = np.clip(img * sc[..., None], 0, 255).astype(np.uint8)
    rgbe[..., 3] = np.where(m < 1e-32, 0, e + 128).astype(np.uint8)
    with open(path, 'wb') as f:
        f.write(b'#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n' + f'-Y {H} +X {Wd}\n'.encode())
        f.write(rgbe.tobytes())
