"""Repacks expert tensors of the GGUF (Q2_K/Q3_K/Q4_K) without loss into the layout the kernels read. Used by fetch_weights.py.
  python engine/pack_q.py          check on random bytes: both formats decode to the same numbers"""
import numpy as np
PARTS = (('gate', 512, 2048), ('up', 512, 2048), ('down', 2048, 512))      # name, N rows, K columns
NL, NE, NW = 40, 256, 512 * 2048
BS = {2: 84, 3: 110, 4: 144}                                                # GGUF bytes per 256 weights
GT = {10: 2, 11: 3, 12: 4}                                                  # GGUF type id -> bits
_B = {2: (64, 16, 4), 4: (128, 16, 4), 3: (64, 32, 16, 2)}                  # packed bytes per 256 weights, field by field
_F = {2: ('W', 'S', 'D'), 4: ('W', 'S', 'D'), 3: ('Lo', 'Hi', 'S', 'D')}

def part_offsets(t):
    """Byte offsets of the fields inside one part (the same for gate, up and down) plus 'size'. t = 2, 3 or 4."""
    o, r = 0, {}
    for f, b in zip(_F[t], _B[t]): r[f] = o; o += b * (NW // 256)
    r['size'] = o; return r

def _put(out, off, a, dt, N):                                               # a: bytes of rows x fields -> stored as [column][row]
    v = np.ascontiguousarray(a).reshape(N, -1).view(dt).T
    out[off:off + v.size * v.itemsize].view(dt).reshape(v.shape)[...] = v

def pack_part(raw, t, N, out):
    """raw: GGUF bytes of one expert matrix (uint8), out: uint8 view with part_offsets(t)['size'] bytes."""
    b = raw.reshape(-1, BS[t]); nb = len(b); o = part_offsets(t)
    if t == 2:
        v = np.ascontiguousarray(b[:, 16:80]).view('<u4').reshape(nb, 2, 2, 4)                  # [128er][half][4 weights]
        w = np.empty((nb, 2, 4, 2, 4), np.uint8)
        for j in range(4):
            x = (v >> np.uint32(2 * j)) & np.uint32(0x03030303)
            w[:, :, j] = (x | x >> np.uint32(6) | x >> np.uint32(12) | x >> np.uint32(18)) & np.uint32(255)
        _put(out, o['W'], w, '<u8', N); _put(out, o['S'], b[:, :16], '<u4', N); _put(out, o['D'], b[:, 80:84], '<u4', N)
    elif t == 3:
        v = np.ascontiguousarray(b[:, 32:96]).view('<u4').reshape(nb, 2, 2, 4); h = np.ascontiguousarray(b[:, :32]).view('<u4').reshape(nb, 2, 4)
        lo, hi = np.zeros((nb, 2, 4, 2), '<u4'), np.zeros((nb, 2, 4), '<u4')
        for j in range(4):
            for q in range(4):
                lo[:, :, j] |= ((v[..., q] >> np.uint32(2 * j)) & np.uint32(0x03030303)) << np.uint32(2 * q)
                for n in range(2):
                    for z in range(2): hi[:, n, j] |= ((h[:, z, q] >> np.uint32(j + 4 * n)) & np.uint32(0x01010101)) << np.uint32(q + 4 * z)
        s = b[:, 96:108]; sc = np.empty((nb, 16), np.uint8); sc[:, :8] = s[:, :8] & 15; sc[:, 8:] = s[:, :8] >> 4
        for g in range(4): sc[:, 4 * g:4 * g + 4] |= ((s[:, 8:] >> (2 * g)) & 3) << 4
        sc -= 32                                                                                # wraps to int8
        _put(out, o['Lo'], lo, '<u8', N); _put(out, o['Hi'], hi, '<u4', N); _put(out, o['S'], sc, '<u4', N); _put(out, o['D'], b[:, 108:110], '<u2', N)
    else:
        q = b[:, 16:].reshape(nb, 4, 32); w = np.empty((nb, 4, 2, 16), np.uint8); e, u = q[..., ::2], q[..., 1::2]
        w[:, :, 0] = (e & 15) | (u << 4); w[:, :, 1] = (e >> 4) | (u & 0xF0)
        s = b[:, 4:16]; sm = np.empty((nb, 8, 2), np.uint8)
        sm[:, :4] = np.stack([s[:, :4] & 63, s[:, 4:8] & 63], -1)
        sm[:, 4:] = np.stack([(s[:, 8:] & 15) | (s[:, :4] >> 6) << 4, (s[:, 8:] >> 4) | (s[:, 4:8] >> 6) << 4], -1)
        _put(out, o['W'], w, '<u8', N); _put(out, o['S'], sm, '<u4', N); _put(out, o['D'], b[:, :4], '<u4', N)

# ---- check: both sides weight by weight, written independently of pack_part
def ref_gguf(raw, t, N):
    """dequantize_row_q{2,3,4}_K of ggml-quants.c, loops as there, vectorised over blocks only."""
    x = raw.reshape(-1, BS[t]); y = np.empty((len(x), 256), np.float32); f = lambda i: x[:, i:i + 2].copy().view('<f2')[:, 0].astype(np.float32); F = lambda a: a.astype(np.float32)
    p = 0
    if t == 4:
        d, mi, s, q = f(0), f(2), x[:, 4:16], x[:, 16:]
        def sm(j): return (s[:, j] & 63, s[:, j + 4] & 63) if j < 4 else ((s[:, j + 4] & 15) | ((s[:, j - 4] >> 6) << 4), (s[:, j + 4] >> 4) | ((s[:, j] >> 6) << 4))
        for j in range(4):
            for hi in range(2):
                sc, m = sm(2 * j + hi)
                for l in range(32): c = q[:, 32 * j + l]; y[:, p] = d * F(sc) * F(c >> 4 if hi else c & 15) - mi * F(m); p += 1
        return y.reshape(N, -1)
    if t == 2: s, q, d, mi = x[:, :16], x[:, 16:80], f(80), f(82)
    else:
        hm, q, d = x[:, :32], x[:, 32:96], f(108); a = x[:, 96:108].copy().view('<u4'); k1, k2 = np.uint32(0x03030303), np.uint32(0x0f0f0f0f); tm = a[:, 2]; R = lambda v, n: v >> np.uint32(n)
        s = np.stack([(a[:, 0] & k2) | ((tm & k1) << np.uint32(4)), (a[:, 1] & k2) | ((R(tm, 2) & k1) << np.uint32(4)), (R(a[:, 0], 4) & k2) | ((R(tm, 4) & k1) << np.uint32(4)), (R(a[:, 1], 4) & k2) | ((R(tm, 6) & k1) << np.uint32(4))], 1).view(np.int8)
    k = 0
    for n in range(2):
        for j in range(4):
            for h in range(2):
                sc = s[:, k]; k += 1
                for l in range(16 * h, 16 * h + 16):
                    c = F((q[:, 32 * n + l] >> (2 * j)) & 3)
                    if t == 2: y[:, p] = d * F(sc & 15) * c - mi * F(sc >> 4)
                    else: y[:, p] = d * (F(sc) - 32) * (c - np.where(hm[:, l] & (1 << (j + 4 * n)), 0, 4).astype(np.float32))
                    p += 1
    return y.reshape(N, -1)

def ref_packed(part, t, N):
    """Decodes a part by the formulas of the contract, one weight column at a time."""
    K = NW // N; o = part_offsets(t); y = np.empty((N, K), np.float32); F = lambda a: a.astype(np.float32)
    g = lambda f, dt, cols, *r: np.frombuffer(part, dt, int(np.prod((cols, N) + r)), o[f]).reshape((cols, N) + r)
    if t == 3: Lo, Hi, S, D = g('Lo', '<u4', K // 32, 2), g('Hi', '<u4', K // 32), g('S', 'i1', K // 64, 4), g('D', '<f2', K // 256)
    else: W, S, D = g('W', '<u4', K // 64 * t, 2), g('S', '<u4', K // 64), g('D', '<f2', K // 256, 2)
    for k in range(K):
        if t == 3:
            z, w = k % 32 // 16, k % 16; j, i = w // 4, w % 4
            c = ((Lo[k // 32, :, z] >> np.uint32(8 * i + 2 * j)) & 3) | (((Hi[k // 32] >> np.uint32(8 * i + j + 4 * z)) & 1) << np.uint32(2))
            y[:, k] = F(D[k // 256]) * F(S[k // 64, :, k % 64 // 16]) * (F(c) - 4)
        else:
            n = 32 // t; wd = k // n; q = (W[wd // 2, :, wd % 2] >> np.uint32(t * (k % n))) & np.uint32(2 ** t - 1); u = S[k // 64]
            if t == 2: u = u >> np.uint32(8 * (k % 64 // 16)); sc, mn = u & 15, (u >> np.uint32(4)) & 15
            else: u = u >> np.uint32(16 * (k % 64 // 32)); sc, mn = u & 255, (u >> np.uint32(8)) & 255
            y[:, k] = F(D[k // 256, :, 0]) * F(sc) * F(q) - F(D[k // 256, :, 1]) * F(mn)
    return y

def compare(raw, part, t, N, tag):
    a, b = ref_gguf(raw, t, N), ref_packed(part, t, N); ok = np.isfinite(a).all() and np.array_equal(a, b)
    print(f'{"OK  " if ok else "FAIL"} {tag} Q{t}_K N={N}: max diff {np.abs(a - b).max():.3g}, rms {np.sqrt((a.astype(np.float64) ** 2).mean()):.4g}', flush=True)
    if not ok: raise SystemExit('check failed')

def test_random():
    rng = np.random.default_rng(1); do = {2: (80, 82), 3: (108,), 4: (0, 2)}
    for t in (2, 3, 4):
        for N in (512, 2048):
            raw = rng.integers(0, 256, (NW // 256, BS[t]), np.uint8)
            for i in do[t]: raw[:, i:i + 2] = (rng.random((len(raw), 1)) * 1e-2 + 1e-4).astype('<f2').view(np.uint8)
            out = np.empty(part_offsets(t)['size'], np.uint8); pack_part(raw.reshape(-1), t, N, out); compare(raw.reshape(-1), out, t, N, 'random')

if __name__ == '__main__': test_random()
