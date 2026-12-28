"""Reads the tensor index of a GGUF file (local path or first 30 MB from Hugging Face) -> {name: (type, dims, absolute offset)}. Data only, nothing is executed."""
import struct, sys, json
BPB = {12: ('Q4_K', 144), 11: ('Q3_K', 110), 10: ('Q2_K', 84), 8: ('Q8_0', 272), 0: ('F32', 1024), 1: ('F16', 512), 30: ('BF16', 512)}   # bytes per 256 weights
FM = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
def index(d):
    p = [8]; meta = {}
    def u(c): v = struct.unpack_from('<' + c, d, p[0])[0]; p[0] += struct.calcsize('<' + c); return v
    def s(): n = u('Q'); v = bytes(d[p[0]:p[0] + n]); p[0] += n; return v.decode('utf-8', 'replace')
    def val(t):
        if t == 8: return s()
        if t == 9:
            e, n = u('I'), u('Q'); r = [val(e) for _ in range(n)]; return r if n < 64 else n
        return u(FM[t])
    nt, nk = u('Q'), u('Q')
    for _ in range(nk): k = s(); meta[k] = val(u('I'))
    T = {}
    for _ in range(nt): n = s(); dims = [u('Q') for _ in range(u('I'))]; t = u('I'); T[n] = (t, dims, u('Q'))
    al = meta.get('general.alignment', 32); base = (p[0] + al - 1) // al * al
    return meta, {k: (t, dm, base + o) for k, (t, dm, o) in T.items()}
