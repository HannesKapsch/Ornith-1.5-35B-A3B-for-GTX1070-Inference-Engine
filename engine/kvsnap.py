"""Compressed session snapshots: KV cache + DeltaNet state of a conversation, so reopening it takes seconds instead of a
prefill (150k tokens ~23 min). Lossy (~1-2 % perplexity at STEP 0.5).

Codec per full-attention layer, K/V and kv head: the int8 rows (x = int8 * scale per 32 dims) are un-rotated (K: RoPE),
projected on a per-session KLT basis (PCA, frozen after the first 4096 tokens), divided by their RMS, rounded with
STEP and stored as int8 component-major; the original fp16 scales are kept, so on load small errors round back to the
exact int8 value. Storage is per 4096-token chunk (like the KV arena), so after each answer only new chunks are added.
Folder <sid>.kv/: meta.json, basis.pt, c<k>.xz (full chunks), tail.xz (the last, partial chunk), state.pt (DeltaNet
state + conv state in fp16, RoPE state). The GPU does the transforms; the CPU only compresses (lzma) and writes files.

Two modes (save(..., mode=)): 'packed' = the codec above; 'exact' = the cache rows, the linear-attention state (fp32) and
the fp16 ring as they are, bit-identical after load, ~2.5x the size. load() recognises the mode of each folder. The files
that change on every save carry the token count in their name and meta.json is written last, so a save that was cut off
leaves the previous snapshot intact."""
import os, io, json, lzma, shutil, hashlib, threading, queue
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch

STEP = float(os.environ.get('KVSNAP_STEP', 0.5))
from kv4 import KVB
import kv4
FMT = 2 if KVB == 8 else 3                         # 3: 4-bit cache rows (always exact); exact snapshots of format 2 are converted on load
TAG = None                                         # fingerprint of the weights in use (set_engine): a state only fits the weights that made it


def set_engine(root=None):
    """call once before scanning / loading: integer matrices and expert file become part of every snapshot"""
    global TAG
    here = root or os.path.dirname(os.path.abspath(__file__)); h = hashlib.sha1()
    q = os.environ.get('ORNITH_EXPERTS_Q') or os.path.join(os.path.dirname(here), 'experts_q.bin')
    p = q[:-4] + '.json'
    if os.path.isfile(p): h.update(open(p, 'rb').read())
    h.update(b'|')
    h.update(f"{os.path.getsize(q) if os.path.isfile(q) else 0}|KINT{os.environ.get('KINT', '6')}".encode())
    TAG = h.hexdigest()[:16]; return TAG
_pool = ThreadPoolExecutor(max(2, (os.cpu_count() or 4) - 2))
_jobs = queue.Queue()
_inflight = threading.BoundedSemaphore(6)          # chunk payloads waiting for compression (each ~45 MB raw)


def _worker():
    while True:
        fn, args = _jobs.get()
        try:
            fn(*args)
        except Exception:
            import traceback; traceback.print_exc()
        finally:
            _jobs.task_done()


threading.Thread(target=_worker, daemon=True).start()


def wait():
    """block until all background writes are on disk"""
    _jobs.join()


def ctx_hash(ids):
    return hashlib.sha1(np.asarray(ids, dtype=np.int32).tobytes()).hexdigest()


def _blocks(e, c):
    """(i, which, int8 values [2, CK, 256], fp16 scales [2, CK, 8]) of every full-attention layer i, K (0) / V (1), in chunk c"""
    nf, CK = e.nfull, e.CK
    P = kv4.Rows.kv_parts(e, c)
    sb = P[2].numel() // nf; kb = 16 * sb                     # 256 + 16 bytes per row (int8) or 128 + 8 (KVB=4)
    for i in range(nf):
        for which in (0, 1):
            yield i, which, P[which][i * kb:(i + 1) * kb].view(torch.int8).view(2, CK, -1), P[2 + which][i * sb:(i + 1) * sb].view(torch.float16).view(2, CK, -1)


def _rope(e, x, rows, sign):
    """rotate (sign +1, like attn_prep) or un-rotate (sign -1) dims 0..63 of K rows x [m, 256] in place"""
    c, s = e.cos[rows], e.sin[rows]
    a, b = x[:, :32].clone(), x[:, 32:64].clone()
    x[:, :32] = a * c - sign * b * s
    x[:, 32:64] = b * c + sign * a * s
    return x


def _deq(v, s):
    return (v.float().view(-1, 8, 32) * s.float().unsqueeze(-1)).view(-1, 256)


def _basis(e, n):
    """per (layer, K/V, head): mean, KLT basis, rms from the first min(n, 16384) tokens"""
    m = min(n, 16384)
    B = {}
    acc = {}
    for c in range((m + e.CK - 1) // e.CK):
        k = min(e.CK, m - c * e.CK)
        rows = e.rp[c * e.CK:c * e.CK + k].long()
        for i, which, v, s in _blocks(e, c):
            for h in range(2):
                x = _deq(v[h, :k], s[h, :k])
                if which == 0: x = _rope(e, x, rows, -1)
                acc.setdefault((i, which, h), []).append(x)
    for key, xs in acc.items():
        x = torch.cat(xs)
        mu = x.mean(0)
        xc = x - mu
        rms = float(xc.pow(2).mean().sqrt()) or 1.0
        _, P = torch.linalg.eigh((xc.T @ xc) / len(xc))
        B[key] = (mu, P.flip(1).contiguous(), rms)
    return B


def _encode_chunk(e, B, c, k):
    """chunk c (first k tokens) -> raw bytes (q component-major int8 + fp16 scales, all blocks)"""
    rows = e.rp[c * e.CK:c * e.CK + k].long()
    parts = []
    for i, which, v, s in _blocks(e, c):
        for h in range(2):
            mu, P, rms = B[(i, which, h)]
            x = _deq(v[h, :k], s[h, :k])
            if which == 0: x = _rope(e, x, rows, -1)
            q = torch.round(((x - mu) @ P) / (rms * STEP)).clamp_(-127, 127).to(torch.int8)
            parts.append(q.T.contiguous().cpu().numpy().tobytes())
            parts.append(s[h, :k].contiguous().cpu().numpy().tobytes())
    return b''.join(parts)


def _decode_chunk(e, B, c, k, raw):
    rows = e.rp[c * e.CK:c * e.CK + k].long()
    off = 0
    for i, which, v, s in _blocks(e, c):
        for h in range(2):
            mu, P, rms = B[(i, which, h)]
            q = torch.frombuffer(bytearray(raw[off:off + 256 * k]), dtype=torch.int8).view(256, k).T.to(v.device); off += 256 * k
            sc = torch.frombuffer(bytearray(raw[off:off + 16 * k]), dtype=torch.float16).view(k, 8).to(v.device); off += 16 * k
            x = (q.float() * (rms * STEP)) @ P.T + mu
            if which == 0: x = _rope(e, x, rows, +1)
            v[h, :k] = torch.round(x.view(-1, 8, 32) / sc.float().unsqueeze(-1)).clamp_(-127, 127).to(torch.int8).view(k, 256)
            s[h, :k] = sc


def _raw_chunk(e, c, k):
    """chunk c (first k tokens) as it is in the cache: int8 rows + fp16 scales of all blocks, one array"""
    return torch.cat([t[:, :k].reshape(-1).view(torch.uint8).cpu() for _, _, v, s in _blocks(e, c) for t in (v, s)]).numpy()


def _unraw_chunk(e, c, k, raw):
    d = torch.frombuffer(raw, dtype=torch.uint8).to(e.arena.device)
    off = 0
    for _, _, v, s in _blocks(e, c):
        for t in (v, s):
            m = 2 * k * t.shape[2] * t.element_size()
            t[:, :k] = d[off:off + m].view(t.dtype).view(2, k, -1); off += m
    assert off == len(raw), 'chunk file has the wrong size'


def _convert_chunk(e, c, k, raw):
    from types import SimpleNamespace as NS
    C8 = e.nfull * 4 * e.CK * 272
    t = NS(nfull=e.nfull, CK=e.CK, CSB=C8, FSB=C8, hv=None, arena=torch.zeros(C8, dtype=torch.uint8, device=e.arena.device))
    _unraw_chunk(t, 0, k, raw)
    e.kv_put(c, kv4.convert8(t.arena, k, e.nfull, e.CK, e.kst))


def _put(path, data):
    tmp = path + '.tmp'
    with open(tmp, 'wb') as f: f.write(data)
    os.replace(tmp, path)


def _compress_write(path, raw):
    try:
        _put(path, lzma.compress(raw, preset=1))
    finally:
        _inflight.release()


def _raw_write(path, raw):
    try:
        _put(path, raw)
    finally:
        _inflight.release()


def _submit(folder, name, raw, futs):
    """compress (.xz) or write a file in the pool; blocks while 6 payloads are already waiting (bounded RAM)"""
    path = os.path.join(folder, name)
    if name.endswith('.xz'):
        _inflight.acquire()
        futs.append(_pool.submit(_compress_write, path, raw))
    elif name.endswith('.raw'):
        _inflight.acquire()
        futs.append(_pool.submit(_raw_write, path, raw))
    else:
        futs.append(_pool.submit(_put, path, raw))


def _finish_job(folder, futs, meta):
    for fu in futs: fu.result()
    _put(os.path.join(folder, 'meta.json'), json.dumps(meta).encode())
    for name in os.listdir(folder):                           # tail / state of the previous save
        if name.startswith(('tail_', 'state_', 'ids_', 'logits_')) and name.split('_')[1].split('.')[0] != str(meta['n']):
            os.remove(os.path.join(folder, name))


def _read_meta(folder):
    try:
        with open(os.path.join(folder, 'meta.json')) as f:
            m = json.load(f)
        ok = m.get('mode') == 'exact' if KVB == 4 else m.get('mode') == 'exact' or m.get('step') == STEP
        return m if ok and m.get('tag') == TAG and (m.get('fmt') == FMT or KVB == 4 and m.get('fmt') == 2) else None
    except (OSError, ValueError):
        return None


class view:
    """a server checkpoint (state copied to RAM; its cache rows in RAM, or still in the engine) that save() can read like an
    engine, so writing it does not disturb the conversation the engine works on"""

    def __init__(self, e, ck):
        self.nfull, self.CK, self.FSB, self.RING = e.nfull, e.CK, e.FSB, e.RING
        self.arena, self.hv, self.CSB = (ck.kv, None, e.FSB) if ck.kv is not None else (e.arena, e.hv, e.CSB)
        self.S, self.conv_state, self.Kr, self.Vr = ck.S, ck.conv, ck.Kr, ck.Vr
        self._e, self._r = e, ck.rope

    def rope_state(self, n): return self._r

    def __getattr__(self, name):                              # RoPE tables: only the packed mode needs them
        if name not in ('rp', 'cos', 'sin'): raise AttributeError(name)
        d, e, r = self.arena.device, self._e, self._r
        self.rp = r['rp'].to(d)
        for w in ('cos', 'sin'):
            t = getattr(e, w).to(d, copy=True); t[e.max_ctx:e.max_ctx + r['next']] = r[w].to(d); setattr(self, w, t)
        return self.__dict__[name]


def save(e, folder, ids, mode='packed', logits=None):
    """snapshot the engine state after the tokens ids (call on the engine thread, after an answer). The GPU part runs now,
    compression + writing in the background (call wait() before reading the folder from elsewhere)."""
    n = len(ids)
    if n == 0: return
    if KVB == 4: mode = 'exact'                               # the transform codec works on int8 rows; the 4-bit rows are small already
    wait()                                                    # the previous snapshot of any session is complete on disk
    meta = _read_meta(folder)
    if meta and (meta['n'] > n or meta['prefix_hash'] != ctx_hash(ids[:meta['n']])):
        meta = None                                           # different / rewound conversation: start over
    if meta and (meta['mode'] != mode or meta['fmt'] != FMT): meta = None             # the switch was moved: write this conversation anew
    if meta is None:
        shutil.rmtree(folder, ignore_errors=True)
        os.makedirs(folder, exist_ok=True)
        meta = dict(fmt=FMT, tag=TAG, mode=mode, step=STEP, n=0, chunks=0, frozen=False)
    futs = []
    exact, ext = mode == 'exact', 'raw' if mode == 'exact' else 'xz'
    if exact:
        B = None
    elif not meta['frozen']:                                    # basis from what we have; frozen after the first full chunk
        B = _basis(e, n)
        buf = io.BytesIO(); torch.save({k: (mu.cpu(), P.half().cpu(), rms) for k, (mu, P, rms) in B.items()}, buf)
        _submit(folder, 'basis.pt', buf.getvalue(), futs)
        meta['chunks'] = 0
        meta['frozen'] = n >= e.CK
        B = {k: (mu, P.half().float(), rms) for k, (mu, P, rms) in B.items()}   # encode with the basis as stored (fp16)
    else:
        B = load_basis(folder, e.arena.device)
    full = n // e.CK
    for c in range(meta['chunks'], full):
        _submit(folder, f'c{c}.{ext}', _raw_chunk(e, c, e.CK) if exact else _encode_chunk(e, B, c, e.CK), futs)
    rest = n - full * e.CK
    if rest:
        _submit(folder, f'tail_{n}.{ext}', _raw_chunk(e, full, rest) if exact else _encode_chunk(e, B, full, rest), futs)
    st = {'rope': e.rope_state(n)}
    if exact:
        r = min(n, e.RING)                                    # rows of the ring in use (all of them once it has wrapped)
        st.update(S=e.S.cpu(), conv=e.conv_state.cpu(), Kr=e.Kr[:, :, :r].cpu(), Vr=e.Vr[:, :, :r].cpu())
    else:
        st.update(S=e.S.half().cpu(), conv=e.conv_state.half().cpu())
    buf = io.BytesIO(); torch.save(st, buf)
    _submit(folder, f'state_{n}.pt', buf.getbuffer(), futs)
    if logits is not None:                                    # for the server: token list + logits, same all-or-nothing rule
        b1, b2 = io.BytesIO(), io.BytesIO()
        np.save(b1, np.asarray(ids, dtype=np.int32)); torch.save(logits, b2)
        _submit(folder, f'ids_{n}.npy', b1.getbuffer(), futs); _submit(folder, f'logits_{n}.pt', b2.getbuffer(), futs)
    meta.update(n=n, chunks=full, prefix_hash=ctx_hash(ids))
    _jobs.put((_finish_job, (folder, futs, dict(meta))))


def load_basis(folder, device):
    d = torch.load(os.path.join(folder, 'basis.pt'))
    return {k: (mu.to(device), P.float().to(device), rms) for k, (mu, P, rms) in d.items()}


def _read_raw(path):
    with open(path, 'rb') as f:
        b = bytearray(os.path.getsize(path)); f.readinto(b)
    return b


def _read_xz(path):
    with open(path, 'rb') as f: return lzma.decompress(f.read())


def _read_ahead(paths, fn, ahead=4):
    """fn(path) of every path in order, at most `ahead` results waiting in RAM (~45 MB each)"""
    q, it = [], iter(paths)
    for p in it:
        q.append(_pool.submit(fn, p))
        if len(q) >= ahead: yield q.pop(0).result()
    while q: yield q.pop(0).result()


def load(e, folder, ids):
    """restore the engine state of ids from the snapshot; False if there is none that matches exactly"""
    wait()
    meta = _read_meta(folder)
    n = len(ids)
    if not meta or meta['n'] != n or meta['prefix_hash'] != ctx_hash(ids):
        return False
    dev = e.arena.device
    exact, ext = meta['mode'] == 'exact', 'raw' if meta['mode'] == 'exact' else 'xz'
    st = torch.load(os.path.join(folder, f'state_{n}.pt'))
    B = None if exact else load_basis(folder, dev)
    e.reset(); e.ensure_kv(max(1, n))
    if st.get('rope') is not None: e.set_rope_state(st['rope'])
    e.S.copy_(st['S'].float()); e.conv_state.copy_(st['conv'].float())
    full = n // e.CK
    names = [f'c{c}.{ext}' for c in range(full)] + ([f'tail_{n}.{ext}'] if n - full * e.CK else [])
    raws = _read_ahead([os.path.join(folder, nm) for nm in names], _read_raw if exact else _read_xz)
    if exact:
        old = meta['fmt'] != FMT                              # int8 rows into the 4-bit cache
        for c, raw in enumerate(raws): (_convert_chunk if old else _unraw_chunk)(e, c, min(e.CK, n - c * e.CK), raw)
        if old: st['Kr'], st['Vr'] = kv4.convert_ring(st['Kr'], st['Vr'], e.kst)
        r = st['Kr'].shape[2]
        e.Kr[:, :, :r] = st['Kr'].to(dev); e.Vr[:, :, :r] = st['Vr'].to(dev)
        torch.cuda.synchronize()
        return True
    win0 = max(0, n - e.RING)                                 # positions that must also sit in the exact fp16 ring
    for c, raw in enumerate(raws):
        k = min(e.CK, n - c * e.CK)
        t0 = c * e.CK
        _decode_chunk(e, B, c, k, raw)
        lo = max(win0, t0)
        if lo < t0 + k:                                       # ring rows: the int8 values as the engine would read them
            pos = torch.arange(lo, t0 + k, device=dev) % e.RING
            for i, which, v, s in _blocks(e, c):
                ring = e.Kr if which == 0 else e.Vr
                for h in range(2):
                    ring[i, h, pos] = _deq(v[h, lo - t0:k], s[h, lo - t0:k]).half()
    torch.cuda.synchronize()
    return True


def saved_ids(folder):
    """token list of a complete snapshot, or None"""
    meta = _read_meta(folder)
    try: return np.load(os.path.join(folder, f"ids_{meta['n']}.npy")).tolist() if meta else None
    except (OSError, ValueError): return None


def saved_logits(folder):
    return torch.load(os.path.join(folder, f"logits_{_read_meta(folder)['n']}.pt"))


def size(folder):
    try:
        return sum(os.path.getsize(os.path.join(folder, f)) for f in os.listdir(folder))
    except OSError:
        return 0


def drop(folder):
    """delete a snapshot (after its background writes)"""
    _jobs.put((shutil.rmtree, (folder, True)))


def enforce_cap(root, cap_bytes, keep=None):
    """delete the least recently written snapshots (*.kv folders in root) until all together fit in cap_bytes; never `keep`"""
    def job():
        snaps = []
        for f in os.listdir(root):
            p = os.path.join(root, f)
            if f.endswith('.kv') and os.path.isdir(p):
                m = os.path.join(p, 'meta.json')
                snaps.append((os.path.getmtime(m) if os.path.exists(m) else 0.0, size(p), p))
        total = sum(sz for _, sz, _ in snaps)
        for _, sz, p in sorted(snaps):
            if total <= cap_bytes: break
            if keep and os.path.normcase(os.path.abspath(p)) == os.path.normcase(os.path.abspath(keep)): continue
            shutil.rmtree(p, ignore_errors=True)
            total -= sz
    _jobs.put((job, ()))
