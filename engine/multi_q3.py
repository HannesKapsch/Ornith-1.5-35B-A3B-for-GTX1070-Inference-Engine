"""MultiQ: B independent conversations (agents) generate at the same time, one token each per pass (3-bit engine OrnithQ).

Every dense weight matrix (attention projections, router, shared expert, head) is read once for all agents (kern_batch.bgemv).
Routed experts: one gemv_q matrix per (agent, expert) pair, x and y rows chosen by index lists. Experts in VRAM run right after the
router (part A) while the CPU resolves the rest; these are read from pinned RAM with copy-on-read (part B1). An expert that several
agents miss crosses PCIe once: the others read the fresh VRAM copy in a second launch (part B2).
Attention and linear attention run per agent with the kernels and tile counts the single engine would use at that length.

Memory (all inside the engine's arena):  | KV chunks: engine, then slots | prefill buffers / expert places ... | state of the slots |
  - the KV cache is one pool of eng.CK-token chunks. A slot's chunks lie anywhere: the kernels look them up in a table (CT, indexed
    by slot and chunk). Slots grow chunk by chunk; the pool stays dense, so everything above it belongs to the expert cache.
  - the rest of a slot (linear-attention state, conv state, exact window, RoPE rows, ~115 MB) sits at the top and only counts while used.
  - the single engine stays usable in between (its chunks are 0..n-1 of the same pool); its memory methods are replaced until close().

  m = MultiQ(eng, 4, ctx=131072)                    ctx: tokens of all slots together
  logits = m.prefill(slot, ids, PrefillQ(eng))      reads all ids; p0 = m.pos[slot] continues
  logits, next_ids = m.step([tok0, tok1, None, tok3])        None = idle slot; m.LOG[b] = last logits of slot b
  ck = m.checkpoint(slot, ids); m.restore(slot, ck); m.load_from_engine(slot, n); m.store_to_engine(slot); m.reset(slot); m.close()
"""
import weakref
from collections import OrderedDict
import numpy as np
import cupy as cp
import torch
import engine2
import kern
import kern_prefill
from kern import fn, rgemv, stream, i32, f32, i64
from kern_prefill import fn as pfn
from kern_batch import bgemv, nb_of, fn as bfn
from kq3 import gemv_q
from prefill import PER_TOK
from multi_par import MPar
from nogc import nogc

dev = 'cuda'
BMAX = 8

# routes of n agents -> list A (experts in VRAM) on the device, all routes + the missing pairs (row << 16 | expert) on the host
_SRC = r'''
extern "C" __global__ void mroute(const int* rout, const float* rw, const long long* vl, int n, long long ou, long long od, float skipB,
    long long* Ag, long long* Au, long long* Ad, float* Aw, int* Ax, int* An, float* Asw, int* hR, int* hB, float* hW) {
  __shared__ long long sb[64]; __shared__ int se[64]; __shared__ float sw[64];
  const int t = threadIdx.x, P = 8 * n;
  if (t < P) { const int e = rout[t]; se[t] = e; sw[t] = rw[(t >> 3) * 9 + (t & 7)]; sb[t] = e >= 0 ? vl[e] : 0; hR[t] = e; }
  if (t < n) Asw[t] = rw[t * 9 + 8];
  __syncthreads();
  if (t) return;
  int a = 0, b = 0;
  for (int r = 0; r < n; r++) {
    float s = 1.f;
    if (skipB != 0.f) {                      // same rule as router2 in kern.py
      const float th = fabsf(skipB); s = 0.f;
      for (int q = r * 8; q < r * 8 + 8; q++) if (se[q] >= 0) { if ((q > r * 8 || th >= 1.f) && !sb[q] && sw[q] < th) se[q] = -1; else s += sw[q]; }
      if (skipB < 0.f) s = 1.f;
    }
    for (int q = r * 8; q < r * 8 + 8; q++) {
      if (se[q] < 0) continue;
      const float w = sw[q] / s;
      if (sb[q]) { Ag[a] = sb[q]; Au[a] = sb[q] + ou; Ad[a] = sb[q] + od; Aw[a] = w; Ax[a] = r; a++; }
      else { hB[b] = r << 16 | se[q]; hW[b] = w; b++; }
    }
  }
  *An = a;
  if (b < P) hB[b] = -1;
  __threadfence_system();
}
'''
_mroute = None


def mroute():
    global _mroute
    if _mroute is None:
        _mroute = cp.RawModule(code=_SRC, options=('-std=c++14',)).get_function('mroute')
    return _mroute


class PoolFull(RuntimeError):
    pass


class Stale(RuntimeError):
    pass


def _ct_modules(B, nch, kvdefs, WIN, RING):
    """the attention kernels with a chunk table: chunk c of slot s (passed as the otherwise unused maxT) is pool chunk CT[s][c].
    They are put into the module caches of kern / kern_prefill under the extra define CT, so PrefillQ finds them too."""
    def add(mod, **d):
        key = tuple(sorted(d.items()))
        if key not in mod._mods:
            src = mod._SRC
            for f in 'KS':
                old = f'((size_t)((t) / CK) * {f}CH'
                assert src.count(old) == 1
                src = src.replace(old, f'((size_t)CT[maxT * CTN + (t) / CK] * {f}CH')
            i = src.index('#ifdef CK')
            src = src[:i] + 'extern "C" { __constant__ int CT[CTB * CTN]; }\n' + src[i:]
            mod._mods[key] = cp.RawModule(code=src, options=('-std=c++14',) + tuple(f'-D{k}={v}' for k, v in key))
        return mod._mods[key]
    ct = dict(kvdefs, CT_=1, CTB=B, CTN=nch)
    dec = dict(ct, KV8=1, WIN=WIN, RING=RING)
    return dec, ct, [add(kern, **dec), add(kern, SUB=4, **dec), add(kern_prefill, KV8=1, **ct)] + ([add(kern_prefill, KV8=1, PFW=1, **ct)] if engine2.KVB == 4 else [])


class MCkpt:
    """exact state of a slot after the tokens ids. Same fields as Ckpt in serve/ornith_serve.py (kvsnap.view reads them too).
    The KV rows stay in the slot until kv / add_kv() copies them; the exact window is kept compact and expanded by Kr / Vr."""

    def __init__(self, m, slot, ids, msg_end=False):
        d, n = m.st[slot], len(ids)
        self.ids, self.n, self.msg_end, self.disk = list(ids), n, msg_end, False
        self.S, self.conv, self.logits = (t.to('cpu', copy=True) for t in (d['S'], d['conv'], m.LOG[slot]))
        p = torch.arange(max(0, n - m.WIN), n, device=dev) % m.WIN
        self._k, self._v = d['Kr'][:, :, p].cpu(), d['Vr'][:, :, p].cpu()
        self.rope = m._rope_get(slot, n)
        self._kv, self._m, self._slot, self._ring = None, weakref.ref(m), slot, m.e.RING
        self.live = True                                        # the slot still holds the KV rows of ids

    def _full(self, t):
        r = torch.zeros(t.shape[0], 2, self._ring, 256, dtype=t.dtype)
        r[:, :, torch.arange(self.n - t.shape[2], self.n) % self._ring] = t
        return r

    Kr = property(lambda self: self._full(self._k))
    Vr = property(lambda self: self._full(self._v))

    @property
    def kv(self):
        self.add_kv()
        return self._kv

    def add_kv(self, e=None):
        if self._kv is None:
            m = self._m()
            if not self.live or m is None:
                raise Stale(f'the KV rows of this checkpoint ({self.n} tokens) are gone')
            self._kv = m._kv_out(self._slot, self.n)

    def nbytes(self):
        return sum(t.numel() * t.element_size() for t in (self.S, self.conv, self._k, self._v, self.logits, self._kv) if t is not None)

    def restore(self, e, full=True):
        """into the single engine"""
        assert full, 'a slot checkpoint has no KV rows in the engine'
        kv = self.kv
        e.reset(); e.ensure_kv(max(1, self.n))
        for c in range(kv.numel() // e.FSB):
            e.kv_put(c, kv[c * e.FSB:(c + 1) * e.FSB])
        e.set_rope_state(self.rope)
        e.S.copy_(self.S); e.conv_state.copy_(self.conv); e.Kr.copy_(self.Kr); e.Vr.copy_(self.Vr); e.logits.copy_(self.logits)
        if hasattr(e, 'next_tok'):
            e.next_tok.copy_(e.logits.argmax().view(1))


class _View:
    """a slot that looks like the single engine to PrefillQ"""

    def __init__(self, m, slot):
        d = m.st[slot]
        self.__dict__.update(m=m, e=m.e, slot=slot, max_ctx=slot, kvdefs=m.ctdefs, S=d['S'], conv_state=d['conv'], rp=d['rp'],
                             logits=m.LOG[slot], x=m.vx, h=m.vh)

    def __getattr__(self, k):
        return getattr(self.e, k)

    def ensure_kv(self, n):
        self.m._grow(self.slot, n)

    def vchunks(self, k):
        return self.m.ch[self.slot][:k]

    def prefill_begin(self, n, need):
        """buffer above the pool; its first part is the ring in engine format (window + one chunk)"""
        m, e, d = self.m, self.e, self.m.st[self.slot]
        f2, self.n = torch.float16, n
        rb = e.Kr.numel() * 2
        mem = m._borrow(need + 2 * rb)
        self.Kr, self.Vr = (mem[i * rb:(i + 1) * rb].view(f2).view(e.Kr.shape) for i in (0, 1))
        self._copy(m.pos[self.slot], (d['Kr'], self.Kr), (d['Vr'], self.Vr))
        return mem[2 * rb:]

    def prefill_end(self):
        self.e._sync()
        d = self.m.st[self.slot]
        self._copy(self.n, (self.Kr, d['Kr']), (self.Vr, d['Vr']))
        self.e._sync()

    def _copy(self, n, *pairs):
        self.m._ring(n, *pairs)

    def head_logits(self, assign=True):
        type(self.e).head_logits(self, assign)


class MultiQ(MPar):
    CAPTURE_AFTER = 1          # passes of a new set of active slots without CUDA graphs (+25 ms each; the first one compiles kernels)
    MAX_SETS = 8               # graph sets kept, ~20 MB VRAM each
    # measured 26.12., 4 / 2 agents with different 9k contexts, exact: 43.9 / 43.7 tok/s before, 52.1 / 48.5 with these three
    DMA_MISS = 1               # missing experts are copied by DMA while part A computes (0: part B reads them over PCIe): +10 %
    HALF = 25                  # half-life (passes) of the use counts that pick the victims, 0 = LRU: +5 %
    AHEAD, GUESS = 0, 0        # 0 = automatic (multi_par._mp_ahead). Old kernels / turbo: at most so many copies ahead per layer and pass; 4 is slower, 12 and 20 are not faster
    # turbo skips experts that are not in VRAM; with 3+ agents fewer are, so the same threshold would skip more and lose more (4 agents
    # at -0.10: KL to exact 0.041 instead of 0.029). Scaled: 0.027 with 4, 0.033 with 8 agents (0.85); 3 is interpolated
    SKIP_SCALE = {1: 1.0, 2: 1.0, 3: 0.95, 4: 0.9}
    TICK = True                # prefill(..., tick=f): f(l) runs between two layers of the piece and may step() the other slots
    AHEAD_TICK = 256           # a slot that close to the end of its KV chunk gets the next one before such a piece
    reading = None             # slot whose piece is being read with tick: the pool and the states must stay where they are
    STEP_MAX = 14              # prompts up to this length are stepped (a prefill pass moves all experts over PCIe: > 1 s)

    def __init__(self, eng, B, ctx=None, log=print):
        e = self.e = eng
        assert 1 <= B <= BMAX and e.kv8 and e.arena_mode and e.K == 8
        assert 'ensure_kv' not in e.__dict__, 'the engine already belongs to another MultiQ: close() it first'
        H, I, L, CK = e.H, e.I, e.L, e.CK
        self.B, self.WIN, self.RING = B, e.WIN, e.WIN           # decoding only reads the last WIN positions
        f4, f2 = torch.float32, torch.float16
        parts = [('S', f4, tuple(e.S.shape)), ('conv', f4, tuple(e.conv_state.shape)), ('Kr', f2, (e.nfull, 2, self.RING, 256)),
                 ('Vr', f2, (e.nfull, 2, self.RING, 256)), ('rp', torch.int32, (e.max_ctx,))]
        size = lambda dt, sh: (int(np.prod(sh)) * torch.empty(0, dtype=dt).element_size() + 255) // 256 * 256
        self.per = per = sum(size(dt, sh) for _, dt, sh in parts)
        self.A0, self.k = e.A, 0                                # k super-slots at the top of the arena belong to the slots
        self.st = []
        for b in range(B):                                      # fixed addresses: recorded graphs hold them
            d, o = {}, (e.A - (b + 1) * per) // 4096 * 4096
            for name, dt, sh in parts:
                n = size(dt, sh)
                d[name] = e.arena[o:o + n].view(dt)[:int(np.prod(sh))].view(sh)
                o += n
            self.st.append(d)
        self.reserve = (e.max_ctx * 272 if e.hv is not None else 0) + 2 * 256 * e.maxblob + 2 * e.Kr.numel() * 2 + 72 * 2 ** 20 + 512 * PER_TOK     # smallest prefill buffer: 512 tokens per pass
        self.pool = -(-(ctx or e.max_ctx) // CK)
        lim = self._phys(B)
        if e.hv is not None:
            self.pool = min(self.pool, e.hv.numel() // e.CSB)
        assert lim > 0, f'no room for {B} agents'
        if lim < self.pool:
            log(f'MultiQ: ctx {self.pool * CK} does not fit with {B} agents, using {lim * CK}')
            self.pool = lim
        self.ctx = self.pool * CK
        self.ch = [[] for _ in range(B)]                        # pool chunks of every slot
        self.used = [False] * B
        self.pos = [0] * B
        self.rope = [(0, 0, 0)] * B                             # (delta, image rows, first image row)
        self.ident = [False] * B                                # rp row is 0, 1, 2, ...
        self.cks = [[] for _ in range(B)]                       # checkpoints whose KV rows are still in the slot
        self.mb_agent = per / 2 ** 20
        log(f'MultiQ: {B} agents x {self.mb_agent:.0f} MB while in use, KV pool {self.ctx} tokens = {self.pool * e.CSB / 2 ** 30:.2f} GB')
        nch = -(-e.max_ctx // CK) + 1
        self.ct = np.zeros((BMAX, nch), np.int32)
        self.kvdefs, self.ctdefs, self.mods = _ct_modules(BMAX, nch, e.kvdefs, e.WIN, self.RING)
        self._table()
        # ---- scratch, one row per active agent
        z = lambda *s, dt=torch.float32: torch.zeros(*s, dtype=dt, device=dev)
        self.X, self.HN, self.vx, self.vh = z(B, H), z(B, H), z(H), z(H)
        self.QKV, self.QKV2, self.Z, self.OL, self.QR = z(B, 8192), z(B, 8192), z(B, 4096), z(B, 4096), z(B, 4096)
        self.KVb, self.AB, self.GB = z(B, 1024), z(B, 64), z(B, 64)
        self.POS = z(B, dt=torch.int64)
        self.RL, self.ROUT, self.RW, self.PW = z(B, e.E + 1), z(B * 8, dt=torch.int32), z(B * 9), z(B * 17)
        P = self.P = 8 * B
        self.G, self.HB = z(2, 2 * P, I), z(2 * P, I)           # rows: A: pairs | shared expert;  B: B1 pairs | B2 pairs
        self.LOG = z(B, e.V)
        self.CLOG = None
        self.idx = z(B, dt=torch.int64)
        self.z64 = z(2, dt=torch.int64)
        self.kvoff, self.goff = (torch.tensor([0, n], dtype=torch.int64, device=dev) for n in (512, 2 * P * I))
        self.Ag, self.Au, self.Ad = (z(P, dt=torch.int64) for _ in range(3))
        self.Aw, self.Ax, self.An, self.Asw = z(P), z(P, dt=torch.int32), z(2, dt=torch.int32), z(BMAX)
        # router -> CPU
        h = lambda *s, dt=torch.int32: torch.zeros(*s, dtype=dt).pin_memory()
        self.hR, self.hB, self.hW, self.hP = h(L, P), h(L, P), h(L, P, dt=torch.float32), h(L, B * 8)
        self.hR_np, self.hB_np, self.hW_np, self.hP_np = (t.numpy() for t in (self.hR, self.hB, self.hW, self.hP))
        # part B lists, CPU -> GPU: B1 6 address rows, B2 3 address rows, then w1 w2 (float), x1 x2 (int), counts n1 n2
        q = P // 2                                              # words of P 4-byte values
        self.words = 9 * P + 4 * q + 1
        self.sh = torch.zeros(L, self.words, dtype=torch.int64).pin_memory()
        self.sd = torch.zeros(self.words, dtype=torch.int64, device=dev)
        def cut(t, conv):
            c = 9 * P
            return (t[:c].reshape(9, P), conv(t[c:c + q], 0), conv(t[c + q:c + 2 * q], 0), conv(t[c + 2 * q:c + 3 * q], 1), conv(t[c + 3 * q:c + 4 * q], 1), conv(t[c + 4 * q:], 1))
        n = self.sh.numpy()
        self.sn = [cut(n[l], lambda a, i: a.view(np.int32 if i else np.float32)) for l in range(L)]
        self.sg = cut(self.sd, lambda a, i: a.view(torch.int32 if i else torch.float32))
        self.sets, self.graphs, self.count, self._cfg = {}, OrderedDict(), {}, None
        self.freq = np.zeros((L, e.E))
        self.mev = [torch.cuda.Event() for _ in range(L)]
        self.cap, self.gpool = torch.cuda.Stream(), torch.cuda.graph_pool_handle()
        self._mp_init()
        if hasattr(e, 'lend'): e.lend(True)                     # the predictor's memory holds experts until close()
        # the single engine keeps working between steps, with its chunks at the bottom of the pool
        e.ensure_kv, e.reset, e.prefill_begin = self._e_ensure, self._e_reset, self._e_prefill_begin

    # ------------------------------------------------------------------ memory: chunk pool, expert places
    def _phys(self, nslots):
        """chunks the arena can hold with the state of nslots slots and the smallest prefill buffer"""
        e = self.e
        return (self.A0 - -(-nslots * self.per // e.SS) * e.SS - (4096 if nslots else 0) - self.reserve) // e.CSB

    def _total(self):
        return self.e.kv_chunks + sum(map(len, self.ch))

    def _free(self, slot=None):
        """chunks that can still be handed out"""
        n = max([b + 1 for b in range(self.B) if self.used[b] or b == slot], default=0)
        return min(self.pool, self._phys(n)) - self._total()

    def room(self, slot):
        """tokens this slot can still take (the free chunks of the pool are counted for every slot)"""
        return min((len(self.ch[slot]) + max(0, self._free(slot))) * self.e.CK, self.e.max_ctx) - self.pos[slot]

    def can_step(self, slot):
        """one more token fits into the chunks the slot already has"""
        return self.used[slot] and self.pos[slot] < min(len(self.ch[slot]) * self.e.CK, self.e.max_ctx)

    def _state_top(self):
        """expert places start below the state of the highest used slot. Whole super-slots: all other places keep their address"""
        e = self.e
        if self.reading is not None: raise RuntimeError('no slot can be opened or emptied in the middle of a piece')
        n = max([b + 1 for b in range(self.B) if self.used[b]], default=0)
        k = -(-(n * self.per + (4096 if n else 0)) // e.SS)
        dk, self.k = k - self.k, k
        if not dk:
            return
        e._sync()
        for l in range(e.L):
            for d in (e.lru[l], e.soft[l]):
                for x, s in list(d.items()):
                    if s < 0: continue                      # outside the arena
                    if s < dk:
                        del d[x]; e.vloc_np[l * e.E + x] = 0
                    else:
                        d[x] = s - dk
        e.A -= dk * e.SS
        e.S_ss = max(0, (e.A - self._total() * e.CSB) // e.SS)
        e._limit(e.S_ss, True)

    def _fit(self, chunks):
        """expert places for a pool of `chunks` chunks"""
        e = self.e
        n = (e.A - chunks * e.CSB) // e.SS
        if n < e.S_ss:
            e._limit(n, False)
        elif n > e.S_ss:
            e.S_ss = n
            e._limit(n, True)

    def _chunk(self, c):
        return self.e.arena[c * self.e.CSB:(c + 1) * self.e.CSB]

    def _cp(self, a, b):
        """chunk b -> chunk a (all kernels that use them are done)"""
        for t in (self.e.arena, self.e.hv):
            if t is not None:
                C = self.e.CSB; t[a * C:(a + 1) * C].copy_(t[b * C:(b + 1) * C])

    def _plan(self, eng, ch):
        """new owners of the pool: eng / ch[slot] = lists of the present chunk of every position, None = new. Engine chunks go to
        0, 1, ..., the others fill the places above; contents move along"""
        e = self.e
        if self.reading is not None: raise RuntimeError('the KV pool cannot change in the middle of a piece')
        E, T = len(eng), len(eng) + sum(map(len, ch))
        if T > self._total() and T - self._total() > self._free():
            raise PoolFull(f'KV pool full: {T} chunks wanted, {self._total()} in use, {max(0, self._free())} free ({e.CK} tokens each)')
        e._sync()
        if T > self._total():
            self._fit(T)
        mv = {p: i for i, p in enumerate(eng) if p is not None and p != i}
        keep = {p for c in ch for p in c if p is not None and E <= p < T}
        spare = iter(sorted(set(range(E, T)) - keep))
        out = []
        for c in ch:
            o = []
            for p in c:
                if p is None or p not in keep:
                    q = next(spare)
                    if p is not None:
                        mv[p] = q
                    p = q
                o.append(p)
            out.append(o)
        while mv:
            go = [a for a, b in mv.items() if b not in mv]
            if go:
                self._cp(mv.pop(go[0]), go[0])
                continue
            a = next(iter(mv)); tmp = torch.empty(e.FSB, dtype=torch.uint8); e.kv_get(a, tmp)     # a cycle: open it with a temporary copy
            b = mv.pop(a); chain = [b]
            order = {v: k for k, v in mv.items()}
            x = a                                                # a is free now: refill backwards along the cycle
            while x in order:
                src = order[x]
                self._cp(x, src); del mv[src]
                x = src
            e.kv_put(b, tmp)
        self.ch = out
        e.kv_chunks = E
        self._table()
        self._fit(T)
        torch.cuda.synchronize()

    def _table(self):
        self.ct[:] = 0
        for b, c in enumerate(self.ch):
            self.ct[b, :len(c)] = c
        torch.cuda.synchronize()
        for m in self.mods:
            cp.cuda.runtime.memcpy(m.get_global('CT').ptr, self.ct.ctypes.data, self.ct.nbytes, 1)

    def _eng(self):
        return list(range(self.e.kv_chunks))

    def _with(self, slot, lst):
        return [lst if b == slot else c for b, c in enumerate(self.ch)]

    def _set_chunks(self, slot, n):
        c = self.ch[slot]
        if n != len(c):
            self._plan(self._eng(), self._with(slot, c[:n] + [None] * (n - len(c))))

    def _grow(self, slot, ntok):
        n = -(-ntok // self.e.CK)
        if ntok > self.e.max_ctx:
            raise PoolFull(f'slot {slot}: {ntok} tokens > max_ctx {self.e.max_ctx}')
        if n > len(self.ch[slot]):
            self._set_chunks(slot, n)

    def _borrow(self, need):
        """VRAM right above the pool for a prefill; experts in it are dropped, their places stay usable afterwards"""
        e, top = self.e, self._total() * self.e.CSB
        e._sync()
        need = min(need, e.A - top)
        e._limit(min(e.S_ss, (e.A - top - need) // e.SS), True)
        return e.arena[top:top + need]

    # ---- the single engine's memory methods while MultiQ is open
    def _e_ensure(self, ntok):
        e = self.e
        need = -(-ntok // e.CK)
        if need > e.kv_chunks:
            assert ntok <= e.max_ctx, f'context {ntok} > max_ctx {e.max_ctx}'
            self._plan(self._eng() + [None] * (need - e.kv_chunks), self.ch)
            e.stats['kv_grow'] += 1

    def _e_reset(self):
        e = self.e
        e._sync()
        e.S.zero_(); e.conv_state.zero_()
        e.rope_reset()
        if e.kv_chunks:
            self._plan([], self.ch)

    def _e_prefill_begin(self, ntok, need):
        self._e_ensure(ntok)
        return self._borrow(need)

    # ------------------------------------------------------------------ slots
    def _open(self, slot):
        """empty conversation in this slot"""
        self.reset(slot)
        if self._free(slot) < 1:
            raise PoolFull('no room for another conversation')
        self.used[slot] = True
        self._state_top()
        d = self.st[slot]
        d['S'].zero_(); d['conv'].zero_()
        self._rope_set(slot, None)

    def add(self, slot):
        self._open(slot)

    def reset(self, slot):
        """empty the slot and give its memory back"""
        self._stale(slot, -1)
        self.pos[slot] = 0
        self.rope[slot], self.ident[slot] = (0, 0, 0), False
        if self.ch[slot]:
            self._set_chunks(slot, 0)
        if self.used[slot]:
            self.used[slot] = False
            self._state_top()
            self._xr()

    def close(self):
        """give all memory back to the engine; a conversation in the single engine stays"""
        e = self.e
        for b in range(self.B):
            self.reset(b)
        torch.cuda.synchronize()
        self.graphs.clear(); self.sets.clear()
        for k in ('ensure_kv', 'reset', 'prefill_begin', 'XR'):
            e.__dict__.pop(k, None)
        if hasattr(e, 'lend'): e.lend(False)
        self.st = []

    def _stale(self, slot, n):
        """the KV rows from position n on are about to go"""
        keep = []
        for r in self.cks[slot]:
            ck = r()
            if ck is not None and ck.live:
                if ck.n > n:
                    ck.live = False
                else:
                    keep.append(r)
        self.cks[slot] = keep

    def _ring(self, n, *pairs):
        """copy the exact window of the last WIN of n positions between rings of different length"""
        p = torch.arange(max(0, n - self.WIN), n, device=dev)
        for a, b in pairs:
            for i in range(a.shape[0]):
                b[i][:, p % b.shape[2]] = a[i][:, p % a.shape[2]]

    # ---- RoPE rows: cache position -> row of e.cos / e.sin; image rows of all slots share the engine's XR extra rows, from the top
    def _xr(self):
        self.e.XR = min([r[2] for b, r in enumerate(self.rope) if r[1]], default=type(self.e).XR)

    def _rope_set(self, slot, st):
        """st: as from e.rope_state(n); None = plain text"""
        e, rp = self.e, self.st[slot]['rp']
        k = st['next'] if st else 0
        if not k and not (st and st['delta']):
            if not self.ident[slot]:
                rp.copy_(torch.arange(e.max_ctx, dtype=torch.int32, device=dev))
            self.rope[slot], self.ident[slot] = (0, 0, 0), True
            return
        self.rope[slot], self.ident[slot] = (0, 0, 0), False
        taken = sorted(((r[2], r[1]) for r in self.rope if r[1]), reverse=True)
        base = type(e).XR - k
        for o, w in taken:
            if o + w <= base:
                break
            base = min(base, o - k)
        if base < e.rope_next:
            raise PoolFull(f'no room for {k} image tokens: all open conversations together hold at most {type(e).XR}')
        M, n = e.max_ctx, st['rp'].numel()
        e.cos[M + base:M + base + k] = st['cos'].to(dev); e.sin[M + base:M + base + k] = st['sin'].to(dev)
        r = st['rp'].to(dev)
        rp[:n] = torch.where(r >= M, r + base, r)
        rp[n:] = (torch.arange(n, M, dtype=torch.int32, device=dev) + st['delta']).clamp(0, M - 1)
        self.rope[slot] = (st['delta'], k, base)
        self._xr()

    def _rope_get(self, slot, n):
        (delta, k, base), e = self.rope[slot], self.e
        M = e.max_ctx
        r = self.st[slot]['rp'][:n].cpu()
        return {'rp': torch.where(r >= M, r - base, r), 'cos': e.cos[M + base:M + base + k].cpu(), 'sin': e.sin[M + base:M + base + k].cpu(),
                'delta': delta, 'next': k}

    # ------------------------------------------------------------------ conversations in and out
    @torch.no_grad()
    def load_from_engine(self, slot, ntok, move=False):
        """take over the single engine's conversation of ntok tokens (all of them already run). move: its KV chunks change the
        owner without a copy and the engine is empty afterwards"""
        e, d = self.e, self.st[slot]
        k = -(-ntok // e.CK)
        assert e.kv_chunks >= k, 'the engine holds fewer tokens'
        self._open(slot)
        try:
            self._rope_set(slot, e.rope_state(ntok))
            if move:
                self._plan([], self._with(slot, self._eng()[:k]))
            else:
                self._set_chunks(slot, k)
                for i, c in enumerate(self.ch[slot]):
                    self._cp(c, i)
        except Exception:
            self.reset(slot); raise
        d['S'].copy_(e.S); d['conv'].copy_(e.conv_state)
        self._ring(ntok, (e.Kr, d['Kr']), (e.Vr, d['Vr']))
        self.LOG[slot].copy_(e.logits)
        self.pos[slot] = ntok
        torch.cuda.synchronize()
        if move:
            e.reset()

    @torch.no_grad()
    def store_to_engine(self, slot, move=False):
        """put the slot's conversation into the single engine (what was there is dropped). move: the slot is empty afterwards"""
        e, d, n = self.e, self.st[slot], self.pos[slot]
        assert self.used[slot], f'slot {slot} is empty'
        rope = self._rope_get(slot, n)
        e.reset()
        if move:
            self._stale(slot, -1)
            self._plan(self.ch[slot], self._with(slot, []))
        else:
            self._e_ensure(n)
            for i, c in enumerate(self.ch[slot][:e.kv_chunks]):
                self._cp(i, c)
        e.S.copy_(d['S']); e.conv_state.copy_(d['conv'])
        self._ring(n, (d['Kr'], e.Kr), (d['Vr'], e.Vr))
        e.logits.copy_(self.LOG[slot])
        if hasattr(e, 'next_tok'):
            e.next_tok.copy_(e.logits.argmax().view(1))
        torch.cuda.synchronize()
        if move:
            self.reset(slot)
        e.set_rope_state(rope)
        return n

    def _kv_out(self, slot, n):
        k, C = -(-n // self.e.CK), self.e.FSB
        out = torch.empty(k * C, dtype=torch.uint8)
        for i, c in enumerate(self.ch[slot][:k]):
            self.e.kv_get(c, out[i * C:(i + 1) * C])
        return out

    @torch.no_grad()
    def checkpoint(self, slot, ids, msg_end=False):
        """exact state after ids (= everything in the slot), see MCkpt"""
        assert self.used[slot] and len(ids) == self.pos[slot], f'slot {slot} holds {self.pos[slot]} tokens, not {len(ids)}'
        ck = MCkpt(self, slot, ids, msg_end)
        self.cks[slot] = [r for r in self.cks[slot] if r() is not None] + [weakref.ref(ck)]
        return ck

    @torch.no_grad()
    def restore(self, slot, ck):
        """rewind the slot to ck if its KV rows are still there, else load ck completely (also serve's Ckpt with kv)"""
        e, d, n, C = self.e, self.st[slot], ck.n, self.e.FSB
        k = -(-n // e.CK)
        own = isinstance(ck, MCkpt)
        if own and ck.live and ck._slot == slot and ck._m() is self:
            self._stale(slot, n)
            self._set_chunks(slot, k)
        else:
            kv = ck.kv                                          # raises Stale if there is none
            if kv is None:
                raise Stale('checkpoint without KV rows')
            self._open(slot)
            self._set_chunks(slot, k)
            for i, c in enumerate(self.ch[slot]):
                e.kv_put(c, kv[i * C:(i + 1) * C])
        self._rope_set(slot, ck.rope)
        d['S'].copy_(ck.S); d['conv'].copy_(ck.conv); self.LOG[slot].copy_(ck.logits)
        if own:
            p = torch.arange(n - ck._k.shape[2], n, device=dev) % self.WIN
            d['Kr'][:, :, p] = ck._k.to(dev); d['Vr'][:, :, p] = ck._v.to(dev)
        else:
            self._ring(n, (ck.Kr.to(dev), d['Kr']), (ck.Vr.to(dev), d['Vr']))
        self.pos[slot] = n
        torch.cuda.synchronize()

    @torch.no_grad()
    def prefill(self, slot, ids, pf, p0=0, log=None, tick=None):
        """read ids at positions p0, p0 + 1, ... (p0 = 0: new conversation) and return the logits [V] after the last one. The other
        slots are not touched. If it fails halfway (or log() raises) the slot is emptied.
        tick(l): called between the layers (see PrefillQ.run). In it only step() of other slots with can_step(), nothing that opens, empties,
        restores or grows a slot. Return False when there is nothing left to do"""
        assert len(ids)
        if self.reading is not None: raise RuntimeError('a piece is being read')
        room = self.room(slot) + (self.pos[slot] if p0 == 0 else 0)
        if room < len(ids):
            raise PoolFull(f'slot {slot}: {len(ids)} more tokens wanted, room for {room}')
        e = self.e
        if p0 == 0:
            self._open(slot)
        assert self.used[slot] and p0 == self.pos[slot], f'slot {slot} holds {self.pos[slot]} tokens, not {p0}'
        try:
            if len(ids) <= self.STEP_MAX or pf is None:
                for t in ids:
                    self.step([t if b == slot else None for b in range(self.B)])
            else:
                if tick:                                        # everything that moves memory comes first: the buffer lies right above the pool
                    self._grow(slot, p0 + len(ids))
                    for b in range(self.B):
                        if b != slot and self.used[b] and len(self.ch[b]) * e.CK - self.pos[b] < self.AHEAD_TICK:
                            try: self._grow(b, min(e.max_ctx, self.pos[b] + self.AHEAD_TICK))
                            except PoolFull: pass               # it waits at the end of its chunk until the piece is read
                old, pf.e = pf.e, _View(self, slot)
                try:
                    if tick: pf.run(ids, p0=p0, log=log, tick=self._ticked(slot, tick))
                    else: pf.run(ids, p0=p0, log=log)
                finally:
                    pf.e, self.reading = old, None
                self.pos[slot] = p0 + len(ids)
        except BaseException:
            self.reset(slot); raise
        return self.LOG[slot]

    def _ticked(self, slot, tick):
        def f(l):
            self.reading = slot                                 # only now: run() still had to set up its buffer
            try: return tick(l)
            finally: self.reading = None
        return f

    # ------------------------------------------------------------------ batched matrices
    def _set(self, act):
        """index rows for one set of active slots (kept: recorded graphs hold their addresses)"""
        if act not in self.sets:
            n = len(act); nb = nb_of(n)
            T = lambda v: torch.tensor(v, dtype=torch.int32, device=dev)
            r = list(range(n)) + [-1] * (nb - n)
            heads = []
            for b0 in range(0, n, 4):                           # head: at most 4 vectors per launch (x stays in shared memory)
                m = min(4, n - b0); k = nb_of(m)
                heads.append((b0, k, T([list(range(m)) + [-1] * (k - m)]), T([list(act[b0:b0 + m]) + [-1] * (k - m)])))
            self.sets[act] = (nb, T([r, r]), heads, torch.tensor(act, dtype=torch.int64, device=dev))
        return self.sets[act]

    def _dense(self, w, x, y, N, K, M=1, ymoff=None, ystride=None, wts=None, assign=True):
        """y[r] (+)= W x[r] for all active rows; w = (format, weight ptrs, scale ptrs, global scale). M = 2: second matrix at y + ymoff[1]"""
        fmt, wp, sp, g = w
        n, (nb, r, _, _) = self.n, self.cur
        if n == 1:
            rgemv(fmt, wp, sp, g, x, y, N, K, M, xdiv=M, ystride=int(self._off(ymoff)), wts=wts, assign=assign)
            return
        if assign:
            y[:n].zero_()
        bgemv(fmt, wp, sp, g, x, self.z64, x.shape[-1], y, self.z64 if ymoff is None else ymoff, ystride or y.shape[-1], r, r, wts, N, K, M, nb)

    def _kin(self, d, y2):
        d['ki_in'].mul(self.HN, self.QKV, y2, 8192, self.n, self.HN.shape[-1], self.QKV.shape[-1], y2.shape[-1], stream=stream())

    def _kout(self, d):
        d['ki_out'].mul(self.OL, self.X, n=self.n, xs=self.OL.shape[-1], ys=self.X.shape[-1], add=True, stream=stream())

    def _off(self, ymoff):
        return 0 if ymoff is None else 512 if ymoff is self.kvoff else 2 * self.P * self.e.I

    # ------------------------------------------------------------------ segments (GPU work of one layer)
    def _attn(self, l, act, nss):
        e, n, s = self.e, self.n, stream()
        d, i, H = e.layers[l], e.layers[l]['idx'], e.H
        rows = lambda t, r: t.data_ptr() + r * t.shape[-1] * 4
        norm = lambda w: pfn('rmsnorm1p_rows')((n,), (256,), (self.X.data_ptr(), w.data_ptr(), self.HN.data_ptr(), i32(H), f32(e.eps)), stream=s)
        norm(d['ln1'])
        if d['kind'] == 'lin':
            if engine2.KINT:
                self._kin(d, self.Z)
            else:
                self._dense(e._w(d, 'qkv'), self.HN, self.QKV, 8192, H)
                self._dense(e._w(d, 'z'), self.HN, self.Z, 4096, H)
            self._dense(('f32', d['ab_p'], None, None), self.HN, self.AB, 64, H)
            if self._mp_on(): self._mp_lin(l, act, s)
            for r, b in enumerate(act if not self._mp_on() else ()):
                a = self.st[b]
                fn('dn_prep')((64,), (128,), (rows(self.QKV, r), a['conv'][i].data_ptr(), d['conv'].data_ptr(), rows(self.AB, r), d['A_log'].data_ptr(),
                                              d['dt_bias'].data_ptr(), rows(self.QKV2, r), rows(self.GB, r)), stream=s)
                fn('dn_recur')((32,), (128,), (rows(self.QKV2, r), rows(self.GB, r), a['S'][i].data_ptr(), rows(self.Z, r), d['normw'].data_ptr(),
                                               rows(self.OL, r), f32(e.eps)), stream=s)
            self._kout(d) if engine2.KINT else self._dense(e._w(d, 'out'), self.OL, self.X, H, 4096, assign=False)
        else:
            if engine2.KINT:
                self._kin(d, self.KVb)
            else:
                self._dense(e._w(d, 'q'), self.HN, self.QKV, 8192, H)
                self._dense(e._w(d, 'kv'), self.HN, self.KVb, 512, H, M=2, ymoff=self.kvoff, ystride=1024)
            df = self.kvdefs
            for r, b in enumerate(act):
                a, ns = self.st[b], nss[r]
                long_ctx = ns * 64 > 2 * e.WIN                  # same kernel choice as engine2._attn
                a6 = long_ctx and (engine2.ATTN6 or ns >= engine2.ATTN6_NS)
                kx = (e.kst[i].data_ptr(),) if engine2.KVB == 4 else ()
                kv, pos, kr, vr = e.kvp[i], self.POS.data_ptr() + 8 * r, a['Kr'][i].data_ptr(), a['Vr'][i].data_ptr()
                fn('attn_prep', **df)((18,), (256,), (rows(self.QKV, r), rows(self.KVb, r), d['qn'].data_ptr(), d['kn'].data_ptr(), e.cos.data_ptr(),
                                                      e.sin.data_ptr(), pos, rows(self.QR, r), rows(self.Z, r), *kv, i32(b), f32(e.eps), kr, vr, a['rp'].data_ptr()) + kx, stream=s)
                pa = (rows(self.QR, r), *kv, pos, e.pm.data_ptr(), e.pl.data_ptr(), e.pacc.data_ptr(), i32(b), i32(e.nsplit), kr, vr)
                if kx and long_ctx:
                    e.k4.run(lambda k: fn(k, SUB=4, **df), ns, pa[0], kv, pos, *pa[6:9], b, kr, vr, rows(self.Z, r), rows(self.OL, r), *kx, s)
                    continue
                if a6:
                    fn('attn_partial8' if engine2.ATTN8 else 'attn_partial6', SUB=4, **df)((2, (ns + 3) // 4), (256,), pa, stream=s)
                else:
                    fn('attn_partial4' if long_ctx else 'attn_partial', **df)((2, ns), (256,), pa, stream=s)
                fn('attn_combine5' if a6 else 'attn_combine', **(dict(SUB=4) if a6 else {}), **df)(
                    (16,), (256,), (pos, e.pm.data_ptr(), e.pl.data_ptr(), e.pacc.data_ptr(), rows(self.Z, r), rows(self.OL, r), i32(e.nsplit)) + kx, stream=s)
            self._kout(d) if engine2.KINT else self._dense(e._w(d, 'o'), self.OL, self.X, H, 4096, assign=False)
        norm(d['ln2'])
        router = lambda k, top, rout, w: (
            self._dense(('bf16', e.layers[k]['rw_p'], None, None), self.HN, self.RL, e.E + 1, H),
            pfn('router_rows')((n,), (256,), (self.RL.data_ptr(), i32(e.E), i32(top), f32(e.adaptive if k == l else 0.0), rout, w.data_ptr()), stream=s))
        if self._mp_on(): self._mp_router(l, s)
        elif self.rank and l + 1 < e.L:                         # prediction of the next layer's experts, straight to the host
            router(l + 1, self.rank, self.hP[l + 1].data_ptr(), self.PW)
        if not self._mp_on(): router(l, e.K, self.ROUT.data_ptr(), self.RW)
        _, ou, od = e.pofs[l]
        mroute()((1,), (128,), (self.ROUT.data_ptr(), self.RW.data_ptr(), e.vloc.data_ptr() + 8 * l * e.E, i32(n), i64(ou), i64(od), f32(e.skip_b * self.SKIP_SCALE.get(n, 0.85)),
                                self.Ag.data_ptr(), self.Au.data_ptr(), self.Ad.data_ptr(), self.Aw.data_ptr(), self.Ax.data_ptr(), self.An.data_ptr(),
                                self.Asw.data_ptr(), self.hR[l].data_ptr(), self.hB[l].data_ptr(), self.hW[l].data_ptr()), stream=s)

    def _silu(self, rows):
        k = rows * self.e.I
        pfn('silu_mul_rows')(((k + 255) // 256,), (256,), (self.G[0].data_ptr(), self.G[1].data_ptr(), self.HB.data_ptr(), i32(k)), stream=stream())

    def _pairs(self, l, r0, P, up, w, x, cnt, down, dst=(None,) * 3):
        """gate/up (down=False) or down (True) of up to P (agent, expert) pairs; pair m uses row r0 + m of G / HB"""
        e = self.e; H, I, (bg, bu, bd) = e.H, e.I, e.qt[l]
        if down:
            gemv_q(bd, I, H, up[2], self.HB[r0:], self.X, P, xstride=I, ystride=H, wts=w, mcount=cnt, wdst=dst[2], yidx=x)
        else:
            gemv_q(bg, H, I, up[0], self.HN, self.G[0, r0:], P, xstride=H, ystride=I, mcount=cnt, wdst=dst[0], xidx=x)
            gemv_q(bu, H, I, up[1], self.HN, self.G[1, r0:], P, xstride=H, ystride=I, mcount=cnt, wdst=dst[1], xidx=x)

    def _moe_A(self, l):
        if self._mp_on(): return self._mp_moe(l, 0)
        e, n, P = self.e, self.n, 8 * self.n
        H, I = e.H, e.I
        for g in self.G:
            g[:P + n].zero_()
        a = (l, 0, P, (self.Ag, self.Au, self.Ad), self.Aw, self.Ax, self.An)
        self._pairs(*a, False)
        sw, ss, sg, dw, ds, dg = e.qSh[l]                       # shared expert: all agents
        self._dense(('nvfp4', sw, ss, sg), self.HN, self.G[0, P:], I, H, M=2, ymoff=self.goff, ystride=I, assign=False)
        self._silu(P + n)
        self._pairs(*a, True)
        self._dense(('nvfp4', dw, ds, dg), self.HB[P:], self.X, H, I, wts=self.Asw, assign=False)

    def _moe_B(self, l):
        if self._mp_on(): return self._mp_moe(l, 1)
        P = 8 * self.n
        fn('cpyn')((1,), (128,), (self.sh[l].data_ptr(), self.sd.data_ptr(), i32(self.words)), stream=stream())
        for g in self.G:
            g[:2 * P].zero_()
        a, w1, w2, x1, x2, c = self.sg
        b1 = (l, 0, P, a[0:3], w1, x1, c[0:1])
        b2 = (l, P, P, a[6:9], w2, x2, c[1:2])                  # after B1: reads what B1 has just written to VRAM
        dst = (a[3], a[4], a[5])
        self._pairs(*b1, False, dst=dst); self._pairs(*b2, False)
        self._silu(2 * P)
        self._pairs(*b1, True, dst=dst); self._pairs(*b2, True)

    def _final(self, act):
        e, n, s = self.e, self.n, stream()
        pfn('rmsnorm1p_rows')((n,), (256,), (self.X.data_ptr(), e.norm.data_ptr(), self.HN.data_ptr(), i32(e.H), f32(e.eps)), stream=s)
        ids = getattr(e, 'lm_idx', None)                        # language filter: only some output rows
        out, N = (self.LOG, e.V) if ids is None else (self.CLOG, e.lm_n)
        out.index_fill_(0, self.cur[3], 0.0)
        for b0, k, xr, yr in self.cur[2]:
            bgemv('nvfp4', e.lm_p, e.lm_sp, e.lm_g, self.HN[b0:], self.z64, e.H, out, self.z64, out.shape[-1], xr, yr, None, N, e.H, 1, k)
        if ids is not None:
            for b in act:
                self.LOG[b].fill_(float('-inf')); self.LOG[b].index_copy_(0, ids, out[b, :ids.numel()])
        bfn('row_argmax')((self.B,), (256,), (self.LOG.data_ptr(), i32(e.V), self.idx.data_ptr(), i64(0)), stream=s)

    def _segment(self, i, act, ns, part):
        e = self.e
        if part == 2:
            self._moe_A(i)
            return
        if i > 0:
            self._moe_B(i - 1)
        if i < e.L:
            if e.dmaph:
                e.evph[i].record()                              # the PCIe line is idle now: copies ahead may start
            self._attn(i, act, ns)
        else:
            self._final(act)

    def _run(self, i, act, ns, part):
        if self.gs is None:                                     # new set of active slots: plain launches (this also compiles the kernels)
            self._segment(i, act, ns, part)
            return
        g = self.gs.get((i, part))
        if g is None:
            g = torch.cuda.CUDAGraph()                          # not torch.cuda.graph(): its gc.collect() per segment takes seconds
            with nogc(), torch.cuda.stream(self.cap):
                g.capture_begin(pool=self.gpool)
                try:
                    self._segment(i, act, ns, part)
                finally:
                    g.capture_end()
            self.gs[(i, part)] = g
        g.replay()

    # ------------------------------------------------------------------ bookkeeping of one layer (CPU)
    def _resolve(self, l):
        """places for the missing experts of layer l and the lists of part B. DMA_MISS: they are copied by DMA while part A computes
        and B2 reads the copies; else (or without a free place) B1 reads them from pinned RAM and stores them on the way"""
        e, P = self.e, 8 * self.n
        lru, soft, base = e.lru[l], e.soft[l], l * e.E
        busy = dict.fromkeys(x for x in self.hR_np[l, :P].tolist() if x >= 0)     # experts of all agents
        F = self.freq[l]
        if self.HALF:                                           # places are given away by decayed use count, not by age
            F *= self.decay
            F[list(busy)] += 1.0
        for x in busy:
            if x in lru:
                lru.move_to_end(x)
        _, ou, od = e.pofs[l]
        a, w1, w2, x1, x2, cnt = self.sn[l]
        n1 = n2 = nd = 0
        seen, st, cs = {}, e.stats, e.cstream
        nocache, vict = self.nocache, None
        for code, w in zip(self.hB_np[l, :P].tolist(), self.hW_np[l, :P].tolist()):
            if code < 0:
                break
            r, x = code >> 16, code & 0xffff
            d, vr = 0, False
            if x in seen:                                       # a second agent wants the same missing expert
                src, vr = seen[x]
                st['dup'] += 1
            else:
                if x in lru:                                    # copied ahead after the router had read the table
                    src, vr = e.qaddr(l, lru[x]), True; st['late_hit'] += 1
                elif x in soft:
                    s = lru[x] = soft.pop(x)
                    src = e.vloc_np[base + x] = e.qaddr(l, s); vr = True
                    st['soft_hit'] += 1
                else:
                    src = e.host_addr(l, x); st['ram'] += 1
                    if vict is None and not nocache:
                        vict = self._victims(l, busy)
                    s = None if nocache else self._take(l, vict)
                    if s is not None:
                        lru[x] = s
                        d = e.vloc_np[base + x] = e.qaddr(l, s)
                        if self.DMA_MISS:
                            cp.cuda.runtime.memcpyAsync(d, src, e.blob[l], 1, cs.cuda_stream)
                            src, d, vr = d, 0, True; nd += 1
                seen[x] = (d or src, vr or bool(d))
            if vr or self._mp_on():
                a[6, n2], a[7, n2], a[8, n2] = src, src + ou, src + od
                w2[n2], x2[n2] = w, r
                n2 += 1
                continue
            a[0, n1], a[1, n1], a[2, n1] = src, src + ou, src + od
            a[3, n1], a[4, n1], a[5, n1] = (d, d + ou, d + od) if d else (0, 0, 0)
            w1[n1], x1[n1] = w, r
            n1 += 1
        cnt[0], cnt[1] = n1, n2
        if nd:
            ev = self.mev[l]; ev.record(cs)
            cs.query()                                          # WDDM: submit the copies now
            torch.cuda.current_stream().wait_event(ev)          # part B comes next on this stream
        out = sum(x not in lru for x in busy if x not in seen) if e.skip_b else 0
        st['skipped'] += out
        st['vram'] += len(busy) - len(seen) - out
        if e.dmapf and not nocache:                             # spare places for the next pass's copies ahead (see engine_q3._set_ptrs_B)
            k = e.dmapf - len(soft) - len(e.qfree[l])
            if k > 0:
                for x in (vict or self._victims(l, busy)):
                    if x in lru:
                        soft[x] = lru.pop(x)
                        e.vloc_np[base + x] = 0
                        k -= 1
                        if not k:
                            break

    def _victims(self, l, busy):
        """cached experts nobody needs in this pass, first to go first"""
        e = self.e
        if not self.HALF:
            return [x for d in (e.soft[l], e.lru[l]) for x in d if x not in busy]
        F = self.freq[l].tolist()
        return [x for d in (e.soft[l], e.lru[l]) for x in sorted((x for x in d if x not in busy), key=F.__getitem__)]

    def _take(self, l, vict):
        e = self.e
        if e.qfree[l]:
            return e.qfree[l].pop()
        while vict:
            x = vict.pop(0)
            for d in (e.soft[l], e.lru[l]):
                if x in d:
                    e.vloc_np[l * e.E + x] = 0
                    return d.pop(x)
        return None

    def _ahead(self, l):
        p = self.hP_np[l, :self.n * self.rank].reshape(self.n, self.rank).T.ravel().tolist()    # best guess of every agent first
        e = self.e; lru, ph = e.lru[l], e.dmaph
        if self.DMA_MISS:                                       # no kernel reads over PCIe: the copies may start at once
            e.dmaph = False
        e._dma_ahead(l, [x for x in dict.fromkeys(p) if x >= 0 and x not in lru][:e.dmapf])
        e.dmaph = ph

    # ------------------------------------------------------------------ one token for every active agent
    @torch.no_grad()
    def step(self, tokens):
        """tokens: B ids, None = idle slot. Returns (logits [B, V] on the GPU, list of B argmax ids / None). Idle rows keep the
        last logits of their slot."""
        from engine_q3 import NOCACHE
        e = self.e
        act = tuple(b for b, t in enumerate(tokens) if t is not None)
        assert len(tokens) == self.B and act, 'one entry per slot, at least one active'
        assert self.reading not in act, 'this slot is being read'
        n = self.n = len(act)
        for b in act:
            self._grow(b, self.pos[b] + 1)
        self.nocache = NOCACHE
        gu, ah = self._mp_ahead(n)
        self.rank = min(8, gu) if e.prefetch and not NOCACHE else 0
        cfg = (e.adaptive, e.skip_b, self.rank, e.lm_p.data_ptr(), self._mp_on())
        if cfg != self._cfg:                                    # recorded graphs contain these settings
            torch.cuda.synchronize()
            self.graphs.clear(); self._cfg = cfg
            self.CLOG = None if getattr(e, 'lm_idx', None) is None else torch.zeros(self.B, e.lm_n, device=dev)
        self.cur = self._set(act); self._mp_prep(act)
        self.POS[:n].copy_(torch.tensor([self.pos[b] for b in act]))
        self.X[:n].copy_(e.embed[torch.tensor([tokens[b] for b in act])].float())
        ns = tuple(min(e.nsplit, max(4, 1 << ((self.pos[b] + 64) // 64 - 1).bit_length())) for b in act)
        key = (act, ns)
        self.count[key] = self.count.get(key, 0) + 1
        self.gs = None
        if self.count[key] > self.CAPTURE_AFTER:
            if not self.graphs:                                 # the old pool died with its last graph
                self.gpool = torch.cuda.graph_pool_handle()
            self.gs = self.graphs.setdefault(key, {})
            self.graphs.move_to_end(key)
            if len(self.graphs) > self.MAX_SETS:
                self.graphs.popitem(last=False)
        self.decay = 0.5 ** (1 / self.HALF) if self.HALF else 1.0
        st, ev = torch.cuda.current_stream(), torch.cuda.Event()
        dmapf0 = e.dmapf
        e.dmapf = min(self.rank * n, ah)
        try:
            self._run(0, act, ns, 1)
            for i in range(e.L):
                ev.record(st)
                if e.dma_ev[i] is not None:                     # experts copied ahead must have landed before MoE_A(i)
                    st.wait_event(e.dma_ev[i]); e.dma_ev[i] = None
                self._run(i, act, ns, 2)
                ev.synchronize()
                self._resolve(i)
                self._run(i + 1, act, ns, 1)
                if self.rank and i + 1 < e.L:
                    self._ahead(i + 1)
            e._finish_token(None)
        finally:
            e.dmapf = dmapf0
        for b in act:
            self.pos[b] += 1
        ids = self.idx.tolist()
        return self.LOG, [ids[b] if tokens[b] is not None else None for b in range(self.B)]
