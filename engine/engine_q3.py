"""Ornith3 with 2/3/4-bit experts (experts_q.bin, layout: pack_q.py).

All experts live in pinned RAM (one contiguous block per layer, read once at start, no SSD access afterwards).
VRAM: super-slots counted down from the top of the arena; one super-slot holds one place for each of the 40 layers, so every
layer has the same number of places of its own blob size. Per layer LRU.
Expert lookup: vloc[l*E+e] (pinned, read by the router kernel) = VRAM address or 0.
  - missing experts are read zero-copy from pinned RAM and written into a VRAM place by the same kernel (copy-on-read)
  - predicted experts are copied ahead by DMA into SPARE places. Spares are chosen right after the router of that layer has run
    (vloc = 0 from then on), so a place can never be overwritten while a running router still hands out its address.
    Until it is overwritten a spare keeps its expert (soft): asked for again, it is used from VRAM.
"""
import os, json, time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cupy as cp
import torch
import kern
from kern import rgemv, stream, i32, f32, i64, fn
from pack import OFF
from pack_q import part_offsets
from engine2 import pinned
from engine3 import Ornith3
from kq3 import gemv_q
from par import Par

dev = 'cuda'
HERE = os.path.dirname(os.path.abspath(__file__))
QBIN = os.environ.get('ORNITH_EXPERTS_Q') or os.path.join(os.path.dirname(HERE), 'experts_q.bin')
DMA_MISS = os.environ.get('DMA_MISS', '1') == '1'     # missing experts are copied by DMA while the cached ones compute (0: read over PCIe by the kernel)
HALF = float(os.environ.get('HALF', '100'))           # half-life (tokens) of the use counts that pick the expert to drop, 0 = the oldest
NOCACHE = os.environ.get('NOCACHE', '0') == '1'       # check: every expert zero-copy from RAM


def _patch_kern():
    """router2q = router2 with separate gate/up/down pointer lists (routed experts only; shared-expert weight in wout[8])"""
    s = kern._SRC
    i = s.index('extern "C" __global__ void router2('); j = s.index('extern "C" __global__ void router3(')
    r = s[i:j].replace('void router2(', 'void router2q(')
    a0 = r.index('        gu_w[2 * a] = b + o_gw;'); a1 = r.index('        a++;')
    r = r[:a0] + '        gu_w[a] = b; gu_s[a] = b + o_uw; dn_w[a] = b + o_dw; wout[a] = wj;\n' + r[a1:]
    b0 = r.index('    const long long b = shared_blob;'); b1 = r.index('    for (int q = nb; q < 8; q++)')
    r = r[:b0] + '    wout[8] = 1.f / (1.f + __expf(-sg));\n    counts[0] = a;\n' + r[b1:]
    r += '''
extern "C" __global__ void silu_mul3(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ h, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) h[i] = g[i] / (1.f + __expf(-g[i])) * u[i];
}
'''
    kern._SRC = s + r


_patch_kern()


class OrnithQ(Par, Ornith3):
    Q = True

    def __init__(self, **kw):
        kw.pop('ram_gb', None); kw.pop('vram_gb', None); kw.pop('warm_cache', None)
        kw.setdefault('free_gb', 1.0)
        m = json.load(open(QBIN[:-4] + '.json'))
        self.types_q = self.qt = [tuple(t) for t in m['types']]
        self.blob, self.layer_off = m['blob'], m['layer_off']
        self.maxblob, self.SS = max(self.blob), sum(self.blob)
        self.lofs = [sum(self.blob[:l]) for l in range(len(self.blob))]      # place of layer l inside a super-slot
        ps = lambda t: part_offsets(t)['size']
        self.pofs = [(0, ps(t[0]), ps(t[0]) + ps(t[1])) for t in self.qt]
        t0 = time.time()
        self._load_ram()
        (kw.get('log') or print)(f'experts: {self.layer_off[-1] / 1e9 + 256 * self.blob[-1] / 1e9:.1f} GB pinned in {time.time() - t0:.0f}s')
        super().__init__(ram_gb=13.5, warm_cache=False, **kw)                # ram_gb only selects the prefetch settings
        if not os.environ.get('PF2'):
            self.pf2 = 0                                       # 2-ahead prediction only served SSD reads
        self.mev = [torch.cuda.Event() for _ in range(self.L)]
        I = self.I
        z = lambda *n, dt=torch.float32: torch.zeros(*n, dtype=dt, device=dev)
        self.qA_g, self.qA_u, self.qA_d = (z(8, dt=torch.int64) for _ in range(3))
        self.qA_w, self.qA_n = z(9), z(2, dt=torch.int32)
        self.qG, self.qH = z(2, 9, I), z(9, I)
        # B list of every layer (host) -> device copy: 6 x 8 addresses, 8 weights (4 words), count (1 word)
        self.qB_host = torch.zeros(self.L, 53, dtype=torch.int64).pin_memory()
        self.qB_dev = torch.zeros(53, dtype=torch.int64, device=dev)
        n = self.qB_host.numpy()
        self.qB_np = [(n[l, :48].reshape(6, 8), n[l, 48:52].view(np.float32), n[l, 52:53].view(np.int32)) for l in range(self.L)]
        self.qB_a = [self.qB_dev[8 * i:8 * i + 8] for i in range(6)]
        self.qB_w, self.qB_n = self.qB_dev[48:52].view(torch.float32), self.qB_dev[52:53].view(torch.int32)
        P = lambda *a: torch.tensor(a, dtype=torch.int64, device=dev)
        self.qSh = []
        for l, d in enumerate(self.layers):
            b, g = d['shared'].data_ptr(), self.shared_g2[l]
            self.qSh.append((P(b + OFF['gw'], b + OFF['uw']), P(b + OFF['gs'], b + OFF['us']), torch.tensor(g[:2].copy(), device=dev),
                             P(b + OFF['dw']), P(b + OFF['ds']), torch.tensor(g[2:3].copy(), device=dev)))
        self._par_init()

    # ------------------------------------------------------------------ RAM
    def _load_ram(self):
        self.qram = []
        for b in self.blob:
            for tr in range(12):
                try:
                    self.qram.append(pinned(256 * b)); break
                except Exception:                 # pinned RAM of a previous process is not released yet
                    if tr == 11:
                        raise
                    time.sleep(1.0)
        self.qbase = [t.data_ptr() for t in self.qram]
        C = 32 << 20
        def rd(l, o):
            mv = memoryview(self.qram[l].numpy())[o:o + C]
            with open(QBIN, 'rb', buffering=0) as f:
                f.seek(self.layer_off[l] + o); n = 0
                while n < len(mv):
                    k = f.readinto(mv[n:])
                    if not k:
                        raise EOFError(QBIN)
                    n += k
        with ThreadPoolExecutor(6) as p:
            for f in [p.submit(rd, l, o) for l in range(len(self.blob)) for o in range(0, 256 * self.blob[l], C)]:
                f.result()

    def host_addr(self, l, e=0):
        return self.qbase[l] + e * self.blob[l]

    # ------------------------------------------------------------------ VRAM places
    def _arena_init(self, free_gb):
        super()._arena_init(free_gb)
        self.S_ss = self.A // self.SS
        self._slots_clear()

    def _slots_clear(self):
        self.lru = [OrderedDict() for _ in range(self.L)]     # e -> s, oldest first (vloc set)
        self.soft = [OrderedDict() for _ in range(self.L)]    # e -> s, spare places that still hold e (vloc = 0)
        self.qfree = [list(range(self.S_ss)) for _ in range(self.L)]
        self.freq = [[0.0] * self.E for _ in range(self.L)]; self.finc = 1.0      # growing increment instead of decaying all counts
        if hasattr(self, 'vloc_np'):
            self.vloc_np[:] = 0

    qx, qxb = 0, 0                          # places -1 .. -qx: super-slots outside the arena at address qxb (SpecQ.lend)

    def qaddr(self, l, s):
        if s < 0: return self.qxb - (s + 1) * self.SS + self.lofs[l]
        return self.arena.data_ptr() + self.A - (s + 1) * self.SS + self.lofs[l]

    def _limit(self, n, keep):
        """drop the experts in places >= n; keep=True: the places stay usable (empty), else they are gone"""
        for l in range(self.L):
            for d in (self.lru[l], self.soft[l]):
                for e in [e for e, s in d.items() if s >= n]:
                    del d[e]
                    self.vloc_np[l * self.E + e] = 0
            used = set(self.lru[l].values()) | set(self.soft[l].values())
            self.qfree[l] = [s for s in range(-self.qx, self.S_ss if keep else n) if s not in used]
        if not keep:
            self.S_ss = n

    def _sync(self):
        torch.cuda.synchronize(); self.cstream.synchronize()

    def ensure_kv(self, ntok):
        need = -(-ntok // self.CK)
        if need <= self.kv_chunks:
            return
        assert ntok <= self.max_ctx, f'context {ntok} > max_ctx {self.max_ctx}'
        self._sync()
        n = (self.A - need * self.CSB) // self.SS
        if n < self.S_ss:
            self._limit(n, False)
        self.kv_chunks = need
        self.stats['kv_grow'] += 1

    def reset(self):
        self._sync()
        self.S.zero_(); self.conv_state.zero_()
        self.rope_reset()
        if self.kv_chunks:
            self.kv_chunks, self.S_ss = 0, self.A // self.SS
            self._limit(self.S_ss, True)

    def vram_split(self):
        return self.kv_chunks * self.CSB / 2 ** 30, sum(len(d) * b for d, b in zip(self.lru, self.blob)) / 2 ** 30

    def prefill_begin(self, ntok, need):
        """VRAM buffer of `need` bytes above the KV cache of ntok tokens (fewer if there is less); experts in it are dropped"""
        self.ensure_kv(ntok)
        self._sync()
        kv = self.kv_bytes(ntok)
        need = min(need, self.A - kv)
        self._limit(min(self.S_ss, (self.A - kv - need) // self.SS), True)
        return self.arena[kv:kv + need]

    def prefill_end(self):
        self._sync()

    def _drop_order(self, l, d, busy):
        """experts of d that no running kernel uses, first to go first"""
        v = [e for e in d if e not in busy]
        if HALF: v.sort(key=self.freq[l].__getitem__)
        return v

    def _take(self, l, busy):
        """a place of layer l that no running kernel uses (call only after router l of this token has finished)"""
        if self.qfree[l]:
            return self.qfree[l].pop()
        for d in (self.soft[l], self.lru[l]):
            v = [e for e in d if e not in busy] if HALF else next(([e] for e in d if e not in busy), None)
            if v:
                e = min(v, key=self.freq[l].__getitem__) if HALF else v[0]
                self.vloc_np[l * self.E + e] = 0
                return d.pop(e)
        return None

    # ------------------------------------------------------------------ one layer, CPU side
    def _set_ptrs_B(self, l, ex, exB):
        E, lru, soft, base = self.E, self.lru[l], self.soft[l], l * self.E
        busy = set(ex)
        a, wt, cnt = self.qB_np[l]
        _, o_u, o_d = self.pofs[l]
        wBl = self._wB_np[l]
        F, nd = self.freq[l], 0
        for e in ex:
            F[e] += self.finc
            if e in lru:
                lru.move_to_end(e)
        for j, e in enumerate(exB):
            d = 0
            if e in lru:                                   # copied ahead, but the router ran before the table entry was set
                src = self.qaddr(l, lru[e]); self.stats['late_hit'] += 1
            elif e in soft:
                s = lru[e] = soft.pop(e)
                src = self.vloc_np[base + e] = self.qaddr(l, s)
                self.stats['soft_hit'] += 1
            else:
                src = self.host_addr(l, e); self.stats['ram'] += 1
                s = None if NOCACHE else self._take(l, busy)
                if s is not None:
                    lru[e] = s
                    d = self.vloc_np[base + e] = self.qaddr(l, s)
                    if DMA_MISS:
                        cp.cuda.runtime.memcpyAsync(d, src, self.blob[l], 1, self.cstream.cuda_stream)
                        src, d = d, 0; nd += 1
                    # complete after MoE_B(l), next read by the next token's router
            a[0, j], a[1, j], a[2, j] = src, src + o_u, src + o_d
            a[3, j], a[4, j], a[5, j] = (d, d + o_u, d + o_d) if d else (0, 0, 0)
            wt[j] = wBl[j]
        cnt[0] = len(exB)
        if nd:
            ev = self.mev[l]; ev.record(self.cstream)
            self.cstream.query()                           # WDDM: submit the copies now
            torch.cuda.current_stream().wait_event(ev)     # part B comes next on this stream
        self.stats['vram'] += len(ex) - len(exB)
        if self.dmapf and not NOCACHE:                     # spare places for the next token's copies ahead
            n = self.dmapf - len(soft) - len(self.qfree[l])
            for e in self._drop_order(l, lru, busy)[:n] if n > 0 else ():
                soft[e] = lru.pop(e)
                self.vloc_np[base + e] = 0
        return None

    def _dma_ahead(self, l, pred, k=None, phase_l=None):
        n, cs, lru, soft = 0, self.cstream, self.lru[l], self.soft[l]
        for e in pred if self.gn else pred[:self.dmapf]:
            if e in lru:
                continue
            if n == self.dmapf: break
            if e in soft:
                s = lru[e] = soft.pop(e)
                self.vloc_np[l * self.E + e] = self.qaddr(l, s)
                continue
            if self.qfree[l]:
                s = self.qfree[l].pop()
            elif soft:
                s = soft.popitem(last=False)[1]
            else:
                break
            if n == 0 and self.dmaph and not DMA_MISS:     # (with DMA_MISS no kernel reads over PCIe)
                cs.wait_event(self.evph[l if phase_l is None else phase_l])
            cp.cuda.runtime.memcpyAsync(self.qaddr(l, s), self.host_addr(l, e), self.blob[l], 1, cs.cuda_stream)
            lru[e] = s
            self.vloc_np[l * self.E + e] = self.qaddr(l, s)
            n += 1
        if n:
            ev = torch.cuda.Event(); ev.record(cs)
            self.dma_ev[l] = ev
            self.stats['dma_ahead'] += n

    def _after_router_b(self, i, ex, protect, used):
        if not self.dmapf or NOCACHE:
            return
        from engine3 import DMA2
        if DMA2 and self.pf2:
            if i + 2 < self.L:
                self._dma_ahead(i + 2, [e for e in self._pred2_np[i + 2].tolist() if e >= 0], phase_l=i + 1)
        elif self.prefetch and i + 1 < self.L:
            self._dma_ahead(i + 1, [e for e in self._pred_np[i + 1].tolist() if e >= 0])

    def _finish_token(self, used):
        if HALF:
            self.finc *= 2 ** (1 / HALF)
            if self.finc > 1e30:
                self.freq = [[v / self.finc for v in F] for F in self.freq]; self.finc = 1.0
        torch.cuda.current_stream().synchronize()
        self.cstream.synchronize()

    # ------------------------------------------------------------------ one layer, GPU side
    def _router2(self, l, d, common, s):
        if self.rt: return self._rt(l, s)
        zero = (i64(0),) * 6
        for on, dl, lg, host, k in ((self.pf2, 2, self.rlog3, self.pred2_host, self.pf2), (self.prefetch, 1, self.rlog2, self.pred_host, self.prefetch)):
            if on and l + dl < self.L:
                dn = self.layers[l + dl]
                rgemv('bf16', dn['rw_p'], None, None, self.h, lg, self.E + 1, self.H, 1, assign=True)
                fn('router')((1,), (256,), (lg.data_ptr(), dn['sgate'].data_ptr(), self.h.data_ptr(), self.loc.data_ptr(), i64(0), i32(l + dl),
                                            i32(self.E), i32(self.H), i32(k), f32(0.0), self.dummy_w.data_ptr(), host[l + dl].data_ptr(),
                                            self.dummy_c.data_ptr()) + zero + common, stream=s)
        _, o_u, o_d = self.pofs[l]
        fn('router2q')((1,), (256,), (self.rlog.data_ptr(), d['sgate'].data_ptr(), self.h.data_ptr(), self.vloc.data_ptr(), i64(0), i32(l),
                                      i32(self.E), i32(self.H), i32(self.K), f32(self.adaptive), self.qA_w.data_ptr(), self.routes_host[l].data_ptr(),
                                      self.qA_n.data_ptr(), self.qA_g.data_ptr(), self.qA_u.data_ptr(), i64(0), self.qA_d.data_ptr(), i64(0), i64(0),
                                      i64(0), i64(o_u), i64(o_d), i64(0), i64(0), i64(0), i64(0), i32(0), self.g2tab.data_ptr(), self.g2sh[l].data_ptr(),
                                      self.routesB[l].data_ptr(), self.wB[l].data_ptr(), i64(0), i64(0), f32(self.skip_b)), stream=s)

    def _experts(self, l, g, u, d, w, n, dst=(None,) * 3, shared=False):
        H, I, (bg, bu, bd) = self.H, self.I, self.qt[l]
        self.qG.zero_()
        gemv_q(bg, H, I, g, self.h, self.qG[0], 8, ystride=I, mcount=n, wdst=dst[0])
        gemv_q(bu, H, I, u, self.h, self.qG[1], 8, ystride=I, mcount=n, wdst=dst[1])
        if shared:
            sw, ss, sg, dw, ds, dg = self.qSh[l]
            rgemv('nvfp4', sw, ss, sg, self.h, self.qG[0, 8], I, H, 2, xdiv=2, ystride=9 * I)
        fn('silu_mul3')(((9 * I + 255) // 256,), (256,), (self.qG[0].data_ptr(), self.qG[1].data_ptr(), self.qH.data_ptr(), i32(9 * I)), stream=stream())
        gemv_q(bd, I, H, d, self.qH, self.x, 8, xstride=I, wts=w, mcount=n, wdst=dst[2])
        if shared:
            rgemv('nvfp4', dw, ds, dg, self.qH[8], self.x, H, I, 1, wts=w[8:9])

    def _moe_A(self, l):
        if self.fuse: return self._moe_f(l, 0, stream())
        self._experts(l, self.qA_g, self.qA_u, self.qA_d, self.qA_w, self.qA_n[0:1], shared=True)

    def _moe_B(self, l):
        fn('cpyn')((1,), (128,), (self.qB_host[l].data_ptr(), self.qB_dev.data_ptr(), i32(53)), stream=stream())
        if self.fuse: return self._moe_f(l, 1, stream())
        a = self.qB_a
        self._experts(l, a[0], a[1], a[2], self.qB_w, self.qB_n, dst=a[3:6])

    # ------------------------------------------------------------------ hot set / settings
    def save_hot(self, path):
        json.dump({'q': [list(d) for d in self.lru]}, open(path, 'w'))

    def load_hot(self, path):
        t0 = time.time()
        try:
            q = json.load(open(path))['q']
        except Exception:
            return 0.0
        self._sync()
        for l, es in enumerate(q):
            for e in es[-len(self.qfree[l]):] if self.qfree[l] else []:
                if e in self.lru[l] or e in self.soft[l]:
                    continue
                s = self.qfree[l].pop()
                cp.cuda.runtime.memcpyAsync(self.qaddr(l, s), self.host_addr(l, e), self.blob[l], 1, self.cstream.cuda_stream)
                self.lru[l][e] = s
                self.vloc_np[l * self.E + e] = self.qaddr(l, s)
        self.cstream.synchronize()
        return time.time() - t0

    def set_ram_gb(self, gb):
        return self.SS * 256 / 2 ** 30                    # fixed: all experts stay pinned
