"""Chunked prefill for the Q2/Q3/Q4 experts (layout: pack_q.py): like prefill.py, but the routed experts come straight
from pinned RAM. Two VRAM regions of 256 * maxblob bytes take the layers in turn: layer l+1 is copied (DMA, own stream) while
layer l computes. No file reads, no host buffers.

Engine attributes used: host_addr(l), blob[l], types_q[l] = (gate, up, down) bits, maxblob, ensure_kv(ntok),
prefill_begin(ntok, need_bytes) -> uint8 VRAM buffer above the KV cache, prefill_end(); the rest as in prefill.py.
"""
import os, time
import numpy as np
import cupy as cp
import torch
from kern import fn as kfn, rgemv, stream, i32, f32
from kern_prefill import fn as pfn, bgemm
from kern_prefill_q import bgemm_q, part_offsets
from kq3 import gemv_q
from pack import OFF                       # layout of the NVFP4 shared expert blob
from prefill import Prefill, PER_TOK, ATTN12
from engine2 import KINT, KVB, KVV
from kv4 import Read
from kint import round_x
import kintg, kern_exp_i
EXPI = os.environ.get('EXPI', '1') == '1'      # experts with x in 8 bits, four products per instruction (kern_exp_i.py)

dev = 'cuda'
SLACK = 64 * 2 ** 20
CAP = None
STAGE = 64                      # sparse mode: missing experts per layer that find no cache place are copied here
FEW = int(os.environ.get('PF_FEW', '16'))      # sparse mode: experts with at most this many tokens go through the decode kernel (the matrix kernel always computes 64 rows)
SPARSE = int(os.environ.get('PF_SPARSE', '384'))    # pieces up to this many tokens fetch only the experts they use and keep the VRAM cache


class PrefillQ(Prefill):
    def __init__(self, eng, int8_attn=False):       # not Prefill.__init__: that pins 866 MB and opens experts.bin
        self.e = e = eng
        self.int8_attn = int8_attn      # DP4A Q.K for contexts beyond the exact window (slightly lossy)
        self.types = getattr(e, 'types_q', None) or e.types   # engine_q3 calls it types_q (e.types: attention kinds in engine.py)
        self.RB = 256 * int(e.maxblob)  # bytes of one VRAM region
        self.off = []                   # per layer: byte offsets of gate, up, down inside a blob
        for l in range(e.L):
            o, size = part_offsets(self.types[l])
            assert size == e.blob[l] <= e.maxblob, f'layer {l}: blob {e.blob[l]} != {size} for types {self.types[l]}'
            self.off.append(o)
        self.xmap = torch.zeros(4096 * 8, dtype=torch.int32, device=dev)
        self.rsc = torch.zeros(4096 * 8, device=dev)
        self.roff = torch.zeros(257, dtype=torch.int32, device=dev)
        self.roff1 = torch.zeros(2, dtype=torch.int32, device=dev)
        self.cstream = torch.cuda.Stream()
        self.P = lambda *ts: torch.tensor([t.data_ptr() for t in ts], dtype=torch.int64, device=dev)
        self.mem, self.consts = None, {}
        M = 8 * (SPARSE + 64); self.pa_host = torch.zeros(e.L, 3, M, dtype=torch.int64).pin_memory(); self.pa_dev = torch.zeros(3, M, dtype=torch.int64, device=dev)
        self.adr_host = torch.zeros(e.L, 3, 256, dtype=torch.int64).pin_memory(); self.adr_dev = torch.zeros(3, 256, dtype=torch.int64, device=dev)
        self.CH = 4096                  # chunk size, set by _layout from the memory of each prompt

    rb = None                       # bytes of one expert region in the present layout (0: sparse mode, none)

    def _need(self, n):
        """VRAM bytes for a prompt of n tokens: two expert layers + the activations of one chunk"""
        return 2 * (STAGE * int(self.e.maxblob) // 2 if self.sparse else self.RB) + SLACK + PER_TOK * min(4096, max(256, -(-n // 64) * 64)) + 4 * 2 ** 20

    def _layout(self, mem):
        """place the prefill buffers in mem"""
        a = -mem.data_ptr() % 256
        mem = mem[a:]
        rb = STAGE * int(self.e.maxblob) // 2 if self.sparse else self.RB
        if self.mem is not None and rb == self.rb and mem.data_ptr() == self.mem.data_ptr() and mem.numel() == self.mem.numel():
            return
        self.mem, self.rb = mem, rb
        avail = mem.numel() - 2 * rb - SLACK
        self.CH = int(min(4096, max(256, avail // PER_TOK)) // 64 * 64)
        T = self.CH
        off = [2 * rb]

        def take(n, dt=torch.float32):
            sz = n * torch.tensor([], dtype=dt).element_size()
            o = (off[0] + 255) // 256 * 256
            off[0] = o + sz
            assert off[0] <= mem.numel(), 'expert cache pool too small for prefill buffers'
            return mem[o:o + sz].view(dt)

        self.X, self.HN = take(T * 2048).view(T, 2048), take(T * 2048).view(T, 2048)
        self.QKV, self.QKV2 = take(T * 8192).view(T, 8192), take(T * 8192).view(T, 8192)
        self.Z, self.OL, self.QR = take(T * 4096).view(T, 4096), take(T * 4096).view(T, 4096), take(T * 4096).view(T, 4096)
        self.KVb = take(T * 1024).view(T, 1024)
        self.AB, self.GB = take(T * 64).view(T, 64), take(T * 64).view(T, 64)
        self.RL, self.RW = take(T * 257).view(T, 257), take(T * 9).view(T, 9)
        self.ROUT = take(T * 8, torch.int32).view(T, 8)
        self.G1, self.U1, self.H1 = (take(T * 8 * 512).view(T * 8, 512) for _ in range(3))
        self.SG, self.SU, self.SH = (take(T * 512).view(T, 512) for _ in range(3))
        b0, x = mem.data_ptr(), np.arange(256, dtype=np.int64)     # [layer][gate/up/down][expert] weight pointers
        wp = np.stack([[b0 + (l % 2) * self.RB + x * int(self.e.blob[l]) + o for o in self.off[l]] for l in range(self.e.L)])
        self.wp = torch.from_numpy(wp).to(dev)

    def close(self):
        pass

    tick = None

    @torch.no_grad()
    def run(self, ids, p0=0, log=None, emb=None, tick=None):
        """emb: optional (index LongTensor, rows FloatTensor [n, H]) replacing the input embeddings of ids[index]
        (image tokens get the vision encoder output instead of the token embedding)
        tick(l): called between layer l and l + 1 with the card idle; MultiQ.step() of OTHER slots may run in it. What this piece still needs
        then: its rows X, the ring and the copied experts of layer l + 1, all inside the borrowed memory. False: do not call again"""
        e, n = self.e, len(ids)
        self.emb, self.sparse, self.tick = emb, n <= SPARSE, tick
        e.ensure_kv(p0 + n)
        rd = Read.need(min(4096, n)) if p0 + n > e.WIN else 0
        sb = -(-(p0 + n) // e.CK) * 2 * e.CK * 136 if KVV and p0 + n > e.WIN else 0       # V rows of one layer, copied from RAM
        mem = e.prefill_begin(p0 + n, self._need(n) + sb + rd); held = None
        if self.sparse or tick:                 # (tick: also not to the steps in between) places under the borrowed buffers must not be handed out meanwhile
            lim = (e.arena.data_ptr() + e.A - mem.data_ptr() - mem.numel()) // e.SS
            held = [[s for s in q if s >= lim] for q in e.qfree]
            for q in e.qfree: q[:] = [s for s in q if s < lim]      # in place: e may be a slot view of the real engine (multi_q3)
        self.rd = None
        if rd and mem.numel() - rd - sb >= self._need(min(n, 256)): self.rd = Read(mem[mem.numel() - rd:], min(4096, n)); mem = mem[:mem.numel() - rd]
        if sb: a = (mem.numel() - sb) // 256 * 256 - mem.data_ptr() % 256; self.vst, mem = mem[a:a + sb], mem[:a]
        try:
            torch.cuda.synchronize()            # in-flight cache copies / decode kernels may still use this VRAM
            self._layout(mem)
            t0 = time.time()
            for c in range(0, n, self.CH):
                self._chunk(ids[c:c + self.CH], p0 + c, c)
                if log:
                    log(f'prefill {min(c + self.CH, n)}/{n} tokens ({time.time() - t0:.0f}s)')
            # leave the last hidden state in e.x and compute its logits
            T = n - (n - 1) // self.CH * self.CH
            e.x.copy_(self.X[T - 1])
            kfn('rmsnorm1p')((1,), (256,), (e.x.data_ptr(), e.norm.data_ptr(), e.h.data_ptr(), i32(e.H), f32(e.eps)), stream=stream())
            if hasattr(e, 'head_logits'):           # Ornith3: honours the language filter
                e.head_logits(assign=False)
            else:
                e.logits.zero_()
                rgemv('nvfp4', e.lm_p, e.lm_sp, e.lm_g, e.h, e.logits, e.V, e.H, 1)
        finally:
            torch.cuda.synchronize()            # all streams: nothing may touch the borrowed VRAM any more
            for h, q in zip(held or (), e.qfree): q[:0] = h
            self.tick = None
            e.prefill_end()
        return e.logits

    def _const(self, key, make):
        """small device tensors that never change: made once (torch.tensor(..., device=cuda) waits for the whole queue every time)"""
        if key not in self.consts: self.consts[key] = make()
        return self.consts[key]

    def _ibuf(self):
        """x as bytes for the integer kernels (kintg.py), used at once on this stream"""
        if getattr(self, 'xbuf', None) is None: self.xbuf = torch.empty(kintg.bytes_for(4096, 4096), dtype=torch.uint8, device=dev)
        return self.xbuf

    def _kw(self, m, *rows):
        """integer matrix -> bf16 in a scratch buffer (used at once, on this stream); addresses of the given rows"""
        if getattr(self, 'kbuf', None) is None: self.kbuf = torch.empty(12288 * 2048, dtype=torch.bfloat16, device=dev)
        m.unpack(self.kbuf, stream())
        return [self._const(('kw', r * m.K), lambda: self.P(self.kbuf[r * m.K:])) for r in rows]

    def _fetch(self, l, counts, main):
        """weight addresses of the experts this piece uses: in the VRAM cache where they are; the most used missing ones are copied into
        the cache, the others are read by the kernel straight from pinned RAM. (The routes were just read: no kernel of layer l runs.)"""
        e = self.e; lru, soft, base = e.lru[l], e.soft[l], l * e.E
        use = np.nonzero(counts)[0].tolist(); busy = set(use); F = e.freq[l]; adr = np.zeros(256, np.int64); miss = []
        for x in use:
            F[x] += e.finc * float(counts[x])
            if x in soft:
                lru[x] = soft.pop(x); e.vloc_np[base + x] = e.qaddr(l, lru[x])
            if x in lru:
                lru.move_to_end(x); adr[x] = e.qaddr(l, lru[x])
            else:
                miss.append(x)
        miss.sort(key=lambda x: -counts[x]); nd, ns, lim = 0, 0, len(e.qfree[l]) + max(8, e.S_ss // 3)
        for x in miss:
            s = e._take(l, busy) if nd < lim else None
            if s is None:
                adr[x] = e.host_addr(l, x)
                if ns < STAGE: d = self.mem.data_ptr() + ns * int(e.blob[l]); cp.cuda.runtime.memcpyAsync(d, int(adr[x]), int(e.blob[l]), 1, self.cstream.cuda_stream); adr[x] = d; ns += 1
                continue
            lru[x] = s; adr[x] = e.vloc_np[base + x] = e.qaddr(l, s); nd += 1
            cp.cuda.runtime.memcpyAsync(int(adr[x]), e.host_addr(l, x), int(e.blob[l]), 1, self.cstream.cuda_stream)
        if nd or ns:
            ev = torch.cuda.Event(); ev.record(self.cstream); self.cstream.query(); main.wait_event(ev)
        self.fetched = getattr(self, 'fetched', 0) + len(miss)
        self.adr3 = adr[None] + np.array(self.off[l], np.int64)[:, None]; self.adr_host[l].copy_(torch.from_numpy(self.adr3)); self.adr_dev.copy_(self.adr_host[l], non_blocking=True)
        return self.adr_dev

    def _stage(self, i, n, s):
        """V rows of full layer i for n tokens: RAM -> self.vst (after the kernel that has just written the new ones)"""
        e = self.e; k = -(-n // e.CK); kb, sb = 2 * e.CK * 128, 2 * e.CK * 8; _, h, _, hs = e.kvp[i]; d = self.vst.data_ptr(); cp_ = cp.cuda.runtime.memcpyAsync
        for j, c in enumerate(e.vchunks(k)):
            cp_(d + j * kb, h + c * e.CSB, kb, 1, s.ptr); cp_(d + k * kb + j * sb, hs + c * e.CSB, sb, 1, s.ptr)
        return d, d + k * kb

    def _chunk(self, ids, p0, c0=0):
        e, T, H, s = self.e, len(ids), self.e.H, stream()
        self.roff1[0], self.roff1[1] = 0, T
        X = self.X[:T]
        X.copy_(e.embed[torch.tensor(ids)].float())
        if getattr(self, 'emb', None) is not None:              # image tokens of this chunk: vision embeddings
            idx, rows = self.emb
            m = (idx >= c0) & (idx < c0 + T)
            if m.any():
                X[(idx[m] - c0).to(X.device)] = rows[m].to(X.device, torch.float32)
        main = torch.cuda.current_stream()
        # everything submitted so far must be done with the two regions: decode kernels reading slots that lay there,
        # and the last two layers of the previous chunk
        start = torch.cuda.Event(); start.record(main)
        h2d_ev = [None] * e.L                  # copy of layer l's experts into VRAM region l%2 finished
        moe_ev = [None] * e.L                  # layer l's expert GEMMs finished (region l%2 free again)

        def h2d(l):                            # pinned RAM -> VRAM region l%2, on the copy stream
            self.cstream.wait_event(moe_ev[l - 2] if l >= 2 else start)
            cp.cuda.runtime.memcpyAsync(self.mem.data_ptr() + (l % 2) * self.RB, int(e.host_addr(l)), 256 * int(e.blob[l]), 1,
                                        self.cstream.cuda_stream)
            ev = torch.cuda.Event(); ev.record(self.cstream); h2d_ev[l] = ev
            ev.query()                         # WDDM: submit the batched copy now

        if not self.sparse:
            h2d(0)
        for l, d in enumerate(e.layers):
            if l + 1 < e.L and not self.sparse:                    # bring layer l+1 into VRAM while this layer computes
                h2d(l + 1)
            pfn('rmsnorm1p_rows')((T,), (256,), (X.data_ptr(), d['ln1'].data_ptr(), self.HN.data_ptr(), i32(H), f32(e.eps)), stream=s)
            if d['kind'] == 'lin':
                i = d['idx']
                bgemm('f32', d['ab_p'], None, None, self.roff1, self.HN, H, self.AB, 64, 64, H, 1, T)
                if KINT == 6:
                    xs = kintg.prep(self.HN, H, T, H, self._ibuf(), s); m = d['ki_in']
                    kintg.gemm(m, xs, T, self.QKV, 8192, 0, 8192, stream=s); kintg.gemm(m, xs, T, self.Z, 4096, 8192, 4096, stream=s)
                elif KINT:
                    round_x(self.HN, T * H, s)
                    a, b = self._kw(d['ki_in'], 0, 8192)
                    bgemm('bf16', a, None, None, self.roff1, self.HN, H, self.QKV, 8192, 8192, H, 1, T)
                    bgemm('bf16', b, None, None, self.roff1, self.HN, H, self.Z, 4096, 4096, H, 1, T)
                else:
                    bgemm('fp8', d['qkv_p'], None, d['qkv_s'], self.roff1, self.HN, H, self.QKV, 8192, 8192, H, 1, T)
                    bgemm('fp8', d['z_p'], None, d['z_s'], self.roff1, self.HN, H, self.Z, 4096, 4096, H, 1, T)
                pfn('conv_seq')(((8192 + 127) // 128,), (128,), (self.QKV.data_ptr(), self.QKV2.data_ptr(), e.conv_state[i].data_ptr(),
                                                                   d['conv'].data_ptr(), i32(T), i32(8192)), stream=s)
                pfn('dn_qknorm')((T, 32), (128,), (self.QKV2.data_ptr(), i32(8192)), stream=s)
                pfn('dn_gates')((T,), (32,), (self.AB.data_ptr(), d['A_log'].data_ptr(), d['dt_bias'].data_ptr(), self.GB.data_ptr()), stream=s)
                pfn('dn_recur_seq')((32,), (128,), (self.QKV2.data_ptr(), self.GB.data_ptr(), e.S[i].data_ptr(), self.Z.data_ptr(),
                                                     d['normw'].data_ptr(), self.OL.data_ptr(), i32(T), f32(e.eps)), stream=s)
                if KINT == 6:
                    kintg.gemm(d['ki_out'], kintg.prep(self.OL, 4096, T, 4096, self._ibuf(), s), T, X, H, add=True, stream=s)
                else:
                    if KINT: round_x(self.OL, T * 4096, s)
                    bgemm(*(('bf16', self._kw(d['ki_out'], 0)[0], None, None) if KINT else ('fp8', d['out_p'], None, d['out_s'])), self.roff1, self.OL, 4096, X, H, H, 4096, 1, T, acc=1)
            else:
                i = d['idx']
                kv8 = int(e.kv8)
                if KINT == 6:
                    xs = kintg.prep(self.HN, H, T, H, self._ibuf(), s); m = d['ki_in']
                    kintg.gemm(m, xs, T, self.QKV, 8192, 0, 8192, stream=s); kintg.gemm(m, xs, T, self.KVb, 1024, 8192, 1024, stream=s)
                else:
                    if KINT:
                        round_x(self.HN, T * H, s)
                        a, *kvp = self._kw(d['ki_in'], 0, 8192, 8704); kf, k0, k1 = 'bf16', None, None
                        bgemm('bf16', a, None, None, self.roff1, self.HN, H, self.QKV, 8192, 8192, H, 1, T)
                    else:
                        bgemm('fp8', d['q_p'], None, d['q_s'], self.roff1, self.HN, H, self.QKV, 8192, 8192, H, 1, T)
                        p = self.P(d['k'], d['v']); kvp = p[0:1], p[1:2]; kf, k0, k1 = 'fp8', d['kv_s'][0:1], d['kv_s'][1:2]
                    # k and v as two groups over the same rows would need two outputs; run them separately
                    bgemm(kf, kvp[0], None, k0, self.roff1, self.HN, H, self.KVb, 1024, 512, H, 1, T)
                    bgemm(kf, kvp[1], None, k1, self.roff1, self.HN, H, self.KVb[:, 512:], 1024, 512, H, 1, T)
                kc, vc, ks, vs = e.kvp[i]
                kx = (e.kst[i].data_ptr(),) if KVB == 4 else ()
                assert not kx or (ATTN12 and not self.int8_attn), 'KVB=4 only has attn_prefill12'
                pfn('attn_prep_rows', KV8=kv8, **e.kvdefs)((T, 18), (256,), (self.QKV.data_ptr(), self.KVb.data_ptr(), d['qn'].data_ptr(), d['kn'].data_ptr(),
                                                                e.cos.data_ptr(), e.sin.data_ptr(), i32(p0), self.QR.data_ptr(), self.Z.data_ptr(),
                                                                kc, vc, ks, vs, i32(e.max_ctx), f32(e.eps), e.Kr[i].data_ptr(), e.Vr[i].data_ptr(), i32(e.RING),
                                                                e.rp.data_ptr()) + kx, stream=s)
                if KVV and p0 + T > e.WIN: vc, vs = self._stage(i, p0 + T, s)
                use_i8 = self.int8_attn and kv8 and p0 + T > e.WIN
                v12 = kv8 and not use_i8 and ATTN12           # 1.5x faster (pipelined K/V loads, 2 blocks per SM), same math
                pf_ = lambda k, **m: pfn(k, KV8=kv8, **m, **e.kvdefs)
                if not (kx and self.rd and p0 + T > e.WIN and self.rd.run(i, pf_, lambda ML: pf_('attn_prefill12', PFW=1)(((T + 3) // 4, 2), (256,), (self.QR.data_ptr(), self.Z.data_ptr(), i32(T), i32(p0), kc, vc, ks, vs,
                        e.Kr[i].data_ptr(), e.Vr[i].data_ptr(), i32(e.max_ctx), i32(e.RING), i32(e.WIN), self.OL.data_ptr(), *kx, ML), stream=s),
                        T, p0, self.QR.data_ptr(), self.Z.data_ptr(), (kc, vc, ks, vs), e.max_ctx, e.WIN, self.OL.data_ptr(), *kx, s)):
                    pfn('attn_prefill_i8' if use_i8 else 'attn_prefill12' if v12 else 'attn_prefill7', KV8=kv8, **e.kvdefs)(
                        (((T + 3) // 4) if v12 else ((T + 7) // 8), 2), (256,), (self.QR.data_ptr(), self.Z.data_ptr(), i32(T), i32(p0),
                                                                         kc, vc, ks, vs,
                                                                         e.Kr[i].data_ptr(), e.Vr[i].data_ptr(), i32(e.max_ctx), i32(e.RING),
                                                                         i32(e.WIN if e.kv8 else 1 << 30), self.OL.data_ptr()) + kx, stream=s)
                if KINT == 6:
                    kintg.gemm(d['ki_out'], kintg.prep(self.OL, 4096, T, 4096, self._ibuf(), s), T, X, H, add=True, stream=s)
                else:
                    if KINT: round_x(self.OL, T * 4096, s)
                    bgemm(*(('bf16', self._kw(d['ki_out'], 0)[0], None, None) if KINT else ('fp8', d['o_p'], None, d['o_s'])), self.roff1, self.OL, 4096, X, H, H, 4096, 1, T, acc=1)
            # ---- MoE
            pfn('rmsnorm1p_rows')((T,), (256,), (X.data_ptr(), d['ln2'].data_ptr(), self.HN.data_ptr(), i32(H), f32(e.eps)), stream=s)
            bgemm('bf16', d['rw_p'], None, None, self.roff1, self.HN, H, self.RL, 257, 257, H, 1, T)
            pfn('router_rows')((T,), (256,), (self.RL.data_ptr(), i32(e.E), i32(e.K), f32(e.adaptive), self.ROUT.data_ptr(), self.RW.data_ptr()), stream=s)
            if CAP is not None: CAP(l, self.HN[:T], self.ROUT[:T], self.RW[:T])      # measurements (corr.py)
            # shared expert (all tokens), weighted by sigmoid(shared gate) = RW[:, 8]
            sb = d['shared'].data_ptr()
            sw = lambda key: self._const((l, key), lambda: torch.tensor([sb + OFF[key]], dtype=torch.int64, device=dev))
            g2 = e.shared_g2[l]
            bgemm('nvfp4', sw('gw'), sw('gs'), self._const((l, 'g0'), lambda: torch.tensor([g2[0]], device=dev)), self.roff1, self.HN, H, self.SG, 512, 512, H, 1, T)
            bgemm('nvfp4', sw('uw'), sw('us'), self._const((l, 'g1'), lambda: torch.tensor([g2[1]], device=dev)), self.roff1, self.HN, H, self.SU, 512, 512, H, 1, T)
            pfn('silu_mul_rows')(((T * 512 + 255) // 256,), (256,), (self.SG.data_ptr(), self.SU.data_ptr(), self.SH.data_ptr(), i32(T * 512)), stream=s)
            rs = self.RW[:T, 8].contiguous()
            bgemm('nvfp4', sw('dw'), sw('ds'), self._const((l, 'g2'), lambda: torch.tensor([g2[2]], device=dev)), self.roff1, self.SH, 512, X, H, H, 512, 1, T, rscale=rs, acc=1)
            # routed experts: sort token slots by expert
            routes = self.ROUT[:T].cpu().numpy().ravel()
            wts = self.RW[:T, :8].cpu().numpy().ravel()
            valid = routes >= 0
            slot_tok = np.repeat(np.arange(T, dtype=np.int32), 8)[valid]
            ex, w = routes[valid], wts[valid]
            tot = np.bincount(ex, minlength=256); few = tot[ex] <= FEW if self.sparse else np.zeros(len(ex), bool)
            order = np.lexsort((ex, few))                       # experts with few tokens last: one decode-kernel product per (token, expert)
            ex, slot_tok, w = ex[order], slot_tok[order], w[order]
            nb = len(ex) - int(few.sum()); counts = np.bincount(ex[:nb], minlength=256)
            roff = np.zeros(257, np.int32); roff[1:] = np.cumsum(counts)
            n = len(ex)
            self.xmap[:n].copy_(torch.from_numpy(slot_tok))
            self.rsc[:n].copy_(torch.from_numpy(w.astype(np.float32)))
            self.roff.copy_(torch.from_numpy(roff))
            maxc = int(counts.max()) if nb else 0
            if self.sparse:
                wp = self._fetch(l, tot, main)
                if nb < n:
                    self.pa_host[l, :, :n - nb] = torch.from_numpy(self.adr3[:, ex[nb:]]); pa = self.pa_dev; pa[:, :n - nb].copy_(self.pa_host[l, :, :n - nb], non_blocking=True)
            else:
                main.wait_event(h2d_ev[l]); wp = self.wp[l]
            bg, bu, bd = self.types[l]
            if EXPI and nb:
                xs = kern_exp_i.prep(self.HN, H, T, H, self._ibuf(), s)
                kern_exp_i.egemm(bg, wp[0], self.roff, xs, self.G1, 512, 512, H, 256, maxc, xmap=self.xmap); kern_exp_i.egemm(bu, wp[1], self.roff, xs, self.U1, 512, 512, H, 256, maxc, xmap=self.xmap)
            else:
                bgemm_q(bg, wp[0], self.roff, self.HN, H, self.G1, 512, 512, H, 256, maxc, xmap=self.xmap)
                bgemm_q(bu, wp[1], self.roff, self.HN, H, self.U1, 512, 512, H, 256, maxc, xmap=self.xmap)
            if nb < n:
                m = n - nb; G, U = self.G1[nb:n], self.U1[nb:n]; G.zero_(); U.zero_()
                gemv_q(bg, H, 512, pa[0], self.HN, G, m, xstride=H, ystride=512, xidx=self.xmap[nb:]); gemv_q(bu, H, 512, pa[1], self.HN, U, m, xstride=H, ystride=512, xidx=self.xmap[nb:])
            pfn('silu_mul_rows')(((n * 512 + 255) // 256,), (256,), (self.G1.data_ptr(), self.U1.data_ptr(), self.H1.data_ptr(), i32(n * 512)), stream=s)
            if EXPI and nb:
                kern_exp_i.egemm(bd, wp[2], self.roff, kern_exp_i.prep(self.H1, 512, nb, 512, self._ibuf(), s), X, H, H, 512, 256, maxc, cmap=self.xmap, rscale=self.rsc)
            else:
                bgemm_q(bd, wp[2], self.roff, self.H1, 512, X, H, H, 512, 256, maxc, cmap=self.xmap, rscale=self.rsc, acc=2)
            if nb < n:
                gemv_q(bd, 512, H, pa[2], self.H1[nb:n], X, m, xstride=512, ystride=H, wts=self.rsc[nb:], yidx=self.xmap[nb:])
            ev = torch.cuda.Event(); ev.record(main); moe_ev[l] = ev
            if self.tick and l + 1 < e.L:
                main.synchronize()                              # else the rest of this layer would count as time of the others
                if self.tick(l) is False: self.tick = None
