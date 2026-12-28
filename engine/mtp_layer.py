"""Draft layer (MTP) of the checkpoint for SpecQ: quantised, own short K/V ring, first DV rows of the output head only.
  pack: python mtp_layer.py pack <bits>  -> mtp_q<bits>.pt (experts in the formats of kq3.py: 2 or 4 bit, symmetric, least-square scales)
Row r of a call: (final hidden state after token p + r, token p + r + 1) -> guess for token p + r + 2 and its probability."""
import os, sys
import numpy as np, torch
from nogc import nogc
H_ = os.path.dirname(os.path.abspath(__file__)); BITS = int(os.environ.get('MTPB', 4)); DV = int(os.environ.get('MTPV', 65536)); WM = int(os.environ.get('MTPW', 256)); RM = 1024
F = lambda b: os.environ.get('ORNITH_MTP') or os.path.join(H_, f'mtp_q{b}.pt')
P = 'mtp.layers.0.'
SRC = r'''
#define FOR(i, n) _Pragma("unroll") for (int i = 0; i < (n); i++)
__device__ __forceinline__ float wsum(float v) { for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o); return v; }
__device__ __forceinline__ float bsum(float v, float* red) { v = wsum(v); if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v; __syncthreads(); v = 0.f; FOR(i, 8) v += red[i]; __syncthreads(); return v; }
// z[r] = [norm(embedding), norm(hidden)]
extern "C" __global__ void zin(const float* te, const float* h, const float* we, const float* wh, float* z, float eps) {
  __shared__ float red[8]; const int r = blockIdx.x >> 1, p = blockIdx.x & 1; const float* x = (p ? h : te) + r * 2048; const float* w = p ? wh : we; float s = 0.f;
  for (int i = threadIdx.x; i < 2048; i += 256) s += x[i] * x[i]; s = rsqrtf(bsum(s, red) / 2048.f + eps); for (int i = threadIdx.x; i < 2048; i += 256) z[(r * 2 + p) * 2048 + i] = x[i] * s * (1.f + w[i]); }
// q, k: norm + rotary; K / V ring [2][RM][256] fp32. blocks (18, row)
extern "C" __global__ void prep(const float* q, const float* kv, const float* qn, const float* kn, const float* cosT, const float* sinT, const long long* pos_p, float* qr, float* K, float* V, float eps) {
  __shared__ float xs[256], red[8]; const int b = blockIdx.x, r = blockIdx.y, t = threadIdx.x, pos = (int)*pos_p + r; const bool isq = b < 16; const int h = isq ? b : b - 16;
  float x = isq ? q[r * 8192 + h * 512 + t] : kv[r * 1024 + h * 256 + t]; x *= rsqrtf(bsum(x * x, red) / 256.f + eps) * (1.f + (isq ? qn[t] : kn[t])); xs[t] = x; __syncthreads();
  if (t < 64) { const int i = t & 31; const float c = cosT[pos * 32 + i], s = sinT[pos * 32 + i]; x = t < 32 ? xs[t] * c - xs[t + 32] * s : xs[t] * c + xs[t - 32] * s; }
  if (isq) { qr[r * 4096 + h * 256 + t] = x; return; } const int o = (h * RM + pos % RM) * 256 + t; K[o] = x; V[o] = kv[r * 1024 + 512 + h * 256 + t]; }
// attention over the last WM positions since p0. blocks (16 heads, row); 8 warps score different positions
extern "C" __global__ void att(const float* qr, const float* q, const float* K, const float* V, const long long* pos_p, const long long* p0, float* out) {
  __shared__ float Q[256], sc[WM]; const int h = blockIdx.x, r = blockIdx.y, t = threadIdx.x, ln = t & 31, w = t >> 5, g = h >> 3; const int T = (int)*pos_p + r + 1; const int a = max((int)*p0, T - WM), n = T - a;
  Q[t] = qr[r * 4096 + h * 256 + t] * 0.0625f; __syncthreads(); float mx = -3e38f;
  for (int i = w; i < n; i += 8) { const float4* k = (const float4*)(K + (size_t)(g * RM + (a + i) % RM) * 256); float s = 0.f;
    FOR(j, 2) { const float4 v = k[ln + 32 * j]; const float* e = Q + (ln + 32 * j) * 4; s += v.x * e[0] + v.y * e[1] + v.z * e[2] + v.w * e[3]; } s = wsum(s); if (ln == 0) sc[i] = s; mx = fmaxf(mx, s); }
  { __shared__ float m[8]; if (ln == 0) m[w] = mx; __syncthreads(); mx = m[0]; FOR(i, 7) mx = fmaxf(mx, m[i + 1]); __syncthreads(); }
  float acc = 0.f, den = 0.f; for (int i = 0; i < n; i++) { const float e = __expf(sc[i] - mx); den += e; acc = fmaf(e, V[(size_t)(g * RM + (a + i) % RM) * 256 + t], acc); }
  out[r * 4096 + h * 256 + t] = acc / den / (1.f + __expf(-q[r * 8192 + h * 512 + 256 + t])); }
'''
def quant(D, bits):
    """fp [N, K] on the card -> packed bytes (kq3.py formats): w = d*sc*q - dmin*mn with dmin = z*d, mn = sc (2 bit: groups of 16, z = 1.5; 4 bit: 32, z = 8)"""
    from pack_q import part_offsets
    N, K = D.shape; g, z, hi, sm = (16, 1.5, 3, 15) if bits == 2 else (32, 8., 15, 255); G = D.float().view(N, K // 256, 256 // g, g); a = G.abs().amax(-1).clamp_min(1e-12)
    lv = lambda s: (G / s[..., None] + z).round().clamp(0, hi); best = torch.full_like(a, 1e30); S = a.clone()
    for f in (1., .9, .8, .7, .6, .5, .45, .4, .35):
        s = a / z * f; e = ((lv(s) - z) * s[..., None] - G).square().sum(-1); k = e < best; best = torch.where(k, e, best); S = torch.where(k, s, S)
    d = (S.amax(-1) / sm).half().float().clamp_min(1e-7); sc = (S / d[..., None]).round().clamp(1, sm); q = lv(sc * d[..., None]).long().view(N, K); sc = sc.long()
    u32 = lambda v: torch.where(v > 0x7fffffff, v - (1 << 32), v).to(torch.int32); n = 32 // bits; W = u32((q.view(N, K // n, n) << (bits * torch.arange(n, device=D.device))).sum(-1)).view(N, K // 64 * bits, 2)
    if bits == 2: S4 = u32(((sc | sc << 4).view(N, K // 64, 4) << (8 * torch.arange(4, device=D.device))).sum(-1))
    else: S4 = u32(((sc | sc << 8).view(N, K // 64, 2) << (16 * torch.arange(2, device=D.device))).sum(-1))
    Dd = torch.stack([d, z * d], -1).half(); o = torch.cat([v.contiguous().view(-1).view(torch.uint8) for v in (W.permute(1, 0, 2), S4.T, Dd.permute(1, 0, 2))]); assert o.numel() == part_offsets(bits)['size'], (o.numel(), part_offsets(bits)); return o
def pack(bits):
    from weights import Weights; from kint import Mat
    W = Weights(os.environ['ORNITH_MODEL']); g = lambda k: W.raw(k).cuda().float(); d = {}; a = P + 'self_attn.'
    d['fc'], d['ki_in'], d['ki_out'] = (Mat(x, 6) for x in (g('mtp.fc.weight'), torch.cat([g(a + n + '_proj.weight') for n in 'qkv']), g(a + 'o_proj.weight')))
    d['n'] = [g(k + '.weight').cpu() for k in ('mtp.pre_fc_norm_embedding', 'mtp.pre_fc_norm_hidden', 'mtp.norm', a + 'q_norm', a + 'k_norm', P + 'input_layernorm', P + 'post_attention_layernorm')]
    d['rw'] = torch.cat([W.raw(P + 'mlp.gate.weight'), W.raw(P + 'mlp.shared_expert_gate.weight')]).contiguous(); part = lambda pre, b: torch.cat([quant(g(f'{pre}.{n}_proj.weight'), b) for n in ('gate', 'up', 'down')]).cpu()
    d['sh'] = part(P + 'mlp.shared_expert', 4); d['ex'] = torch.stack([part(P + f'mlp.experts.{e}', bits) for e in range(256)]); torch.save(d, F(bits)); print(bits, 'bit', d['ex'].numel() / 2**20, 'MB experts')

_mk = {}
def _kr(nb, rw):
    """kern_batch.bgemv over chosen rows of the matrix: row n is row RIX[n]"""
    if nb not in _mk:
        import cupy as cp, kern_batch as b; t = b._SRC
        for o, w in (('const int* __restrict__ mcount, int N)', 'const int* __restrict__ mcount, int N, const int* __restrict__ RIX)'), ('uint2 q = *((const uint2*)(Wb + (size_t)n * (KK / 2)) + kg);', 'const int nr = RIX[n]; uint2 q = *((const uint2*)(Wb + (size_t)nr * (KK / 2)) + kg);'),
                     ('fp8_e4m3(Sb[(size_t)n * (KK / 16) + kg])', 'fp8_e4m3(Sb[(size_t)nr * (KK / 16) + kg])')): assert t.count(o) == 1, o; t = t.replace(o, w)
        _mk[nb] = cp.RawModule(code=t, options=('-std=c++14', '-DFMT=0', '-DKK=2048', f'-DRW={rw}', f'-DNB={nb}', '-DFULLX=1')).get_function('bgemv')
    return _mk[nb]
class Draft:
    """alloc() before the arena (SpecQ._spec_alloc), then run(n) = kernel launches (recordable) for n rows"""
    def __init__(self, e):
        z = lambda *n, dt=torch.float32: torch.zeros(*n, dtype=dt, device='cuda'); d = torch.load(F(BITS), weights_only=False); self.e = e
        for k in ('fc', 'ki_in', 'ki_out'): setattr(self, k, d[k].to_gpu())
        self.ne, self.nh, self.no, self.qn, self.kn, self.l1, self.l2 = (t.cuda() for t in d['n']); self.rw, self.sh, self.ex = d['rw'].cuda(), d['sh'].cuda(), d['ex'].cuda(); self.t = (BITS,) * 3
        A = lambda *t: torch.tensor(t, dtype=torch.int64, device='cuda'); b = d['ex'].shape[1]; p = b // 3; s = self.sh.data_ptr(); ps = self.sh.numel() // 3; self.ou, self.od = p, 2 * p
        self.loc = (torch.arange(256, device='cuda') * b + self.ex.data_ptr()).long(); self.rwp = A(*[self.rw.data_ptr()] * 2); self.shp = A(s, s + ps, s + 2 * ps)
        self.te, self.hd, self.z, self.x, self.h = z(2, 2048), z(2, 2048), z(2, 4096), z(2, 2048), z(2, 2048); self.q, self.kv, self.qr, self.o = z(2, 8192), z(2, 1024), z(2, 4096), z(2, 4096)
        self.Kr, self.Vr = z(2, RM, 256), z(2, RM, 256); self.pos, self.p0 = z(1, dt=torch.int64), z(1, dt=torch.int64); self.rl, self.sel, self.selw, self.sw = z(2, 1, 257), z(16, dt=torch.int32), z(16), z(2)
        self.aA, self.wA, self.nA, self.G, self.L = z(48, dt=torch.int64), z(34), z(2, dt=torch.int32), z(2, 2, 17, 512), z(2, DV); self.idx, self.prob = z(2, dt=torch.int64), z(2)
        self.shA, self.one, self.shW, self.Gs = z(48, dt=torch.int64), torch.ones(2, dtype=torch.int32, device='cuda'), z(34), z(2, 2, 17, 512); self.shA[[0, 16, 32]] = self.shp
        h = lambda *s, dt=torch.int32: torch.zeros(*s, dtype=dt).pin_memory(); self.hR, self.hB, self.hW, self.hP, self.hI, self.hC, self.hT, self.hpos = h(16), h(16), h(32, dt=torch.float32), h(16, dt=torch.int64), h(2, dt=torch.int64), h(2, dt=torch.float32), h(2, 2048, dt=torch.float32), h(1, dt=torch.int64)
        import json; self.ids = torch.tensor(sorted(json.load(open(os.path.join(H_, 'draft_vocab.json')))[:DV]), device='cuda'); assert len(self.ids) == DV; self.rix = torch.zeros(DV, dtype=torch.int32, device='cuda'); self.lang = 0; self.ids_l = self.ids.tolist()
        import cupy as cp; self.m = cp.RawModule(code=SRC, options=('-std=c++14', f'-DRM={RM}', f'-DWM={WM}')); self.g = {}; self.cnt = {}; self.gp = torch.cuda.graph_pool_handle()
    def run(self, n):
        import spec_pair as S; from spec_pair import _k, a_; from kern import stream, i32, i64, f32, rgemv; from kern_prefill import fn as pfn; from kern_batch import bgemv, fn as bfn
        e, s, K = self.e, stream(), self.m.get_function; nrm = lambda x, w, o: pfn('rmsnorm1p_rows')((n,), (256,), (a_(x), a_(w), a_(o), i32(2048), f32(1e-6)), stream=s)
        self.te[:n].copy_(self.hT[:n], non_blocking=True); self.hd[:n].copy_(e.sH[:n]); self.pos.copy_(self.hpos, non_blocking=True)      # inputs: part of the graph
        K('zin')((2 * n,), (256,), (a_(self.te), a_(self.hd), a_(self.ne), a_(self.nh), a_(self.z), f32(1e-6)), stream=s); self.fc.mul(self.z, self.x, n=n, xs=4096, ys=2048, stream=s); nrm(self.x, self.l1, self.h)
        self.ki_in.mul(self.h, self.q, self.kv, 8192, n, 2048, 8192, 1024, stream=s)
        K('prep')((18, n), (256,), (a_(self.q), a_(self.kv), a_(self.qn), a_(self.kn), a_(e.cos), a_(e.sin), a_(self.pos), a_(self.qr), a_(self.Kr), a_(self.Vr), f32(1e-6)), stream=s)
        K('att')((16, n), (256,), (a_(self.qr), a_(self.q), a_(self.Kr), a_(self.Vr), a_(self.pos), a_(self.p0), a_(self.o)), stream=s)
        self.ki_out.mul(self.o, self.x, n=n, xs=4096, ys=2048, add=True, stream=s); nrm(self.x, self.l2, self.h)
        rgemv('bf16', self.rwp, None, None, self.h, self.rl, 257, 2048, n, xstride=2048, ystride=257, assign=True)
        _k('top', 2, 1)((5,), (256,), (a_(self.rl), i32(8), i32(0), a_(self.sel), a_(self.selw), a_(self.sw), a_(self.hP), a_(self.G), i32(self.G.numel())), stream=s)
        _k('uni', 2)((1,), (32,), (a_(self.sel), a_(self.selw), a_(self.sw), a_(self.loc), i32(n), f32(0.), i64(self.ou), i64(self.od), a_(self.aA), a_(self.wA), a_(self.nA), a_(self.hR), a_(self.hB), a_(self.hW)), stream=s)
        self.shW[0:1].copy_(self.wA[16:17]); self.shW[17:18].copy_(self.wA[33:34]); self.Gs.zero_()
        for t, m in ((self.t, 1), ((4, 4, 4), 0)):              # routed experts, then the shared one (its format differs): both through the same kernels
            ad, cn, w = (self.aA, self.nA, self.wA) if m else (self.shA, self.one, self.shW); G = self.G if m else self.Gs
            S._ke('gu', t)((2, 2, 32), (256,), (a_(ad), a_(cn), a_(w), a_(self.shp), i64(0), a_(self.h), a_(G)), stream=s); S._ke('dn', t)((8, 16), (256,), (a_(ad), a_(cn), a_(w), a_(self.shp), i64(0), a_(G), a_(self.x)), stream=s)
        nrm(self.x, self.no, self.h)
        self.L.zero_(); rw = 4 if n == 1 else 2; k = _kr(n, rw); gr = DV // (8 * rw); a = 120
        k((min(gr, a), 1), (256,), (a_(e.lm_p), a_(e.lm_sp), a_(e.lm_g), a_(self.h), a_(e.z64), i32(2048), a_(self.L), a_(e.z64), i32(DV), a_(e.xr2), a_(e.xr2), i64(0), i64(0), i32(DV), a_(self.rix)), stream=s)
        bfn('row_argmax')((n,), (256,), (a_(self.L), i32(DV), a_(self.hI), a_(self.hC)), stream=s)
    def guess(self, toks, p):
        """toks[r] = token after the one whose final hidden state is e.sH[r], p = position of the first row -> [(guess, probability)]"""
        lx = getattr(self.e, 'lm_idx', None)
        if lx is not self.lang:                                  # output head with or without language filter: where are our rows?
            self.rix.copy_(self.ids if lx is None else torch.searchsorted(lx, self.ids).clamp_max(len(lx) - 1)); self.lang = lx; self.g.clear(); self.cnt.clear(); self.gp = torch.cuda.graph_pool_handle()     # (the old pool dies with its last graph) a filtered-out token lands on a neighbour: a wrong draft, no more
        n = len(toks); st = torch.cuda.current_stream(); self.hT[:n] = self.e.embed[toks].float(); self.hpos[0] = p
        c = self.cnt[n] = self.cnt.get(n, 0) + 1
        if c == 1: self.run(n)
        else:
            if n not in self.g:
                g = torch.cuda.CUDAGraph()
                with nogc(), torch.cuda.stream(self.e.scap):
                    g.capture_begin(pool=self.gp)
                    try: self.run(n)
                    finally: g.capture_end()
                self.g[n] = g
            self.g[n].replay()
        st.synchronize(); return list(zip([self.ids_l[i] for i in self.hI[:n].tolist()], self.hC[:n].tolist()))
if __name__ == '__main__':
    [pack(int(b)) for b in sys.argv[2:]]
