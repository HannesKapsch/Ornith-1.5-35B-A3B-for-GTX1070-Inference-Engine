"""Fused kernels for several conversations at once (mixin of multi_q3.MultiQ), as par.py does for one. MPAR (env, default 1; attribute mp), 0 = old path:
router + next-layer guess of all rows in one launch (both matrices share their loads), gate + up + shared expert of all (agent, expert) pairs in one launch,
silu inside the down launch, conv / recurrence of all rows in one launch each. Needs DMA_MISS (the kernels do not copy on read)."""
import os
import numpy as np, cupy as cp, torch
from kern import fn, rgemv, stream, i32, f32, i64
import spec_pair
dev = 'cuda'; a_ = lambda t: t.data_ptr()
_EXP = r'''
// blocks (row half, column half, matrix): 0..M-1 gate of pair m, M..2M-1 up, 2M / 2M+1 shared gate / up for all NR rows. G[gate / up][GR][512]: pair m in row m, shared expert of row k in row P + k
extern "C" __global__ void gm(const LL* a, int as, const int* cnt, const int* ax, const LL* sh, const float* sg, const float* __restrict__ x, float* __restrict__ G, int M, int P, int GR) {
  __shared__ float X[NR * 1024], sx[64]; const int z = blockIdx.z, p = z >= M, m = p ? z - M : z, c0 = blockIdx.y * 1024, r = blockIdx.x * 256 + threadIdx.x;
  if (z >= 2 * M) { const int q = z - 2 * M; FOR(k, NR) for (int i = threadIdx.x; i < 1024; i += 256) X[k * 1024 + i] = x[k * 2048 + c0 + i];
    __syncthreads(); float v[NR]; rows<0, 1024, NR>((const unsigned char*)sh[q], X, sx, 2048, 512, c0, r, v); FOR(k, NR) atomicAdd(G + (q * GR + P + k) * 512 + r, v[k] * sg[q]); return; }
  if (m >= *cnt) return;
  const float* xr = x + ax[m] * 2048 + c0; for (int i = threadIdx.x; i < 1024; i += 256) X[i] = xr[i];
  const unsigned char* W = (const unsigned char*)a[p * as + m]; __syncthreads(); float v[1];
  { const int B = p ? BU : BG; if (B != 3) { const int BL = B == 2 ? 16 : 32; for (int i = threadIdx.x; i < 1024 / BL; i += 256) { float t = 0.f; for (int j = 0; j < BL; j++) t += X[i * BL + j]; sx[i] = t; } __syncthreads(); } }
#if BG == BU
  rows<BG, 1024, 1>(W, X, sx, 2048, 512, c0, r, v);
#else
  if (p) rows<BU, 1024, 1>(W, X, sx, 2048, 512, c0, r, v); else rows<BG, 1024, 1>(W, X, sx, 2048, 512, c0, r, v);
#endif
  atomicAdd(G + (p * GR + m) * 512 + r, v[0]);
}
// blocks (row part, matrix): pair m -> y[ax[m]], M = shared expert for all rows
extern "C" __global__ void dm(const LL* a, int as, const int* cnt, const int* ax, const LL* sh, const float* sg, const float* w, const float* sw, const float* __restrict__ G, float* __restrict__ y, int M, int P, int GR) {
  __shared__ float X[NR * 512], sx[32]; const int m = blockIdx.y, r = blockIdx.x * 256 + threadIdx.x;
#define ACT(g, u) ((g) / (1.f + __expf(-(g))) * (u))
  if (m == M) { FOR(k, NR) for (int i = threadIdx.x; i < 512; i += 256) { const float* Q = G + (P + k) * 512 + i; X[k * 512 + i] = ACT(Q[0], Q[GR * 512]); }
    __syncthreads(); float v[NR]; rows<0, 512, NR>((const unsigned char*)sh[2], X, sx, 512, 2048, 0, r, v); FOR(k, NR) atomicAdd(y + k * 2048 + r, v[k] * sg[2] * sw[k]); return; }
  if (m >= *cnt) return;
  for (int i = threadIdx.x; i < 512; i += 256) { const float* Q = G + m * 512 + i; X[i] = ACT(Q[0], Q[GR * 512]); }
  const unsigned char* W = (const unsigned char*)a[2 * as + m]; __syncthreads(); float v[1];
#if BD != 3
  { const int BL = BD == 2 ? 16 : 32; for (int i = threadIdx.x; i < 512 / BL; i += 256) { float t = 0.f; for (int j = 0; j < BL; j++) t += X[i * BL + j]; sx[i] = t; } } __syncthreads();
#endif
  rows<BD, 512, 1>(W, X, sx, 512, 2048, 0, r, v); atomicAdd(y + ax[m] * 2048 + r, v[0] * w[m]);
}
'''
_RT = r'''
// two bf16 matrices [257][2048] times NR rows: y[matrix][row][257]. One block = 8 matrix rows, a warp per row
extern "C" __global__ void rm(const LL* wp, const float* __restrict__ x, float* __restrict__ y, int nm) {
  __shared__ float X[NR * 512]; const int n0 = blockIdx.x * 8 + (threadIdx.x >> 5), k = threadIdx.x & 31, m = blockIdx.y; const unsigned* W = (const unsigned*)wp[m] + (size_t)n0 * 1024; float s[NR]; FOR(r, NR) s[r] = 0.f;
  for (int c = 0; c < 2048; c += 512) {
    __syncthreads(); FOR(r, NR) for (int i = threadIdx.x; i < 512; i += 256) X[r * 512 + i] = x[r * 2048 + c + i]; __syncthreads();
    if (n0 < 257) FOR(j, 8) { const int o = j * 32 + k; const unsigned w = W[c / 2 + o]; const float a = __uint_as_float(w << 16), b = __uint_as_float(w & 0xffff0000u); FOR(r, NR) s[r] = fmaf(b, X[r * 512 + 2 * o + 1], fmaf(a, X[r * 512 + 2 * o], s[r])); } }
  if (n0 < 257) FOR(r, NR) { const float v = wsum(s[r]); if (k == 0) y[(m * NR + r) * 257 + n0] = v; }
}
// blocks 0..NR-1: experts of row b (as router_rows); NR..2NR-1: guess for the next layer -> host; then 4 blocks: G = 0
extern "C" __global__ void tm(const float* __restrict__ Wr, int topk, int ng, float thr, int* sel, float* selw, int* guess, float* G, int nz) {
  const int t = threadIdx.x, bl = blockIdx.x; if (bl >= 2 * NR) { for (int i = (bl - 2 * NR) * 256 + t; i < nz; i += 1024) G[i] = 0.f; return; }
  __shared__ float lg[8], red[8], sw[16]; __shared__ int li[8], ss[16]; const bool gs = bl >= NR; const int row = gs ? bl - NR : bl, k0 = gs ? ng : topk; const float* W = Wr + bl * 257; if (!k0) return;
  float p = W[t]; { const float mx = bmax(p, red), ex = __expf(p - mx); p = ex / bsum(ex, red); }
  for (int j = 0; j < k0; j++) {
    float bv = p; int bi = t; for (int o = 16; o; o >>= 1) { const float ov = __shfl_xor_sync(~0u, bv, o); const int oi = __shfl_xor_sync(~0u, bi, o); if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; } }
    if ((t & 31) == 0) { lg[t >> 5] = bv; li[t >> 5] = bi; } __syncthreads();
    float b = lg[0]; int q = li[0]; FOR(i, 7) if (lg[i + 1] > b || (lg[i + 1] == b && li[i + 1] < q)) { b = lg[i + 1]; q = li[i + 1]; } __syncthreads();
    if (t == 0) { ss[j] = q; sw[j] = b; } if (t == q) p = -INF; }
  __syncthreads();
  if (gs) { if (t < ng) guess[row * ng + t] = ss[t]; return; }
  if (t == 0) { float s = 0.f; int k = topk; for (int j = 0; j < topk; j++) s += sw[j];
    if (thr > 0.f) { float c = 0.f; for (k = 0; k < topk;) { c += sw[k] / s; k++; if (c >= thr) break; } s = 0.f; for (int j = 0; j < k; j++) s += sw[j]; }
    for (int j = 0; j < topk; j++) { sel[row * topk + j] = j < k ? ss[j] : -1; selw[row * (topk + 1) + j] = j < k ? sw[j] / s : 0.f; } selw[row * (topk + 1) + topk] = 1.f / (1.f + __expf(-W[256])); }
}
// kern.py dn_prep / dn_recur, blockIdx.y = row; sp / cp = state addresses of the rows, so / co = offset of the layer (floats)
extern "C" __global__ void dpm(const float* __restrict__ qkv, const LL* cp, LL co, const float* __restrict__ cw, const float* __restrict__ ab, const float* __restrict__ A_log, const float* __restrict__ dtb, float* __restrict__ out, float* __restrict__ gb) {
  __shared__ float red[8]; const int R = blockIdx.y, b = blockIdx.x, t = threadIdx.x, c = b * 128 + t; float* st = (float*)cp[R] + co + (size_t)c * 3; const float* w = cw + (size_t)c * 4; const float cur = qkv[R * 8192 + c];
  float o = w[0] * st[0] + w[1] * st[1] + w[2] * st[2] + w[3] * cur; st[0] = st[1]; st[1] = st[2]; st[2] = cur; o = o / (1.f + __expf(-o));
  if (b < 32) { o *= rsqrtf(bsum(o * o, red) + 1e-6f); if (b < 16) o *= 0.08838834764831845f; } out[R * 8192 + c] = o;
  if (b == 0 && t < 32) { ab += R * 64; gb += R * 64; const float a = ab[t] + dtb[t]; gb[t] = -__expf(A_log[t]) * (a > 20.f ? a : log1pf(__expf(a))); gb[32 + t] = 1.f / (1.f + __expf(-ab[32 + t])); }
}
extern "C" __global__ void drm(const float* __restrict__ qkv, const float* __restrict__ gb, const LL* sp, LL so, const float* __restrict__ z, const float* __restrict__ normw, float* __restrict__ out, float eps) {
  __shared__ float qs[128], ks[128], red[8]; const int R = blockIdx.y, h = blockIdx.x, j = threadIdx.x, kh = h >> 1; qkv += R * 8192; gb += R * 64; qs[j] = qkv[kh * 128 + j]; ks[j] = qkv[2048 + kh * 128 + j]; __syncthreads();
  const float d = __expf(gb[h]); float* S = (float*)sp[R] + so + (size_t)h * 16384; float col[128], kv = 0.f; FOR(k, 128) { const float s = S[k * 128 + j] * d; col[k] = s; kv = fmaf(s, ks[k], kv); }
  const float de = (qkv[4096 + h * 128 + j] - kv) * gb[32 + h]; float o = 0.f; FOR(k, 128) { const float s = fmaf(ks[k], de, col[k]); S[k * 128 + j] = s; o = fmaf(s, qs[k], o); }
  const float q = rsqrtf(bsum(o * o, red) / 128.f + eps), zz = z[R * 4096 + h * 128 + j]; out[R * 4096 + h * 128 + j] = o * q * normw[j] * (zz / (1.f + __expf(-zz)));
}
'''
_m = {}


def _k(name, n, t=None):
    if (n, t) not in _m:
        if t: s = spec_pair._gen_rows(); src, o = s[:s.index('// a = first row used')] + _EXP, zip(('BG', 'BU', 'BD'), t)
        else: s = spec_pair.SRC; src, o = s[:s.index('// kern.py dn_prep for NX')] + s[s.index('__device__ __forceinline__ float bmax'):s.index('extern "C" __global__ void top(')] + _RT, ()
        _m[n, t] = cp.RawModule(code=src, options=('-std=c++14', f'-DNR={n}', *(f'-D{a}={b}' for a, b in o)))
    return _m[n, t].get_function(name)


class MPar:
    def _mp_init(self):
        e, B, P = self.e, self.B, self.P; self.mp = int(os.environ.get('MPAR', 1)); z = lambda *n, dt=torch.float32: torch.zeros(*n, dtype=dt, device=dev)
        self.mRL, self.mG = z(2 * B * 257), z(2, 2, P + B, e.I)              # logits [this / next layer][row][257]; G[part A / B][gate / up][pairs | shared]
        self.mA = z(3 * P, dt=torch.int64); self.Ag, self.Au, self.Ad = self.mA[:P], self.mA[P:2 * P], self.mA[2 * P:]
        self.mst = {}

    def _mp_on(self): return bool(self.mp and self.DMA_MISS)

    def _mp_ahead(self, n):
        """(guesses per slot, copies ahead per layer): exact 8 and n + 2, turbo (few missing experts anyway) and the old kernels as measured before: 5 and 8"""
        x = self._mp_on() and not self.e.skip_b
        return self.GUESS or (8 if x else getattr(self.e, 'dmapf_m', self.e.dmapf)), self.AHEAD or (n + 2 if x else 8)

    def _mp_prep(self, act):                                   # state addresses of the active rows (outside of graph recording)
        if act not in self.mst: self.mst[act] = tuple(torch.tensor([a_(self.st[b][k]) for b in act], dtype=torch.int64, device=dev) for k in ('S', 'conv'))

    def _mp_lin(self, l, act, s):
        """conv + recurrence of all rows"""
        e, d, n = self.e, self.e.layers[l], self.n; i = d['idx']
        S, C = self.mst[act]
        _k('dpm', n)((64, n), (128,), (a_(self.QKV), a_(C), i64(i * 8192 * 3), a_(d['conv']), a_(self.AB), a_(d['A_log']), a_(d['dt_bias']), a_(self.QKV2), a_(self.GB)), stream=s)
        _k('drm', n)((32, n), (128,), (a_(self.QKV2), a_(self.GB), a_(S), i64(i * 32 * 16384), a_(self.Z), a_(d['normw']), a_(self.OL), f32(e.eps)), stream=s)

    def _mp_router(self, l, s):
        e, n = self.e, self.n; ng = self.rank if l + 1 < e.L else 0
        _k('rm', n)((33, 2 if ng else 1), (256,), (a_(e.p_rw[l]), a_(self.HN), a_(self.mRL), i32(2)), stream=s)
        _k('tm', n)((2 * n + 4,), (256,), (a_(self.mRL), i32(e.K), i32(ng), f32(e.adaptive), a_(self.ROUT), a_(self.RW), a_(self.hP[min(l + 1, e.L - 1)]), a_(self.mG), i32(self.mG.numel())), stream=s)

    def _mp_moe(self, l, B):
        e, n, P, s = self.e, self.n, self.P, stream(); M, t = 8 * n, tuple(e.qt[l]); _, sh, sg = e.p_sh[l]; G = self.mG[B]
        if B: fn('cpyn')((1,), (128,), (a_(self.sh[l]), a_(self.sd), i32(self.words)), stream=s)
        a, w, ax, c = (a_(self.sd) + 48 * P, a_(self.sg[2]), a_(self.sg[4]), a_(self.sg[5]) + 4) if B else (a_(self.mA), a_(self.Aw), a_(self.Ax), a_(self.An))
        x = (i64(a), i32(P), i64(c), i64(ax), a_(sh), a_(sg)); y = (i32(M), i32(P), i32(P + self.B))
        _k('gm', n, t)((2, 2, 2 * M + (0 if B else 2)), (256,), (*x, a_(self.HN), a_(G), *y), stream=s)
        _k('dm', n, t)((8, M + (0 if B else 1)), (256,), (*x, i64(w), a_(self.Asw), a_(G), a_(self.X), *y), stream=s)
