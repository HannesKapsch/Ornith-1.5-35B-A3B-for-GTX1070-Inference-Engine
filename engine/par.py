"""Independent kernels of one layer in one launch (mixin of engine_q3.OrnithQ). Attributes (env in capitals), 0 = old path:
rt    router and next-layer guess in ONE launch (two blocks), both matrices together, the 8 table look-ups at the same time
fuse  gate, up and shared expert in ONE launch, silu inside the down launch (7 launches -> 2 per MoE part). Needs rt and DMA_MISS
gn    number of experts guessed for the next layer, at most dmapf of them are copied (0 = guess dmapf). Needs rt
lean  CPU: copies of the missing experts first (the places to overwrite are chosen in advance), bookkeeping after the next launch
A step without any launch per layer (GPU polls for the copies) failed under WDDM (docs/what-did-not-work.md)"""
import os
from heapq import nsmallest
import numpy as np
import cupy as cp
import torch
import kern
from kern import rgemv, fn, i32, f32, i64
from pack import OFF

SRC = r'''
#include <cuda_fp16.h>
#define FOR(i, n) _Pragma("unroll") for (int i = 0; i < (n); i++)
#define LL long long
#define INF 3.0e38f
#define SP(l, h, k) ((((l) >> (2 * (k))) & 0x03030303u) | ((((h) >> (k)) & 0x01010101u) << 2))
template<int C> struct T { static const int K = 0; };
// rows r of columns c0..c0+CW of one matrix (formats: kq3.py; 0 = shared expert, uint2 codes [K/16][N] + half scales [K/16][N])
template<int B, int CW> __device__ __forceinline__ float rows(const unsigned char* P, const float* X, const float* sx, int KF, int N, int c0, int r) {
  const size_t KN = (size_t)KF * N; float acc = 0.f;
  if (B == 0) {
    const uint2* W = (const uint2*)P; const __half* S = (const __half*)(P + KN / 2);
    for (int b = 0; b < CW / 32; b++) FOR(e, 2) {
      const size_t o = (size_t)(c0 / 16 + 2 * b + e) * N + r; const uint2 w = W[o]; const float s = __half2float(S[o]); const float* p = X + (2 * b + e) * 16; float f = 0.f;
      FOR(j, 2) { const unsigned v = j ? w.y : w.x; FOR(i, 8) { const unsigned c = v >> (4 * i); const int m = (0xC8643210u >> (4 * (c & 7u))) & 15u; f = fmaf((float)((c & 8u) ? -m : m), p[8 * j + i], f); } }
      acc = fmaf(f, s, acc); }
    return acc;
  }
  if (B == 3) {
    const uint2* W = (const uint2*)P; const unsigned* H = (const unsigned*)(P + KN / 4); const int* S = (const int*)(P + KN / 8 * 3); const __half* Dd = (const __half*)(P + KN / 16 * 7);
    for (int b = 0; b < CW / 256; b++) {
      const float d = __half2float(Dd[(size_t)(c0 / 256 + b) * N + r]); float g = 0.f;
      FOR(e, 4) {
        const size_t o0 = (size_t)(c0 / 32 + b * 8 + 2 * e) * N + r, os = (size_t)(c0 / 64 + b * 4 + e) * N + r;
        uint2 l[2]; unsigned h[2]; l[0] = W[o0]; h[0] = H[o0]; l[1] = W[o0 + N]; h[1] = H[o0 + N]; const int s = S[os];
        FOR(k, 2) FOR(z, 2) {
          const unsigned lw = z ? l[k].y : l[k].x, hw = h[k] >> (4 * z); const float sc = (float)((s << (24 - 8 * (2 * k + z))) >> 24);
          float f = 0.f; const float* p = X + (b * 8 + 2 * e + k) * 32 + z * 16;
          FOR(j, 4) { const unsigned v = SP(lw, hw, j); FOR(i, 4) f = fmaf((float)(int)((v >> (8 * i)) & 255) - 4.f, p[4 * j + i], f); }
          g = fmaf(f, sc, g); }
      }
      acc = fmaf(g, d, acc);
    }
    return acc;
  }
  const uint2* W = (const uint2*)P; const unsigned* S = (const unsigned*)(P + KN / 8 * B); const __half2* Dd = (const __half2*)(P + KN / 8 * B + KN / 16);
  for (int b = 0; b < CW / 256; b++) {
    const float2 d = __half22float2(Dd[(size_t)(c0 / 256 + b) * N + r]); float g = 0.f, h = 0.f;
#pragma unroll 1
    for (int e = 0; e < 4; e++) {
      const size_t c = c0 / 64 + b * 4 + e; const unsigned sm = S[c * N + r]; uint2 w[4];
      FOR(k, B) w[k] = W[(c * B + k) * N + r];
      if (B == 2) { FOR(k, 4) { const unsigned v = (k & 1) ? w[k >> 1].y : w[k >> 1].x; const float* p = X + (b * 4 + e) * 64 + k * 16; float f = 0.f;
          FOR(i, 16) f = fmaf((float)((v >> (2 * i)) & 3u), p[i], f);
          const unsigned z = (sm >> (8 * k)) & 255u; g = fmaf(f, (float)(z & 15u), g); h = fmaf(sx[(b * 4 + e) * 4 + k], (float)(z >> 4), h); } }
      else { FOR(k, 2) { const float* p = X + (b * 4 + e) * 64 + k * 32; float f = 0.f;
          FOR(i, 32) { const uint2 u = w[(2 * k + (i >> 4)) & 3]; const unsigned v = (i & 8) ? u.y : u.x; f = fmaf((float)((v >> (4 * (i & 7))) & 15u), p[i], f); }
          g = fmaf(f, (float)((sm >> (16 * k)) & 255u), g); h = fmaf(sx[(b * 4 + e) * 2 + k], (float)((sm >> (16 * k + 8)) & 255u), h); } }
    }
    acc = fmaf(g, d.x, acc) - h * d.y;
  }
  return acc;
}
template<int B, int CW> __device__ __forceinline__ float mat(const unsigned char* P, float* X, float* sx, int K, int N, int c0, int r) {
  if (B == 2 || B == 4) { const int BL = B == 2 ? 16 : 32;
    for (int i = threadIdx.x; i < CW / BL; i += blockDim.x) { float t = 0.f; for (int j = 0; j < BL; j++) t += X[i * BL + j]; sx[i] = t; } }
  __syncthreads();
  return rows<B, CW>(P, X, sx, K, N, c0, r);
}
// G[p][m][512] += gate / up matrix m times h. blocks (row half, column half, matrix): 0..7 gate, 8..15 up, 16 / 17 shared gate / up (sh)
extern "C" __global__ void gu(const LL* a, const int* cnt, const LL* sh, const float* sg, const float* __restrict__ x, float* __restrict__ G) {
  __shared__ float X[1024], sx[64];
  const int z = blockIdx.z, m = z & 7, p = z >> 3, c0 = blockIdx.y * 1024, r = blockIdx.x * 256 + threadIdx.x;
  if (z < 16 && m >= *cnt) return;
  for (int i = threadIdx.x; i < 1024; i += 256) X[i] = x[c0 + i];
  const unsigned char* P = (const unsigned char*)(z < 16 ? a[p * 8 + m] : sh[m]);
  __syncthreads(); float v;
  if (z >= 16) v = mat<0, 1024>(P, X, sx, 2048, 512, c0, r) * sg[m];
#if BG == BU
  else v = mat<BG, 1024>(P, X, sx, 2048, 512, c0, r);
#else
  else if (p == 0) v = mat<BG, 1024>(P, X, sx, 2048, 512, c0, r);
  else v = mat<BU, 1024>(P, X, sx, 2048, 512, c0, r);
#endif
  atomicAdd(G + (z < 16 ? p * 9 + m : m * 9 + 8) * 512 + r, v);
}
// y += w[m] * down matrix m times silu(gate) * up. blocks (row part, matrix); matrix 8 = shared
extern "C" __global__ void dn(const LL* a, const int* cnt, const LL* sh, const float* sg, const float* w, const float* __restrict__ G, float* __restrict__ y) {
  __shared__ float X[512], sx[32];
  const int m = blockIdx.y, r = blockIdx.x * 256 + threadIdx.x;
  if (m < 8 && m >= *cnt) return;
  for (int i = threadIdx.x; i < 512; i += 256) { const float g = G[m * 512 + i]; X[i] = g / (1.f + __expf(-g)) * G[(9 + m) * 512 + i]; }
  const unsigned char* P = (const unsigned char*)(m < 8 ? a[16 + m] : sh[2]);
  __syncthreads();
  const float v = m < 8 ? mat<BD, 512>(P, X, sx, 512, 2048, 0, r) : mat<0, 512>(P, X, sx, 512, 2048, 0, r) * sg[2];
  atomicAdd(y + r, v * w[m]);
}
'''
SRC_RT = r'''
#define FOR(i, n) _Pragma("unroll") for (int i = 0; i < (n); i++)
#define LL long long
#define INF 3.0e38f
__device__ __forceinline__ float wred(float v, bool mx) { for (int o = 16; o; o >>= 1) { const float t = __shfl_xor_sync(~0u, v, o); v = mx ? fmaxf(v, t) : v + t; } return v; }
__device__ __forceinline__ float bred(float v, float* red, bool mx) {
  v = wred(v, mx); if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v; __syncthreads();
  v = red[0]; FOR(i, 7) v = mx ? fmaxf(v, red[i + 1]) : v + red[i + 1]; __syncthreads(); return v; }
// block 0: router of layer l (as router2q); 1: guess for layer l + 1 (its ng best); 2: G buffers = 0
extern "C" __global__ void rt(const float* __restrict__ L2, const LL* loc, int topk, int ng, float thr, float skipB, LL ou, LL od,
    float* wA, LL* aA, int* nA, LL* routes, LL* routesB, float* wB, LL* guess, float* G, int nz) {
  const int t = threadIdx.x, bl = blockIdx.x;
  if (bl == 2) { for (int i = t; i < nz; i += 256) G[i] = 0.f; return; }
  __shared__ float lg[8], red[8], selw[16]; __shared__ int sel[16], li[8]; __shared__ LL lc[8]; __shared__ float S0; __shared__ int kk;
  const float* Wr = L2 + bl * 257; const int k0 = bl ? ng : topk;
  float p = Wr[t];
  { const float mx = bred(p, red, true); const float ex = __expf(p - mx); p = ex / bred(ex, red, false); }
  for (int j = 0; j < k0; j++) {
    float bv = p; int bi = t;
    for (int o = 16; o; o >>= 1) { const float ov = __shfl_xor_sync(~0u, bv, o); const int oi = __shfl_xor_sync(~0u, bi, o); if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; } }
    if ((t & 31) == 0) { lg[t >> 5] = bv; li[t >> 5] = bi; }
    __syncthreads();
    float b = lg[0]; int q = li[0]; FOR(i, 7) if (lg[i + 1] > b || (lg[i + 1] == b && li[i + 1] < q)) { b = lg[i + 1]; q = li[i + 1]; }
    __syncthreads();
    if (t == 0) { sel[j] = q; selw[j] = b; }
    if (t == q) p = -INF;
  }
  __syncthreads();
  if (bl) { if (t < 16) guess[t] = t < ng ? sel[t] : -1; return; }
  if (t == 0) {
    float s = 0.f; for (int j = 0; j < topk; j++) s += selw[j];
    int k = topk;
    if (thr > 0.f) { float c = 0.f; for (k = 0; k < topk;) { c += selw[k] / s; k++; if (c >= thr) break; } s = 0.f; for (int j = 0; j < k; j++) s += selw[j]; }
    kk = k; S0 = s; }
  __syncthreads();
  if (t < 8) { lc[t] = t < kk ? ((volatile const LL*)loc)[sel[t]] : 0; routes[t] = t < kk ? sel[t] : -1; }
  __syncthreads();
  if (t == 0) {
    float s = S0; unsigned keep = 0xffffu; int a = 0, nb = 0;
    if (skipB != 0.f) { const float th = fabsf(skipB); float s2 = 0.f;
      for (int j = 0; j < kk; j++) { if ((j > 0 || th >= 1.f) && !lc[j] && selw[j] / s < th) keep &= ~(1u << j); else s2 += selw[j]; }
      if (skipB > 0.f) s = s2; }
    for (int j = 0; j < kk; j++) { if (!(keep >> j & 1)) continue; const float wj = selw[j] / s;
      if (lc[j]) { const LL b = lc[j]; aA[a] = b; aA[8 + a] = b + ou; aA[16 + a] = b + od; wA[a++] = wj; }
      else { li[nb] = sel[j]; lg[nb++] = wj; } }
    wA[8] = 1.f / (1.f + __expf(-Wr[256])); *nA = a; kk = nb;
  }
  __syncthreads();
  if (t < 8) { routesB[t] = t < kk ? li[t] : -1; wB[t] = t < kk ? lg[t] : 0.f; }
}
'''
_m = {}


def _get(name, g=0, u=0, d=0):
    k = (g, u, d)
    if k not in _m:
        _m[k] = cp.RawModule(code=SRC, options=('-std=c++14', f'-DBG={g}', f'-DBU={u}', f'-DBD={d}')) if g else cp.RawModule(code=SRC_RT, options=('-std=c++14',))
    return _m[k].get_function(name)


def _shared_cols(b, H, I):
    """shared expert (nvfp4 rows) -> three column-major parts: codes uint2 [K/16][N], fp8 block scales as fp16 [K/16][N]"""
    out = []
    for w, s, N, K in (('gw', 'gs', I, H), ('uw', 'us', I, H), ('dw', 'ds', H, I)):
        W = b[OFF[w]:OFF[w] + N * K // 2].view(N, K // 16, 8).permute(1, 0, 2).contiguous().view(-1)
        S = b[OFF[s]:OFF[s] + N * K // 16].view(torch.float8_e4m3fn).float().view(N, K // 16).T.contiguous().half().view(-1).view(torch.uint8)
        out.append(torch.cat([W, S]))
    return out


class Par:
    def _par_init(self):
        from engine_q3 import DMA_MISS, NOCACHE
        g = os.environ.get; self.rt, self.fuse, self.gn = int(g('RT', 1)), int(g('FUSE', 1)), int(g('GN', 8))
        self.dmapf_m = self.dmapf                              # several agents (multi_q3): as measured there
        self.lean = int(g('LEAN', 0)) if DMA_MISS and not NOCACHE else 0; self.p_vict = [()] * self.L
        self.gn0, self.gauto = self.gn, bool(self.rt and self.gn and self.dmapf and not g('DMAPF')); self._guess()
        self.fuse = int(self.fuse and self.rt and DMA_MISS and not NOCACHE)      # no copy-on-read in the fused kernels
        L, I = self.L, self.I; dev = 'cuda'
        z = lambda *n, dt=torch.int64: torch.zeros(*n, dtype=dt, device=dev)
        self.p_rl, self.p_G = z(2, 257, dt=torch.float32), z(2, 18, I, dt=torch.float32)
        self.p_aA = z(24)
        self.qA_g, self.qA_u, self.qA_d = self.p_aA[:8], self.p_aA[8:16], self.p_aA[16:]      # rt without fuse: the old kernels read the same lists
        P = lambda *t: torch.tensor([x.data_ptr() for x in t], dtype=torch.int64, device=dev)
        self.p_rw = [P(d['rw'], self.layers[min(l + 1, L - 1)]['rw']) if 'rw' in d else torch.stack([d['rw_p'][0], self.layers[min(l + 1, L - 1)]['rw_p'][0]]) for l, d in enumerate(self.layers)]
        self.p_sh = []                                         # (parts, their addresses, scales / 2: the codes hold twice the value)
        for l, d in enumerate(self.layers):
            t = _shared_cols(d['shared'], self.H, I)
            self.p_sh.append((t, P(*t), torch.tensor(self.shared_g2[l] * .5, dtype=torch.float32, device=dev)))

    def _par_ok(self):
        from engine_q3 import DMA_MISS, NOCACHE
        assert self.rt and DMA_MISS and not NOCACHE, 'FUSE needs RT and DMA_MISS (no NOCACHE)'

    def _guess(self):
        """exact: guess 8, copy at most 3 per layer (what the line carries until the router is done). Turbo leaves weak missing experts out anyway: as before"""
        if self.gauto: self.gn, self.dmapf = (0, self.dmapf_m) if self.skip_b else (self.gn0, 3)
        elif not self.rt: self.gn = 0

    def set_quality(self, adaptive=0.0, skip_b=0.0):
        super().set_quality(adaptive, skip_b); self._guess()

    def _state(self):                                          # the kernels ADD to p_G: a warm-up run must not count twice
        return super()._state() + ([self.p_G] if self.fuse else [])

    # ------------------------------------------------------------------ CPU side
    def _miss(self, l, ex, exB):
        """_set_ptrs_B, only what part B waits for"""
        a, wt, cnt = self.qB_np[l]; cnt[0] = len(exB)
        if not exB: return
        lru, soft, vl, base, cs, nd = self.lru[l], self.soft[l], self.vloc_np, l * self.E, self.cstream, 0; _, ou, od = self.pofs[l]; wB = self._wB_np[l]
        for j, e in enumerate(exB):
            if e in lru: b = self.qaddr(l, lru[e]); self.stats['late_hit'] += 1
            elif e in soft: s = lru[e] = soft.pop(e); b = vl[base + e] = self.qaddr(l, s); self.stats['soft_hit'] += 1
            else:
                s = self.qfree[l].pop() if self.qfree[l] else next((lru.pop(v) for v in self.p_vict[l] if v in lru and v not in ex), None) if not soft else None
                if s is None: s = self._take(l, set(ex))
                else: self._gone(l, s)
                b = self.qaddr(l, s); cp.cuda.runtime.memcpyAsync(b, self.host_addr(l, e), self.blob[l], 1, cs.cuda_stream); cs.query(); nd += 1
                lru[e] = s; vl[base + e] = b
            a[0, j], a[1, j], a[2, j], wt[j] = b, b + ou, b + od, wB[j]
        if nd:
            ev = self.mev[l]; ev.record(cs); cs.query(); torch.cuda.current_stream().wait_event(ev); self.stats['ram'] += nd

    # ------------------------------------------------------------------ GPU side
    def _rt(self, l, s):
        ng = min(self.gn or self.dmapf, 16) if self.dmapf and self.prefetch and l + 1 < self.L else 0
        rgemv('bf16', self.p_rw[l], None, None, self.h, self.p_rl, 257, self.H, 2 if ng else 1, xdiv=2, ystride=257, assign=True)
        _, ou, od = self.pofs[l]; a = lambda t: t.data_ptr()
        _get('rt')((3,), (256,), (a(self.p_rl), i64(self.vloc.data_ptr() + 8 * l * self.E), i32(self.K), i32(ng), f32(self.adaptive), f32(self.skip_b), i64(ou), i64(od),
            a(self.qA_w), a(self.p_aA), a(self.qA_n), a(self.routes_host[l]), a(self.routesB[l]), a(self.wB[l]), a(self.pred_host[min(l + 1, self.L)]),
            a(self.p_G), i32(self.p_G.numel())), stream=s)

    def _moe_f(self, l, B, s):
        """fused MoE part: B = 0 experts in VRAM + shared, 1 = missing ones (copied by DMA)"""
        self._par_ok(); a = lambda t: t.data_ptr(); t = self.qt[l]; _, sh, sg = self.p_sh[l]; G = self.p_G[B]
        ad, n, w = (self.qB_dev, self.qB_n, self.qB_w) if B else (self.p_aA, self.qA_n, self.qA_w)
        _get('gu', *t)((2, 2, 16 if B else 18), (256,), (a(ad), a(n), a(sh), a(sg), a(self.h), a(G)), stream=s)
        _get('dn', *t)((8, 8 if B else 9), (256,), (a(ad), a(n), a(sh), a(sg), a(w), a(G), a(self.x)), stream=s)
