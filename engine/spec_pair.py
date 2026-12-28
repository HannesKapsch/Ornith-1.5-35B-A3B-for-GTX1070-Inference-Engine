"""Writing with drafts for OrnithQ: the model's own next-token predictor (mtp_layer.py) guesses the token after the next one, both are computed in ONE pass.
API (same calls as OrnithQ; everything from the GPU thread):
  e = make_engine(**kw)         MTP=0 in the environment: a plain OrnithQ, no extra memory. Else SpecQ
  e.set_spec(on, th=0.5)        any time between two steps; off = the old step. th = confidence from which a guess is computed along
  l = e.step(tok, pos)          drop-in: logits after tok (= e.logits, e.h, e.next_tok). If tok is the token guessed before, its row is already there (no pass)
A guess only counts when the caller feeds that very token. So the caller samples from e.logits exactly as before (temperature / top-k / top-p / forced tokens / stop
tokens need nothing special) and the output has the main model's distribution.
Rewind, checkpoint, prefill, MultiQ, kvsnap: they all touch e.S / e.conv_state. These are properties: any access puts the current state back into the plain buffers and
drops the guess and the draft layer's K/V. The first step afterwards is a plain one, then the draft cache refills.
State: linear-attention and conv state exist twice (_S, S1; `sel` = current one, read by the kernels from the card): a pair reads [sel], leaves the state after token 1
in [sel], after token 2 in [1 - sel]. Accept = switch sel, reject = nothing. K/V rows of a rejected token are overwritten by the next one."""
import os, time
import numpy as np, cupy as cp, torch
import engine2, engine_q3, par
from nogc import nogc
from kern import fn, rgemv, stream, i32, f32, i64
from kern_prefill import fn as pfn
from kern_batch import bgemv, fn as bfn
from engine_q3 import OrnithQ
dev = 'cuda'; U = 16                                       # most different experts of a pair
SRC = r'''
#define FOR(i, n) _Pragma("unroll") for (int i = 0; i < (n); i++)
#define LL long long
#define INF 3.0e38f
__device__ __forceinline__ float wsum(float v) { for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o); return v; }
__device__ __forceinline__ float bsum(float v, float* red) { v = wsum(v); if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v; __syncthreads();
  v = 0.f; for (int i = 0; i < (blockDim.x >> 5); i++) v += red[i]; __syncthreads(); return v; }
// kern.py dn_prep for NX tokens; C0 / C1 = the two conv states [8192][3]
extern "C" __global__ void dnp(const float* __restrict__ qkv, float* C0, float* C1, const int* sel, const float* __restrict__ cw, const float* __restrict__ ab,
    const float* __restrict__ A_log, const float* __restrict__ dtb, float* __restrict__ out, float* __restrict__ gb) {
  __shared__ float red[8]; const int b = blockIdx.x, t = threadIdx.x, c = b * 128 + t; float* A = (*sel ? C1 : C0) + (size_t)c * 3; float* B = (*sel ? C0 : C1) + (size_t)c * 3;
  const float* w = cw + (size_t)c * 4; float s[3 + NX]; FOR(i, 3) s[i] = A[i]; FOR(r, NX) s[3 + r] = qkv[r * 8192 + c];
  FOR(i, 3) A[i] = s[1 + i];
#if NX == 2
  FOR(i, 3) B[i] = s[2 + i];
#endif
  FOR(r, NX) { float o = w[0] * s[r] + w[1] * s[r + 1] + w[2] * s[r + 2] + w[3] * s[r + 3]; o = o / (1.f + __expf(-o));
    if (b < 32) { o *= rsqrtf(bsum(o * o, red) + 1e-6f); if (b < 16) o *= 0.08838834764831845f; } out[r * 8192 + c] = o;
    if (b == 0 && t < 32) { const float a = ab[r * 64 + t] + dtb[t]; gb[r * 64 + t] = -__expf(A_log[t]) * (a > 20.f ? a : log1pf(__expf(a))); gb[r * 64 + 32 + t] = 1.f / (1.f + __expf(-ab[r * 64 + 32 + t])); } }
}
// kern.py dn_recur for NX tokens
extern "C" __global__ void dnr(const float* __restrict__ qkv, const float* __restrict__ gb, float* S0, float* S1, const int* sel, const float* __restrict__ z,
    const float* __restrict__ normw, float* __restrict__ out, float eps) {
  __shared__ float qs[NX][128], ks[NX][128], red[8]; const int h = blockIdx.x, j = threadIdx.x, kh = h >> 1; const size_t o0 = (size_t)h * 128 * 128;
  float* A = (*sel ? S1 : S0) + o0; float* B = (*sel ? S0 : S1) + o0;
  FOR(r, NX) { qs[r][j] = qkv[r * 8192 + kh * 128 + j]; ks[r][j] = qkv[r * 8192 + 2048 + kh * 128 + j]; } __syncthreads();
  float col[128], kv = 0.f; { const float d = __expf(gb[h]); FOR(k, 128) { const float s = A[k * 128 + j] * d; col[k] = s; kv = fmaf(s, ks[0][k], kv); } }
  FOR(r, NX) {
    const float delta = (qkv[r * 8192 + 4096 + h * 128 + j] - kv) * gb[r * 64 + 32 + h]; float o = 0.f; kv = 0.f; float* D = r ? B : A;
#if NX == 2
    const float d2 = __expf(gb[64 + h]);
#endif
    FOR(k, 128) { const float s = fmaf(ks[r][k], delta, col[k]); D[k * 128 + j] = s; o = fmaf(s, qs[r][k], o);
#if NX == 2
      if (r == 0) { const float v = s * d2; col[k] = v; kv = fmaf(v, ks[1][k], kv); }
#endif
    }
    const float q = rsqrtf(bsum(o * o, red) / 128.f + eps), zz = z[r * 4096 + h * 128 + j]; out[r * 4096 + h * 128 + j] = o * q * normw[j] * (zz / (1.f + __expf(-zz))); }
}
// blocks 0, 1: the topk experts of both tokens; 2, 3: guess for the next layer -> host; 4: G = 0.   Wr [row][matrix][257]
__device__ __forceinline__ float bmax(float v, float* red) { for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(~0u, v, o)); if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v; __syncthreads();
  v = red[0]; FOR(i, 7) v = fmaxf(v, red[i + 1]); __syncthreads(); return v; }
extern "C" __global__ void top(const float* __restrict__ Wr, int topk, int ng, int* sel, float* selw, float* sw, LL* guess, float* G, int nz) {
  const int t = threadIdx.x, bl = blockIdx.x; if (bl == 4) { for (int i = t; i < nz; i += 256) G[i] = 0.f; return; }
  __shared__ float lg[8], red[8]; __shared__ int li[8]; const int row = bl & 1, m = bl >> 1, k0 = m ? ng : topk; const float* W = Wr + (row * MS + m) * 257;
  float p = W[t]; { const float mx = bmax(p, red), ex = __expf(p - mx); p = ex / bsum(ex, red); }
  for (int j = 0; j < k0; j++) {
    float bv = p; int bi = t; for (int o = 16; o; o >>= 1) { const float ov = __shfl_xor_sync(~0u, bv, o); const int oi = __shfl_xor_sync(~0u, bi, o); if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; } }
    if ((t & 31) == 0) { lg[t >> 5] = bv; li[t >> 5] = bi; } __syncthreads();
    float b = lg[0]; int q = li[0]; FOR(i, 7) if (lg[i + 1] > b || (lg[i + 1] == b && li[i + 1] < q)) { b = lg[i + 1]; q = li[i + 1]; } __syncthreads();
    if (t == 0) { if (m) guess[row * 8 + j] = q; else { sel[row * 8 + j] = q; selw[row * 8 + j] = b; } }
    if (t == q) p = -INF; }
  if (m) { if (t >= ng && t < 8) guess[row * 8 + t] = -1; } else if (t == 0) sw[row] = 1.f / (1.f + __expf(-W[256]));
}
// union of both tokens' experts: list A (in VRAM) stays on the card, list B (missing) goes to the host. wA [2][U + 1], [.][U] = shared expert
extern "C" __global__ void uni(const int* sel, const float* selw, const float* sw, const LL* loc, int nx, float skipB, LL ou, LL od, LL* aA, float* wA, int* nA, int* hR, int* hB, float* hW) {
  __shared__ LL lc[16]; __shared__ int e[16]; __shared__ float w[16]; const int t = threadIdx.x, n = nx * 8;
  if (t < 16) { e[t] = t < n ? sel[t] : -1; lc[t] = t < n ? ((volatile const LL*)loc)[e[t]] : 0; w[t] = t < n ? selw[t] : 0.f; hR[t] = e[t]; } __syncthreads();
  if (t) return; int a = 0, b = 0;
  for (int r = 0; r < nx; r++) { float s = 0.f; FOR(q, 8) s += w[r * 8 + q]; float s2 = 0.f; const float th = fabsf(skipB);
    FOR(q, 8) { const int i = r * 8 + q; if (skipB != 0.f && q > 0 && !lc[i] && w[i] / s < th) w[i] = 0.f; else s2 += w[i]; }
    if (skipB > 0.f) s = s2; FOR(q, 8) w[r * 8 + q] /= s; }
  for (int i = 0; i < n; i++) { float w0 = i < 8 ? w[i] : 0.f, w1 = i < 8 ? 0.f : w[i]; if (e[i] < 0) continue;
    if (i < 8 && nx > 1) for (int j = 8; j < 16; j++) if (e[j] == e[i]) { w1 = w[j]; e[j] = -1; }
    if (w0 == 0.f && w1 == 0.f) continue;
    if (lc[i]) { aA[a] = lc[i]; aA[16 + a] = lc[i] + ou; aA[32 + a] = lc[i] + od; wA[a] = w0; wA[17 + a] = w1; a++; } else { hB[b] = e[i]; hW[b] = w0; hW[16 + b] = w1; b++; } }
  wA[16] = sw[0]; wA[33] = nx > 1 ? sw[1] : 0.f; *nA = a; if (b < 16) hB[b] = -1; __threadfence_system();
}
'''
def _gen_rows():
    """par.py's expert kernels for one or two x vectors that share every load and every decoded weight"""
    s = par.SRC; s = s[:s.index('// rows r of columns')]
    return s + r'''
template<int B, int CW, int NX> __device__ __forceinline__ void rows(const unsigned char* P, const float* X, const float* sx, int KF, int N, int c0, int r, float* acc) {
  const size_t KN = (size_t)KF * N; FOR(m, NX) acc[m] = 0.f;
  if (B == 0) { const uint2* W = (const uint2*)P; const __half* S = (const __half*)(P + KN / 2);
    for (int b = 0; b < CW / 32; b++) FOR(e, 2) {
      const size_t o = (size_t)(c0 / 16 + 2 * b + e) * N + r; const uint2 w = W[o]; const float s = __half2float(S[o]); const float* p = X + (2 * b + e) * 16; float f[NX]; FOR(m, NX) f[m] = 0.f;
      FOR(j, 2) { const unsigned v = j ? w.y : w.x; FOR(i, 8) { const unsigned c = v >> (4 * i); const int a = (0xC8643210u >> (4 * (c & 7u))) & 15u; const float q = (float)((c & 8u) ? -a : a); FOR(m, NX) f[m] = fmaf(q, p[m * CW + 8 * j + i], f[m]); } }
      FOR(m, NX) acc[m] = fmaf(f[m], s, acc[m]); }
    return; }
  if (B == 3) { const uint2* W = (const uint2*)P; const unsigned* H = (const unsigned*)(P + KN / 4); const int* S = (const int*)(P + KN / 8 * 3); const __half* Dd = (const __half*)(P + KN / 16 * 7);
    for (int b = 0; b < CW / 256; b++) { const float d = __half2float(Dd[(size_t)(c0 / 256 + b) * N + r]); float g[NX]; FOR(m, NX) g[m] = 0.f;
      FOR(e, 4) { const size_t o0 = (size_t)(c0 / 32 + b * 8 + 2 * e) * N + r, os = (size_t)(c0 / 64 + b * 4 + e) * N + r;
        uint2 l[2]; unsigned h[2]; l[0] = W[o0]; h[0] = H[o0]; l[1] = W[o0 + N]; h[1] = H[o0 + N]; const int s = S[os];
        FOR(k, 2) FOR(z, 2) { const unsigned lw = z ? l[k].y : l[k].x, hw = h[k] >> (4 * z); const float sc = (float)((s << (24 - 8 * (2 * k + z))) >> 24);
          float f[NX]; FOR(m, NX) f[m] = 0.f; const float* p = X + (b * 8 + 2 * e + k) * 32 + z * 16;
          FOR(j, 4) { const unsigned v = SP(lw, hw, j); FOR(i, 4) { const float q = (float)(int)((v >> (8 * i)) & 255) - 4.f; FOR(m, NX) f[m] = fmaf(q, p[m * CW + 4 * j + i], f[m]); } }
          FOR(m, NX) g[m] = fmaf(f[m], sc, g[m]); } }
      FOR(m, NX) acc[m] = fmaf(g[m], d, acc[m]); }
    return; }
  const uint2* W = (const uint2*)P; const unsigned* S = (const unsigned*)(P + KN / 8 * B); const __half2* Dd = (const __half2*)(P + KN / 8 * B + KN / 16);
  for (int b = 0; b < CW / 256; b++) { const float2 d = __half22float2(Dd[(size_t)(c0 / 256 + b) * N + r]); float g[NX], h[NX]; FOR(m, NX) g[m] = h[m] = 0.f;
#pragma unroll 1
    for (int e = 0; e < 4; e++) { const size_t c = c0 / 64 + b * 4 + e; const unsigned sm = S[c * N + r]; uint2 w[4]; FOR(k, B) w[k] = W[(c * B + k) * N + r];
      if (B == 2) { FOR(k, 4) { const unsigned v = (k & 1) ? w[k >> 1].y : w[k >> 1].x; const float* p = X + (b * 4 + e) * 64 + k * 16; float f[NX]; FOR(m, NX) f[m] = 0.f;
          FOR(i, 16) { const float q = (float)((v >> (2 * i)) & 3u); FOR(m, NX) f[m] = fmaf(q, p[m * CW + i], f[m]); }
          const unsigned z = (sm >> (8 * k)) & 255u; const float a = (float)(z & 15u), n = (float)(z >> 4); FOR(m, NX) { g[m] = fmaf(f[m], a, g[m]); h[m] = fmaf(sx[m * CW / 16 + (b * 4 + e) * 4 + k], n, h[m]); } } }
      else { FOR(k, 2) { const float* p = X + (b * 4 + e) * 64 + k * 32; float f[NX]; FOR(m, NX) f[m] = 0.f;
          FOR(i, 32) { const uint2 u = w[(2 * k + (i >> 4)) & 3]; const unsigned v = (i & 8) ? u.y : u.x; const float q = (float)((v >> (4 * (i & 7))) & 15u); FOR(m, NX) f[m] = fmaf(q, p[m * CW + i], f[m]); }
          const float a = (float)((sm >> (16 * k)) & 255u), n = (float)((sm >> (16 * k + 8)) & 255u); FOR(m, NX) { g[m] = fmaf(f[m], a, g[m]); h[m] = fmaf(sx[m * CW / 32 + (b * 4 + e) * 2 + k], n, h[m]); } } } }
    FOR(m, NX) acc[m] = fmaf(g[m], d.x, acc[m]) - h[m] * d.y; }
}
// a = first row used, two = both rows
template<int B, int CW> __device__ __forceinline__ void mat(const unsigned char* P, float* X, float* sx, int K, int N, int c0, int r, int a, bool two, float* v) {
  if (B == 2 || B == 4) { const int BL = B == 2 ? 16 : 32; for (int i = threadIdx.x; i < 2 * CW / BL; i += blockDim.x) { float t = 0.f; for (int j = 0; j < BL; j++) t += X[i * BL + j]; sx[i] = t; } }
  __syncthreads(); v[0] = v[1] = 0.f;
  if (two) rows<B, CW, 2>(P, X, sx, K, N, c0, r, v); else rows<B, CW, 1>(P, X + a * CW, sx + (B == 2 ? a * CW / 16 : a * CW / 32), K, N, c0, r, v + a);
}
// G[row][p][m][512] += gate / up of the union expert m. blocks (row half, column half, matrix): 0..15 gate, 16..31 up, 32 / 33 shared
extern "C" __global__ void gu(const LL* a, const int* cnt, const float* w, const LL* sh, const float* sg, const float* __restrict__ x, float* __restrict__ G) {
  __shared__ float X[2048], sx[128]; const int z = blockIdx.z, m = z & 15, p = z >> 4, c0 = blockIdx.y * 1024, r = blockIdx.x * 256 + threadIdx.x; if (z < 32 && m >= *cnt) return;
  const int q = z < 32 ? m : 16; const bool u0 = w[q] != 0.f, u1 = w[17 + q] != 0.f;
  for (int i = threadIdx.x; i < 1024; i += 256) { X[i] = u0 ? x[c0 + i] : 0.f; X[1024 + i] = u1 ? x[2048 + c0 + i] : 0.f; }
  const unsigned char* P = (const unsigned char*)(z < 32 ? a[p * 16 + m] : sh[m]); __syncthreads(); float v[2]; const bool two = u0 && u1; const int f = u0 ? 0 : 1;
  if (z >= 32) { mat<0, 1024>(P, X, sx, 2048, 512, c0, r, f, two, v); v[0] *= sg[m]; v[1] *= sg[m]; }
#if BG == BU
  else mat<BG, 1024>(P, X, sx, 2048, 512, c0, r, f, two, v);
#else
  else if (p == 0) mat<BG, 1024>(P, X, sx, 2048, 512, c0, r, f, two, v);
  else mat<BU, 1024>(P, X, sx, 2048, 512, c0, r, f, two, v);
#endif
  const int o = (z < 32 ? p * 17 + m : m * 17 + 16) * 512 + r; if (u0) atomicAdd(G + o, v[0]); if (u1) atomicAdd(G + 34 * 512 + o, v[1]);
}
extern "C" __global__ void dn(const LL* a, const int* cnt, const float* w, const LL* sh, const float* sg, const float* __restrict__ G, float* __restrict__ y) {
  __shared__ float X[1024], sx[64]; const int m = blockIdx.y, r = blockIdx.x * 256 + threadIdx.x; if (m < 16 && m >= *cnt) return;
  const float w0 = w[m], w1 = w[17 + m]; const bool u0 = w0 != 0.f, u1 = w1 != 0.f;
  FOR(k, 2) for (int i = threadIdx.x; i < 512; i += 256) { const float* Q = G + (k * 34 + m) * 512 + i; const float g = Q[0]; X[k * 512 + i] = (k ? u1 : u0) ? g / (1.f + __expf(-g)) * Q[17 * 512] : 0.f; }
  const unsigned char* P = (const unsigned char*)(m < 16 ? a[32 + m] : sh[2]); __syncthreads(); float v[2]; const bool two = u0 && u1; const int f = u0 ? 0 : 1;
  if (m < 16) mat<BD, 512>(P, X, sx, 512, 2048, 0, r, f, two, v); else { mat<0, 512>(P, X, sx, 512, 2048, 0, r, f, two, v); v[0] *= sg[2]; v[1] *= sg[2]; }
  if (u0) atomicAdd(y + r, v[0] * w0); if (u1) atomicAdd(y + 2048 + r, v[1] * w1);
}
'''
_m = {}
def _k(name, nx=1, ms=2):
    k = (nx, ms)
    if k not in _m: _m[k] = cp.RawModule(code=SRC, options=('-std=c++14', f'-DNX={nx}', f'-DMS={ms}'))
    return _m[k].get_function(name)
def _ke(name, t):
    if t not in _m: _m[t] = cp.RawModule(code=_gen_rows(), options=('-std=c++14', *(f'-D{a}={b}' for a, b in zip(('BG', 'BU', 'BD'), t))))
    return _m[t].get_function(name)
a_ = lambda t: t.data_ptr()

class SpecQ(OrnithQ):
    PAHEAD = int(os.environ.get('PAHEAD', 8)); PGUESS = 8        # copies ahead per layer in a pair pass, guesses per token

    def _arena_init(self, free_gb):                         # the arena takes what is left: everything of ours first
        self._spec_alloc(); super()._arena_init(free_gb)

    def _spec_alloc(self):
        z = lambda *n, dt=torch.float32: torch.zeros(*n, dtype=dt, device=dev); H, L = self.H, self.L
        self.S1, self.C1 = torch.zeros_like(self._S), torch.zeros_like(self._conv); self.sel = z(1, dt=torch.int32); self.cur = 0
        self.sX, self.sH = z(2, H), z(2, H); self.sq, self.sq2, self.sz, self.so, self.sqr = z(2, 8192), z(2, 8192), z(2, 4096), z(2, 4096), z(2, 4096)
        self.skv, self.sab, self.sgb = z(2, 1024), z(2, 64), z(2, 64); self.pos2 = z(2, dt=torch.int64); self.sL = z(2, self.V)
        self.s_rl = z(2, 2, 257); self.s_sel, self.s_selw, self.s_sw = z(16, dt=torch.int32), z(16), z(2)
        self.s_aA, self.s_wA, self.s_nA, self.s_G = z(48, dt=torch.int64), z(34), z(2, dt=torch.int32), z(2, 2, 2, 17, self.I)      # G[part A / B][row][gate / up][m]
        P = lambda *t: torch.tensor([x if isinstance(x, int) else x.data_ptr() for x in t], dtype=torch.int64, device=dev)
        self.s_rw = [P(d['rw'], self.layers[min(l + 1, L - 1)]['rw'], d['rw'], self.layers[min(l + 1, L - 1)]['rw']) for l, d in enumerate(self.layers)]
        self.s_ab = [P(d['ab'], d['ab']) if d['kind'] == 'lin' else None for d in self.layers]
        h = lambda *s, dt=torch.int32: torch.zeros(*s, dtype=dt).pin_memory()
        self.s_hR, self.s_hB, self.s_hW, self.s_hP = h(L, 16), h(L, 16), h(L, 32, dt=torch.float32), torch.full((L + 1, 16), -1, dtype=torch.int64).pin_memory()
        self.s_np = [t.numpy() for t in (self.s_hR, self.s_hB, self.s_hW, self.s_hP)]
        self.s_Bh = torch.zeros(L, 66, dtype=torch.int64).pin_memory(); self.s_Bd = z(66, dt=torch.int64); n = self.s_Bh.numpy()          # 48 addresses, 34 weights, count
        self.s_Bn = [(n[l, :48].reshape(3, 16), n[l, 48:65].view(np.float32).reshape(2, 17), n[l, 65:].view(np.int32)) for l in range(L)]
        self.z64, self.xr2 = z(2, dt=torch.int64), torch.tensor([[0, 1]], dtype=torch.int32, device=dev)
        self.sg_, self.sgc, self.scap, self.sgpool, self.s_ev = {}, {}, torch.cuda.Stream(), None, torch.cuda.Event(); self._scfg = None

        self.hA = h(2, dt=torch.int64); self.draft = None
        self.spec, self.spec_th = True, float(os.environ.get('MTPTH', .5)); self.sp_next, self.sp_g, self.sp_rows = -1, None, None
        from mtp_layer import Draft
        self.draft = Draft(self)

    # ------------------------------------------------------------------ GPU side of a pair (n = 2) or single (n = 1) pass
    def _attn_n(self, l, ns, n):
        d, H, s, i = self.layers[l], self.H, stream(), self.layers[l]['idx']; X, h = (self.sX, self.sH) if n == 2 else (self.x, self.h); P2 = n == 2
        nrm = lambda w: pfn('rmsnorm1p_rows')((n,), (256,), (a_(X), a_(w), a_(h), i32(H), f32(self.eps)), stream=s)
        nrm(d['ln1'])
        if d['kind'] == 'lin':
            d['ki_in'].mul(h, self.sq, self.sz, 8192, n, H, 8192, 4096, stream=s)
            rgemv('f32', self.s_ab[l], None, None, h, self.sab, 64, H, n, xstride=H, ystride=64, assign=True)
            _k('dnp', n)((64,), (128,), (a_(self.sq), a_(self._conv[i]), a_(self.C1[i]), a_(self.sel), a_(d['conv']), a_(self.sab), a_(d['A_log']), a_(d['dt_bias']), a_(self.sq2), a_(self.sgb)), stream=s)
            _k('dnr', n)((32,), (128,), (a_(self.sq2), a_(self.sgb), a_(self._S[i]), a_(self.S1[i]), a_(self.sel), a_(self.sz), a_(d['normw']), a_(self.so), f32(self.eps)), stream=s)
        else:
            d['ki_in'].mul(h, self.sq, self.skv, 8192, n, H, 8192, 1024, stream=s); df = dict(KV8=1, WIN=self.WIN, RING=self.RING, **self.kvdefs); kv = self.kvp[i]; kr, vr = a_(self.Kr[i]), a_(self.Vr[i])
            kx = (a_(self.kst[i]),) if engine2.KVB == 4 else ()
            for r in range(n):
                pos = a_(self.pos2) + 8 * r
                fn('attn_prep', **df)((18,), (256,), (a_(self.sq[r]), a_(self.skv[r]), a_(d['qn']), a_(d['kn']), a_(self.cos), a_(self.sin), pos, a_(self.sqr[r]), a_(self.sz[r]), *kv, i32(self.max_ctx), f32(self.eps), kr, vr, a_(self.rp)) + kx, stream=s)
            lc = ns * 64 > 2 * self.WIN; a6 = lc and (engine2.ATTN6 or ns >= engine2.ATTN6_NS)
            for r in range(n):
                pos = a_(self.pos2) + 8 * r; pa = (a_(self.sqr[r]), *kv, pos, a_(self.pm), a_(self.pl), a_(self.pacc), i32(self.max_ctx), i32(self.nsplit), kr, vr)
                if kx and lc: self.k4.run(lambda k: fn(k, SUB=4, **df), ns, pa[0], kv, pos, *pa[6:9], self.max_ctx, kr, vr, a_(self.sz[r]), a_(self.so[r]), *kx, s); continue
                if a6: fn('attn_partial8' if engine2.ATTN8 else 'attn_partial6', SUB=4, **df)((2, (ns + 3) // 4), (256,), pa, stream=s)
                else: fn('attn_partial4' if lc else 'attn_partial', **df)((2, ns), (256,), pa, stream=s)
                fn('attn_combine5' if a6 else 'attn_combine', **df, **(dict(SUB=4) if a6 else {}))((16,), (256,), (pos, a_(self.pm), a_(self.pl), a_(self.pacc), a_(self.sz[r]), a_(self.so[r]), i32(self.nsplit)) + kx, stream=s)
        d['ki_out'].mul(self.so, X, n=n, xs=4096, ys=H, add=True, stream=s)
        nrm(d['ln2'])
        if not P2: self._rt(l, s); return
        ng = self.PGUESS if l + 1 < self.L else 0
        rgemv('bf16', self.s_rw[l], None, None, h, self.s_rl, 257, H, 4, xdiv=2, xstride=H, ystride=257, assign=True)
        _k('top', 2)((5,), (256,), (a_(self.s_rl), i32(self.K), i32(ng), a_(self.s_sel), a_(self.s_selw), a_(self.s_sw), a_(self.s_hP[l + 1]), a_(self.s_G), i32(self.s_G.numel())), stream=s)
        _, ou, od = self.pofs[l]
        _k('uni', 2)((1,), (32,), (a_(self.s_sel), a_(self.s_selw), a_(self.s_sw), i64(a_(self.vloc) + 8 * l * self.E), i32(2), f32(self.skip_b), i64(ou), i64(od), a_(self.s_aA), a_(self.s_wA), a_(self.s_nA),
            a_(self.s_hR[l]), a_(self.s_hB[l]), a_(self.s_hW[l])), stream=s)

    def _moe2(self, l, B):
        s = stream(); t = self.qt[l]; _, sh, sg = self.p_sh[l]; G = self.s_G[B]; ad, n, w = (self.s_Bd, a_(self.s_Bd) + 65 * 8, a_(self.s_Bd) + 48 * 8) if B else (self.s_aA, a_(self.s_nA), a_(self.s_wA))
        if B: fn('cpyn')((1,), (128,), (a_(self.s_Bh[l]), a_(self.s_Bd), i32(66)), stream=s)
        _ke('gu', t)((2, 2, 32 if B else 34), (256,), (a_(ad), i64(n), i64(w), a_(sh), a_(sg), a_(self.sH), a_(G)), stream=s)
        _ke('dn', t)((8, 16 if B else 17), (256,), (a_(ad), i64(n), i64(w), a_(sh), a_(sg), a_(G), a_(self.sX)), stream=s)

    def _seg_n(self, i, ns, part, n):
        if part == 2: self._moe_A(i) if n == 1 else self._moe2(i, 0); return
        if i > 0: self._moe_B(i - 1) if n == 1 else self._moe2(i - 1, 1)
        if i < self.L: self._attn_n(i, ns, n); return
        if n == 1:
            fn('rmsnorm1p')((1,), (256,), (a_(self.x), a_(self.norm), a_(self.h), i32(self.H), f32(self.eps)), stream=stream()); self.head_logits(); self.sL[0].copy_(self.logits); self.sH[0].copy_(self.h); self._amax(1); return
        pfn('rmsnorm1p_rows')((2,), (256,), (a_(self.sX), a_(self.norm), a_(self.sH), i32(self.H), f32(self.eps)), stream=stream()); self._head2(); self._amax(2)

    def _amax(self, n): bfn('row_argmax')((n,), (256,), (a_(self.sL), i32(self.V), a_(self.hA), i64(0)), stream=stream())

    def _head2(self):
        ix = getattr(self, 'lm_idx', None); out, N = (self.sL, self.V) if ix is None else (self.sC, self.lm_n); out.zero_()
        bgemv('nvfp4', self.lm_p, self.lm_sp, self.lm_g, self.sH, self.z64, self.H, out, self.z64, out.shape[1], self.xr2, self.xr2, None, N, self.H, 1, 2)
        if ix is not None: self.sL.fill_(float('-inf')); self.sL[:, ix] = out[:, :ix.numel()]

    def _run_n(self, i, ns, part, n):
        """first pass of a kind: plain launches (compiles), later: recorded graphs (recording does not execute anything, so no state to save)"""
        if self.sgs is None: self._seg_n(i, ns, part, n); return
        g = self.sgs.get((i, part))
        if g is None:
            if self.sgpool is None: self.sgpool = torch.cuda.graph_pool_handle()
            g = torch.cuda.CUDAGraph()
            with nogc(), torch.cuda.stream(self.scap):
                g.capture_begin(pool=self.sgpool)
                try: self._seg_n(i, ns, part, n)
                finally: g.capture_end()
            self.sgs[(i, part)] = g
        g.replay()

    # ------------------------------------------------------------------ CPU side of a pair
    def _resolve2(self, l):
        """as _set_ptrs_B for the union of two tokens: places and copies for the missing experts, list of part B"""
        E, lru, soft, base = self.E, self.lru[l], self.soft[l], l * self.E; hR, hB, hW, _ = self.s_np; ex = dict.fromkeys(e for e in hR[l].tolist() if e >= 0)
        a, wt, cnt = self.s_Bn[l]; _, ou, od = self.pofs[l]; F, nb, nd, st = self.freq[l], 0, 0, self.stats
        for r, e in enumerate(hR[l].tolist()):
            F[e] += self.finc
            if e in lru: lru.move_to_end(e)
        W = hW[l]
        for e in hB[l].tolist():
            if e < 0: break
            if e in lru: src = self.qaddr(l, lru[e]); st['late_hit'] += 1
            elif e in soft: s = lru[e] = soft.pop(e); src = self.vloc_np[base + e] = self.qaddr(l, s); st['soft_hit'] += 1
            else:
                src = self.host_addr(l, e); st['ram'] += 1; s = self._take(l, ex)
                if s is not None:
                    lru[e] = s; d = self.vloc_np[base + e] = self.qaddr(l, s); cp.cuda.runtime.memcpyAsync(d, src, self.blob[l], 1, self.cstream.cuda_stream); src = d; nd += 1
            a[0, nb], a[1, nb], a[2, nb] = src, src + ou, src + od; wt[0, nb], wt[1, nb] = W[nb], W[16 + nb]; nb += 1
        cnt[0] = nb
        if nd: ev = self.mev[l]; ev.record(self.cstream); self.cstream.query(); torch.cuda.current_stream().wait_event(ev)
        st['vram'] += len(ex) - nb; k = self.dmapf - len(soft) - len(self.qfree[l])
        for e in self._drop_order(l, lru, ex)[:k] if k > 0 else (): soft[e] = lru.pop(e); self.vloc_np[base + e] = 0

    @torch.no_grad()
    def pass_(self, toks, pos):
        """one pass over 1 or 2 tokens at pos, pos + 1 -> logits [n, V] (hidden rows: sH). A pair is NOT accepted yet: accept() makes its 2nd token count"""
        n = len(toks); self.ensure_kv(pos + n); self.pos2.copy_(torch.tensor([pos, pos + 1])); (self.sX if n == 2 else self.x).copy_(self.embed[toks if n == 2 else toks[0]].float())
        ns = min(self.nsplit, max(4, 1 << ((pos + n + 63) // 64 - 1).bit_length())); cfg = (self.adaptive, self.skip_b, getattr(self, 'gn', 0), a_(self.lm_p), self.dmapf0, self.PGUESS, a_(self.arena))
        if cfg != self._scfg: torch.cuda.synchronize(); self.sg_.clear(); self.sgc.clear(); self.sgpool = None; self._scfg = cfg; self.sC = None if getattr(self, 'lm_idx', None) is None else torch.zeros(2, self.lm_n, device=dev)
        key = (ns, n); self.sgc[key] = c = self.sgc.get(key, 0) + 1; self.sgs = self.sg_.setdefault(key, {}) if c > 1 else None; st, ev = torch.cuda.current_stream(), self.s_ev
        self.dmapf = self.dmapf0 if n == 1 else self.PAHEAD
        try:
            self._run_n(0, ns, 1, n)
            for i in range(self.L):
                ev.record(st)
                if self.dma_ev[i] is not None: st.wait_event(self.dma_ev[i]); self.dma_ev[i] = None
                self._run_n(i, ns, 2, n); ev.synchronize()
                if n == 1: ex = [e for e in self._routes_np[i].tolist() if e >= 0]; self._set_ptrs_B(i, ex, [e for e in self._routesB_np[i].tolist() if e >= 0])
                else: self._resolve2(i)
                self._run_n(i + 1, ns, 1, n)
                if i + 1 < self.L: g = self._pred_np[i + 1].tolist() if n == 1 else [e for p in zip(*self.s_np[3][i + 1].reshape(2, 8).tolist()) for e in p]; self._dma_ahead(i + 1, list(dict.fromkeys(e for e in g if e >= 0)))
            self._finish_token(None)
        finally: self.dmapf = self.dmapf0
        self.stats['pass%d' % n] += 1
        return self.sL[:n]

    def accept(self): self.cur ^= 1; self.sel.fill_(self.cur)

    # ------------------------------------------------------------------ state: plain buffers for everybody else
    def _settle(self):
        """state back into _S / _conv, guess and draft cache dropped"""
        self.sp_next, self.sp_g, self.sp_rows = -1, None, None
        if getattr(self, 'cur', 0): self._S.copy_(self.S1); self._conv.copy_(self.C1); self.cur = 0; self.sel.fill_(0)
    def _get(k): return property(lambda self: (self._settle(), self.__dict__[k])[1], lambda self, v: self.__dict__.__setitem__(k, v))
    S, conv_state = _get('_S'), _get('_conv'); del _get
    def lend(self, on):
        """MultiQ writes without the predictor: meanwhile the memory of its experts (465 MB) holds experts of the model. LEND=0: never"""
        if on == bool(self.qx) or self.draft is None or os.environ.get('LEND', '1') == '0': return
        self._settle(); self._sync(); ex = self.draft.ex
        if on:
            self.lent_spec, self.spec, self.qx, self.qxb = self.spec, False, ex.numel() // self.SS, ex.data_ptr()
            for q in self.qfree: q[:0] = range(-self.qx, 0)
            return
        for l in range(self.L):
            for d in (self.lru[l], self.soft[l]):
                for e in [e for e, s in d.items() if s < 0]: del d[e]; self.vloc_np[l * self.E + e] = 0
            self.qfree[l][:] = [s for s in self.qfree[l] if s >= 0]
        self.qx = 0; import mtp_layer; ex.copy_(torch.load(mtp_layer.F(mtp_layer.BITS), weights_only=False, mmap=True)['ex']); self._sync(); self.spec = self.lent_spec
    def set_spec(self, on=True, th=None):
        if self.qx: self.lent_spec = bool(on); self.spec_th = self.spec_th if th is None else th; return
        self._settle(); self.spec = bool(on) and self.draft is not None; self.spec_th = self.spec_th if th is None else th
    def set_quality(self, *a, **k): self._settle(); super().set_quality(*a, **k)
    def set_langs(self, *a, **k): self._settle(); self._scfg = None; self.draft.lang = 0; return super().set_langs(*a, **k)      # another output head: record again

    @torch.no_grad()
    def step(self, tok, pos, capture=None):
        if not self.spec or self.adaptive or abs(self.skip_b) >= 1:   # pair kernels: all 8 experts or turbo, nothing else
            self._settle(); return super().step(tok, pos, capture)
        tok = int(tok)
        if pos != self.sp_next: self._settle()
        if self.sp_g is not None and tok == self.sp_g:              # computed along with the last token
            self.accept(); self.stats['draft_ok'] += 1; self.sp_g, self.sp_next, self.sp_rows = None, pos + 1, [tok]; return self._row(1)
        self.sp_g = None; self.ensure_kv(pos + 1); toks = [tok]
        if self.sp_rows is None: self.draft.p0.fill_(pos)            # nothing known about pos - 1: the draft cache starts with this token
        else:
            rows = self.sp_rows + [tok]; g, c = self.draft.guess(rows, pos - len(rows))[-1]
            if c >= self.spec_th and pos + 2 <= min(self.max_ctx, self.kv_chunks * self.CK): toks.append(g)      # a guess never asks for more K/V memory
        self.dmapf0 = self.dmapf; self.pass_(toks, pos); self.sp_next, self.sp_rows = pos + 1, []
        if len(toks) > 1: self.sp_g = g; self.stats['drafts'] += 1
        return self._row(0) if len(toks) > 1 else self._row(0, False)

    def _row(self, r, copy=True):
        if copy: self.logits.copy_(self.sL[r]); self.h.copy_(self.sH[r])
        self.next_tok = getattr(self, 'next_tok', torch.zeros(1, dtype=torch.int64, device=dev)); self.next_tok.fill_(int(self.hA[r])); return self.logits

    def spec_gen(self, tok, pos, n_new, sample=None, stop=()):
        """plain writing loop: tok belongs at pos; yields up to n_new chosen tokens. sample(logits) -> id, None = greedy. The last one is not fed yet (as in every loop over step)"""
        for _ in range(n_new):
            l = self.step(tok, pos); tok = int(self.next_tok if sample is None else sample(l)); pos += 1; yield tok
            if tok in stop: return

def make_engine(**kw): return OrnithQ(**kw) if os.environ.get('MTP', '1') == '0' else SpecQ(**kw)
