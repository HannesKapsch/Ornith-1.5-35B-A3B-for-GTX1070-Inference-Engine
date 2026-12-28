"""Routed experts (2 / 3 / 4 bit, column-major parts of experts_q.bin) x many rows with four products per __dp4a: like kern_prefill_q.bgemm_q, but x is
rounded to 8 bits (one scale per 32 columns, as in kint.py). One block = 128 output rows x 32 rows of x; a thread owns 4 x 4 results."""
import cupy as cp, numpy as np
from kern import stream, i32
SRC = r'''
#include <cuda_fp16.h>
#define FOR(i, n) _Pragma("unroll") for (int i = 0; i < (n); i++)
#define F(v) (__int_as_float((v) + 0x4B400000) - 12582912.f)          // int (22 bits) -> float without the slow conversion
#define M16(a, b) ((int)(short)(a) * (int)(short)(b))
extern "C" __global__ void eprep(const float* __restrict__ x, int ldx, int T, int G, uint4* Q, float* S, int* O) {   // O = sums of columns 0..15 | 16..31, 16 bits each
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (i >= (long long)T * G) return;
  const int t = i / G, g = i % G; const float* p = x + (size_t)t * ldx + g * 32; float4 v[8]; float a = 1e-20f;
  FOR(j, 8) { v[j] = ((const float4*)p)[j]; a = fmaxf(a, fmaxf(fmaxf(fabsf(v[j].x), fabsf(v[j].y)), fmaxf(fabsf(v[j].z), fabsf(v[j].w)))); }
  const float q = 127.f / a; int s[2] = {0, 0}; unsigned w[8];
  FOR(j, 8) { const int b0 = __float2int_rn(v[j].x * q), b1 = __float2int_rn(v[j].y * q), b2 = __float2int_rn(v[j].z * q), b3 = __float2int_rn(v[j].w * q);
    s[j >> 2] += b0 + b1 + b2 + b3; w[j] = (b0 & 255) | (b1 & 255) << 8 | (b2 & 255) << 16 | (unsigned)(b3 & 255) << 24; }
  const size_t o = (size_t)g * T + t; Q[2 * o] = make_uint4(w[0], w[1], w[2], w[3]); Q[2 * o + 1] = make_uint4(w[4], w[5], w[6], w[7]); S[o] = a / 127.f; O[o] = (s[0] & 0xffff) | (s[1] << 16);
}
#if BITS == 2
#define PERM(q) { const unsigned a = q.x, b = q.y, c = q.z, d = q.w, e = (a & 0x00ff00ffu) | ((b & 0x00ff00ffu) << 8), f = (c & 0x00ff00ffu) | ((d & 0x00ff00ffu) << 8), g_ = ((a >> 8) & 0x00ff00ffu) | (b & 0xff00ff00u), h_ = ((c >> 8) & 0x00ff00ffu) | (d & 0xff00ff00u); \
  q = make_uint4((e & 0xffffu) | (f << 16), (g_ & 0xffffu) | (h_ << 16), (e >> 16) | (f & 0xffff0000u), (g_ >> 16) | (h_ & 0xffff0000u)); }
#elif BITS == 4
#define EV(a, b) ((a & 255u) | ((a >> 8) & 0xff00u) | ((b & 255u) << 16) | ((b & 0xff0000u) << 8))
#define PERM(q) q = make_uint4(EV(q.x, q.y), EV((q.x >> 8), (q.y >> 8)), EV(q.z, q.w), EV((q.z >> 8), (q.w >> 8)));
#else
#define PERM(q)
#endif
extern "C" __global__ void egemm(const long long* __restrict__ wptr, const int* __restrict__ roff, const uint4* __restrict__ Q, const float* __restrict__ Sx, const int* __restrict__ Ox, int T,
    const int* __restrict__ xmap, float* __restrict__ Y, const int* __restrict__ cmap, int ldy, const float* __restrict__ rscale, int N, int G) {
  const int e = blockIdx.z, r0 = roff[e] + blockIdx.y * 32, r1 = roff[e + 1]; if (r0 >= r1) return;
  __shared__ __align__(16) int W[8][128]; __shared__ __align__(16) int X[8][32]; __shared__ __align__(16) float sx[32]; __shared__ __align__(16) int ox[32]; __shared__ __align__(16) int sm[2][128]; __shared__ __align__(16) float dd[128];
#if BITS != 3
  __shared__ __align__(16) float fm[2][128];
#endif
  const int tid = threadIdx.x, n0 = blockIdx.x * 128, wn = n0 + (tid & 127), h = tid >> 7, a = tid & 31, b = tid >> 5;
  const bool wk = wn < N, xk = tid < 64 && r0 + (tid >> 1) < r1, sk = tid < 32 && r0 + tid < r1;
  const int xr = xk ? (xmap ? xmap[r0 + (tid >> 1)] : r0 + (tid >> 1)) : 0, sr = sk ? (xmap ? xmap[r0 + tid] : r0 + tid) : 0;
  const char* P = (const char*)wptr[e]; const size_t K = (size_t)G * 32;
#if BITS == 3
  const uint2* L = (const uint2*)P; const unsigned* Hi = (const unsigned*)(L + K / 32 * N); const unsigned* S = Hi + K / 32 * N; const __half* D = (const __half*)(S + K / 64 * N);
#else
  const uint2* L = (const uint2*)P; const unsigned* S = (const unsigned*)(L + K / 64 * BITS * N); const __half2* D = (const __half2*)(S + K / 64 * N);
#endif
  float acc[4][4]; FOR(i, 4) FOR(j, 4) acc[i][j] = 0.f;
  float d0 = 0.f, d1 = 0.f;
  unsigned s = 0;
  for (int g = 0; g < G; g++) {
    uint2 l = make_uint2(0, 0); unsigned hi = 0; uint4 q = make_uint4(0, 0, 0, 0); float s_ = 0.f; int o_ = 0;
    if (wk) { if (!(g & 7)) {
#if BITS == 3
        d0 = __half2float(D[(size_t)(g >> 3) * N + wn]);
#else
        const float2 d = __half22float2(D[(size_t)(g >> 3) * N + wn]); d0 = d.x; d1 = d.y;
#endif
      }
      if (!(g & 1)) s = S[(size_t)(g >> 1) * N + wn];
#if BITS == 4
      l = L[(size_t)(2 * g + h) * N + wn];
#else
      l = L[(size_t)g * N + wn]; if (h) l.x = l.y;
#if BITS == 3
      hi = Hi[(size_t)g * N + wn] >> (4 * h);
#endif
#endif
    }
    if (xk) { q = Q[2 * ((size_t)g * T + xr) + (tid & 1)]; PERM(q) }
    if (sk) { s_ = Sx[(size_t)g * T + sr]; o_ = Ox[(size_t)g * T + sr]; }
    __syncthreads();
    { const int t = tid & 127; int* w = &W[4 * h][t];
#if BITS == 2
      FOR(j, 4) w[128 * j] = (int)((l.x >> (2 * j)) & 0x03030303u); const unsigned z = s >> (8 * (2 * (g & 1) + h)); sm[h][t] = (int)(z & 15u); fm[h][t] = -d1 * (float)((z >> 4) & 15u); if (!h) dd[t] = d0;
#elif BITS == 3
      FOR(j, 4) w[128 * j] = (int)(((l.x >> (2 * j)) & 0x03030303u) | (((hi >> j) & 0x01010101u) << 2)); sm[h][t] = (int)(s << (24 - 8 * (2 * (g & 1) + h))) >> 24; if (!h) dd[t] = d0;
#else
      w[0] = (int)(l.x & 0x0f0f0f0fu); w[128] = (int)((l.x >> 4) & 0x0f0f0f0fu); w[256] = (int)(l.y & 0x0f0f0f0fu); w[384] = (int)((l.y >> 4) & 0x0f0f0f0fu); const unsigned z = s >> (16 * (g & 1)); if (h) fm[0][t] = -d1 * (float)((z >> 8) & 255u); else dd[t] = d0 * (float)(z & 255u);
#endif
    }
    if (tid < 64) { const int t = tid >> 1, k = 4 * (tid & 1); X[k][t] = q.x; X[k + 1][t] = q.y; X[k + 2][t] = q.z; X[k + 3][t] = q.w; }
    if (tid < 32) { sx[tid] = s_; ox[tid] = o_; }
    __syncthreads();
    const int4 o4 = ((const int4*)ox)[b]; const float4 s4 = ((const float4*)sx)[b]; const int ov[4] = {o4.x, o4.y, o4.z, o4.w}; const float sv[4] = {s4.x, s4.y, s4.z, s4.w}; int V[4][4]; FOR(i, 4) FOR(j, 4) V[i][j] = 0;
#if BITS != 4
    int m0[4], m1[4]; { const int4 u = ((const int4*)sm[0])[a], v = ((const int4*)sm[1])[a]; m0[0] = u.x; m0[1] = u.y; m0[2] = u.z; m0[3] = u.w; m1[0] = v.x; m1[1] = v.y; m1[2] = v.z; m1[3] = v.w; }
#endif
    FOR(hh, 2) { int I[4][4]; FOR(i, 4) FOR(j, 4) I[i][j] =
#if BITS == 3
        -4 * (hh ? ov[j] >> 16 : (int)(short)ov[j]);
#else
        0;
#endif
      FOR(k, 4) { const int4 w = ((const int4*)W[4 * hh + k])[a], x = ((const int4*)X[4 * hh + k])[b];
#define R(i, wi) I[i][0] = __dp4a(wi, x.x, I[i][0]); I[i][1] = __dp4a(wi, x.y, I[i][1]); I[i][2] = __dp4a(wi, x.z, I[i][2]); I[i][3] = __dp4a(wi, x.w, I[i][3]);
        R(0, w.x) R(1, w.y) R(2, w.z) R(3, w.w) }
#if BITS == 4
      FOR(i, 4) FOR(j, 4) V[i][j] += I[i][j];
#else
      FOR(i, 4) FOR(j, 4) V[i][j] += M16(I[i][j], (hh ? m1 : m0)[i]);
#endif
    }
    const float4 dv = ((const float4*)dd)[a]; const float de[4] = {dv.x, dv.y, dv.z, dv.w}; FOR(i, 4) FOR(j, 4) acc[i][j] = fmaf(F(V[i][j]) * sv[j], de[i], acc[i][j]);
#if BITS == 4
    { const float4 u = ((const float4*)fm[0])[a]; const float f[4] = {u.x, u.y, u.z, u.w}; FOR(j, 4) { const float y = sv[j] * (float)((int)(short)ov[j] + (ov[j] >> 16)); FOR(i, 4) acc[i][j] = fmaf(f[i], y, acc[i][j]); } }
#elif BITS == 2
    FOR(hh, 2) { const float4 u = ((const float4*)fm[hh])[a]; const float f[4] = {u.x, u.y, u.z, u.w}; FOR(j, 4) { const float y = sv[j] * F(hh ? ov[j] >> 16 : (int)(short)ov[j]); FOR(i, 4) acc[i][j] = fmaf(f[i], y, acc[i][j]); } }
#endif
  }
  FOR(j, 4) { const int r = r0 + 4 * b + j; if (r < r1) { const float c = rscale ? rscale[r] : 1.f; float* o = Y + (size_t)(cmap ? cmap[r] : r) * ldy;
    FOR(i, 4) { const int n = n0 + 4 * a + i; if (n < N) { if (cmap) atomicAdd(o + n, acc[i][j] * c); else o[n] = acc[i][j] * c; } } } }
}'''
_m = {}
def _get(bits, name):
    if bits not in _m: _m[bits] = cp.RawModule(code=SRC, options=('-std=c++14', f'-DBITS={bits}'))
    return _m[bits].get_function(name)

def bytes_for(T, K): return T * K + T * K // 4 + 1024

def prep(x, ldx, T, K, buf, stream=None):
    b = (buf.data_ptr() + 255) // 256 * 256; G = K // 32; a = (np.int64(b), np.int64(b + T * K), np.int64(b + T * K + 4 * T * G))
    _get(2, 'eprep')(((T * G + 255) // 256,), (256,), (np.int64(x.data_ptr()), np.int32(ldx), np.int32(T), np.int32(G), *a), stream=stream); return (*a, np.int32(T))

def egemm(bits, wptr, roff, X, Y, ldy, N, K, G, maxc, xmap=None, cmap=None, rscale=None):
    """X from prep(). Y[row] = (or, with cmap: Y[cmap[row]] +=) rscale[row] * W[expert of row] x[xmap[row]]"""
    if maxc <= 0: return
    p = lambda t: np.int64(0 if t is None else t.data_ptr())
    _get(int(bits), 'egemm')(((N + 127) // 128, (int(maxc) + 31) // 32, G), (256,), (p(wptr), p(roff), *X, p(xmap), p(Y), p(cmap), np.int32(ldy), p(rscale), np.int32(N), np.int32(K // 32)), stream=stream())
