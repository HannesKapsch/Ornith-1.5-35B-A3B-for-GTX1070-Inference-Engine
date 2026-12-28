"""Matrix x many rows with the integer matrices of kint.py (prompt reading): the same numbers as the decode kernel (6-bit weights x 8-bit x, one scale
per 32 columns of x, one per 128 columns of a row), four products per __dp4a. One block = 128 output rows x 32 tokens; every thread owns 4 x 4 of them.
int -> float without a conversion instruction (quarter rate on Pascal): the sum starts at 0x4B400000 = 1.5 * 2^23, its bits are then a float."""
import cupy as cp, numpy as np, torch
SRC = r'''
#include <cuda_fp16.h>
#define FOR(i, n) _Pragma("unroll") for (int i = 0; i < (n); i++)
// x rows [T][K] -> bytes [K/32][T][8 words], scale [K/32][T], start value 0x4B400000 - 32 * sum [K/32][T]
extern "C" __global__ void xprep(const float* __restrict__ x, int ldx, int T, int G, uint4* Q, float* S, int* O) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (i >= (long long)T * G) return;
  const int t = i / G, g = i % G; const float* p = x + (size_t)t * ldx + g * 32; float4 v[8]; float a = 1e-20f;
  FOR(j, 8) { v[j] = ((const float4*)p)[j]; a = fmaxf(a, fmaxf(fmaxf(fabsf(v[j].x), fabsf(v[j].y)), fmaxf(fabsf(v[j].z), fabsf(v[j].w)))); }
  const float q = 127.f / a; int s = 0; unsigned w[8];
  FOR(j, 8) { const int b0 = __float2int_rn(v[j].x * q), b1 = __float2int_rn(v[j].y * q), b2 = __float2int_rn(v[j].z * q), b3 = __float2int_rn(v[j].w * q);
    s += b0 + b1 + b2 + b3; w[j] = (b0 & 255) | (b1 & 255) << 8 | (b2 & 255) << 16 | (unsigned)(b3 & 255) << 24; }
  const size_t o = (size_t)g * T + t; Q[2 * o] = make_uint4(w[0], w[1], w[2], w[3]); Q[2 * o + 1] = make_uint4(w[4], w[5], w[6], w[7]); S[o] = a / 127.f; O[o] = 0x4B400000 - 32 * s;
}
// C[t][n] = (ADD: +=) sum_k W[n0 + n][k] x[t][k], n < cnt
extern "C" __global__ void kgemm(const uint2* __restrict__ WL, const unsigned* __restrict__ WH, const __half* __restrict__ WS, int N, int n0, int cnt,
    const uint4* __restrict__ Q, const float* __restrict__ S, const int* __restrict__ O, int T, int G, float* __restrict__ C, int ldc) {
  __shared__ __align__(16) int W[8][128]; __shared__ __align__(16) int X[8][32]; __shared__ __align__(16) float sx[32]; __shared__ __align__(16) int ox[32];
  const int tid = threadIdx.x, r = n0 + blockIdx.x * 128 + (tid & 127), h = tid >> 7, t0 = blockIdx.y * 32, a = tid & 31, b = tid >> 5;   // thread: rows 4a .. 4a+3, tokens 4b .. 4b+3
  const bool rk = r < n0 + cnt; const int xt = t0 + (tid >> 1), xh = tid & 1; const bool xk = tid < 64 && xt < T, sk = tid < 32 && t0 + tid < T;
  float acc[4][4], f[4][4]; FOR(i, 4) FOR(j, 4) acc[i][j] = 0.f;
  uint2 l = make_uint2(0, 0); unsigned hi = 0; uint4 xq = make_uint4(0, 0, 0, 0); float s_ = 0.f; int o_ = 0; float sc[4];
#define LOAD(g) { if (rk) { const size_t o = (size_t)(2 * (g) + h) * N + r; l = WL[o]; hi = WH[o]; } if (xk) xq = Q[2 * ((size_t)(g) * T + xt) + xh]; if (sk) { s_ = S[(size_t)(g) * T + t0 + tid]; o_ = O[(size_t)(g) * T + t0 + tid]; } }
  LOAD(0)
  for (int g = 0; g < G; g++) {
    __syncthreads();
    W[4 * h][tid & 127] = (int)((l.x & 0x0f0f0f0fu) | ((hi & 0x03030303u) << 4)); W[4 * h + 1][tid & 127] = (int)(((l.x >> 4) & 0x0f0f0f0fu) | (((hi >> 2) & 0x03030303u) << 4));
    W[4 * h + 2][tid & 127] = (int)((l.y & 0x0f0f0f0fu) | (((hi >> 4) & 0x03030303u) << 4)); W[4 * h + 3][tid & 127] = (int)(((l.y >> 4) & 0x0f0f0f0fu) | (((hi >> 6) & 0x03030303u) << 4));
    if (tid < 64) { X[4 * xh][tid >> 1] = xq.x; X[4 * xh + 1][tid >> 1] = xq.y; X[4 * xh + 2][tid >> 1] = xq.z; X[4 * xh + 3][tid >> 1] = xq.w; }
    if (tid < 32) { sx[tid] = s_; ox[tid] = o_; }
    __syncthreads();
    if (g + 1 < G) LOAD(g + 1)
    if (!(g & 3)) FOR(i, 4) { const int n = n0 + blockIdx.x * 128 + 4 * a + i; sc[i] = n < n0 + cnt ? __half2float(WS[(size_t)(g >> 2) * N + n]) : 0.f; FOR(j, 4) f[i][j] = 0.f; }
    const int4 o4 = ((const int4*)ox)[b]; const float4 s4 = ((const float4*)sx)[b]; int I[4][4]; FOR(i, 4) { I[i][0] = o4.x; I[i][1] = o4.y; I[i][2] = o4.z; I[i][3] = o4.w; }
    FOR(k, 8) { const int4 w = ((const int4*)W[k])[a], x = ((const int4*)X[k])[b];
#define R(i, wi) I[i][0] = __dp4a(wi, x.x, I[i][0]); I[i][1] = __dp4a(wi, x.y, I[i][1]); I[i][2] = __dp4a(wi, x.z, I[i][2]); I[i][3] = __dp4a(wi, x.w, I[i][3]);
      R(0, w.x) R(1, w.y) R(2, w.z) R(3, w.w) }
    FOR(i, 4) { f[i][0] = fmaf(__int_as_float(I[i][0]) - 12582912.f, s4.x, f[i][0]); f[i][1] = fmaf(__int_as_float(I[i][1]) - 12582912.f, s4.y, f[i][1]);
                f[i][2] = fmaf(__int_as_float(I[i][2]) - 12582912.f, s4.z, f[i][2]); f[i][3] = fmaf(__int_as_float(I[i][3]) - 12582912.f, s4.w, f[i][3]); }
    if ((g & 3) == 3) FOR(i, 4) FOR(j, 4) acc[i][j] = fmaf(f[i][j], sc[i], acc[i][j]);
  }
  FOR(j, 4) { const int t = t0 + 4 * b + j; const int n = blockIdx.x * 128 + 4 * a; if (t < T && n < cnt) { float4* o = (float4*)(C + (size_t)t * ldc + n);
#if ADD
    const float4 q = *o; *o = make_float4(q.x + acc[0][j], q.y + acc[1][j], q.z + acc[2][j], q.w + acc[3][j]);
#else
    *o = make_float4(acc[0][j], acc[1][j], acc[2][j], acc[3][j]);
#endif
  } }
}'''
_m = {}
def _get(name, add=0):
    if add not in _m: _m[add] = cp.RawModule(code=SRC, options=('-std=c++14', f'-DADD={add}'))
    return _m[add].get_function(name)

def bytes_for(T, K): return T * K + 2 * 4 * T * K // 32 + 1024

def prep(x, ldx, T, K, buf, stream=None):
    """x rows -> the integer form in buf (uint8, bytes_for(T, K)); returns the addresses for gemm"""
    b = (buf.data_ptr() + 255) // 256 * 256; G = K // 32; a = (np.int64(b), np.int64(b + T * K), np.int64(b + T * K + 4 * T * G))
    _get('xprep')(((T * G + 255) // 256,), (256,), (np.int64(x.data_ptr()), np.int32(ldx), np.int32(T), np.int32(G), *a), stream=stream); return a

def gemm(m, X, T, C, ldc, n0=0, cnt=None, add=False, stream=None):
    """C[t, :cnt] (+)= rows n0 .. of the 6-bit kint.Mat m times x[t]; X from prep(); cnt and n0 multiples of 4"""
    cnt = m.N - n0 if cnt is None else cnt
    _get('kgemm', int(add))(((cnt + 127) // 128, (T + 31) // 32), (256,), (*m.ptrs(), np.int32(m.N), np.int32(n0), np.int32(cnt), *X, np.int32(T), np.int32(m.K // 32), np.int64(C.data_ptr()), np.int32(ldc)), stream=stream)
