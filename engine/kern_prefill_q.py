"""Grouped GEMM for the prefill with GGUF-style Q2/Q3/Q4 experts (layout: pack_q.py). Same semantics as kern_prefill.bgemm:
for group g, rows r in [roff[g], roff[g+1]):  Y[cmap? cmap[r] : r][n] (op)= rscale[r] * sum_k X[xmap? xmap[r] : r][k] * W_g[n][k]
acc 0: store, 1: add, 2: atomicAdd. Tile = 64 rows x 128 outputs; 16 weights per output are unpacked to fp32 in shared memory at a time."""
import cupy as cp
from kern import stream, i32

_SRC = r'''
#include <cuda_fp16.h>
#define BM 64
#define BN 128
#define BK 16
extern "C" __global__ void bgemm_q(const long long* __restrict__ wptr, const int* __restrict__ roff,
    const float* __restrict__ X, const int* __restrict__ xmap, int ldx,
    float* __restrict__ Y, const int* __restrict__ cmap, int ldy, const float* __restrict__ rscale, int N, int K, int acc_mode)
{
  const int g = blockIdx.z;
  const int r0 = roff[g] + blockIdx.y * BM, r1 = roff[g + 1];
  if (r0 >= r1) return;
  const int n0 = blockIdx.x * BN;
  __shared__ __align__(16) float Xs[BK][BM];
  __shared__ __align__(16) float Ws[BK][BN];
  const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
  // part = W | S | D, every field column-major: [column][output row n]
  const char* P = (const char*)wptr[g];
#if BITS == 3
  const uint2* Lo = (const uint2*)P;
  const unsigned* Hi = (const unsigned*)(Lo + (size_t)(K / 32) * N);
  const unsigned* S = Hi + (size_t)(K / 32) * N;
  const __half* D = (const __half*)(S + (size_t)(K / 64) * N);
#else
  const uint2* W = (const uint2*)P;
  const unsigned* S = (const unsigned*)(W + (size_t)(K / 64) * BITS * N);
  const __half2* D = (const __half2*)(S + (size_t)(K / 64) * N);
#endif
  // X loader: row = tid / 4, k quad = tid % 4
  const int xr_l = tid >> 2, xk_l = (tid & 3) * 4, xr = r0 + xr_l;
  const float* xrow = (xr < r1) ? X + (size_t)(xmap ? xmap[xr] : xr) * ldx : 0;
  // W loader: thread < 128 unpacks 16 weights of one output row
  const int wn = n0 + (tid & 127);
  float d = 0.f, dm = 0.f; unsigned s = 0;
  float acc[4][8];
#pragma unroll
  for (int i = 0; i < 4; i++)
#pragma unroll
    for (int j = 0; j < 8; j++) acc[i][j] = 0.f;
  for (int k0 = 0; k0 < K; k0 += BK) {
    {
      const float4 v = xrow ? *(const float4*)(xrow + k0 + xk_l) : make_float4(0.f, 0.f, 0.f, 0.f);
      Xs[xk_l][xr_l] = v.x; Xs[xk_l + 1][xr_l] = v.y; Xs[xk_l + 2][xr_l] = v.z; Xs[xk_l + 3][xr_l] = v.w;
    }
    if (tid < 128) {
      if (wn < N) {
        const int b = (k0 >> 4) & 3;                       // 16-weight block inside its 64 weights
        if (!(k0 & 63)) s = S[(size_t)(k0 >> 6) * N + wn];
#if BITS == 3
        if (!(k0 & 255)) d = __half2float(D[(size_t)(k0 >> 8) * N + wn]);
        const size_t o = (size_t)(k0 >> 5) * N + wn;
        const uint2 lo = Lo[o];
        const unsigned lw = (b & 1) ? lo.y : lo.x, hw = Hi[o] >> (4 * (b & 1));
        const float a = d * (float)((int)(s << (24 - 8 * b)) >> 24);
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
          for (int i = 0; i < 4; i++)
            Ws[4 * j + i][tid] = a * (float)((int)(((lw >> (8 * i + 2 * j)) & 3u) | (((hw >> (8 * i + j)) & 1u) << 2)) - 4);
#else
        if (!(k0 & 255)) { const float2 t = __half22float2(D[(size_t)(k0 >> 8) * N + wn]); d = t.x; dm = t.y; }
#if BITS == 2
        const uint2 q = W[(size_t)(k0 >> 5) * N + wn];
        const unsigned w = (b & 1) ? q.y : q.x, z = (s >> (8 * b)) & 255u;
        const float a = d * (float)(z & 15u), m = -dm * (float)(z >> 4);
#pragma unroll
        for (int i = 0; i < 16; i++) Ws[i][tid] = fmaf(a, (float)((w >> (2 * i)) & 3u), m);
#else
        const uint2 q = W[(size_t)(k0 >> 4) * N + wn];
        const unsigned z = s >> (16 * (b >> 1));
        const float a = d * (float)(z & 255u), m = -dm * (float)((z >> 8) & 255u);
#pragma unroll
        for (int i = 0; i < 8; i++) {
          Ws[i][tid] = fmaf(a, (float)((q.x >> (4 * i)) & 15u), m);
          Ws[8 + i][tid] = fmaf(a, (float)((q.y >> (4 * i)) & 15u), m);
        }
#endif
#endif
      } else {
#pragma unroll
        for (int i = 0; i < 16; i++) Ws[i][tid] = 0.f;
      }
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < BK; kk++) {
      const float4 a = *(const float4*)&Xs[kk][ty * 4];
      const float4 b0 = *(const float4*)&Ws[kk][tx * 4];
      const float4 b1 = *(const float4*)&Ws[kk][64 + tx * 4];
      const float av[4] = {a.x, a.y, a.z, a.w};
      const float bv[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
      for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 8; j++) acc[i][j] = fmaf(av[i], bv[j], acc[i][j]);
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const int r = r0 + ty * 4 + i;
    if (r >= r1) continue;
    const float sc = rscale ? rscale[r] : 1.f;
    const size_t cr = (size_t)(cmap ? cmap[r] : r) * ldy;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const int n = n0 + (j < 4 ? tx * 4 + j : 64 + tx * 4 + j - 4);
      if (n >= N) continue;
      const float v = acc[i][j] * sc;
      if (acc_mode == 2) atomicAdd(Y + cr + n, v);
      else if (acc_mode == 1) Y[cr + n] += v;
      else Y[cr + n] = v;
    }
  }
}
'''
_mods = {}


def part_bytes(bits, N, K):
    """bytes of one packed matrix: 256 weights per output row take 84 / 114 / 148 bytes"""
    return N * (K // 256) * {2: 84, 3: 114, 4: 148}[bits]


def part_offsets(types):
    """byte offsets of (gate, up, down) inside an expert blob, and the blob size"""
    g, u, d = types
    a = part_bytes(g, 512, 2048)
    b = a + part_bytes(u, 512, 2048)
    return (0, a, b), b + part_bytes(d, 2048, 512)


def bgemm_q(bits, wptr, roff, X, ldx, Y, ldy, N, K, G, maxc, xmap=None, cmap=None, rscale=None, acc=0):
    """wptr: int64 tensor, G byte addresses of the matrix part. K must be a multiple of 256, ldx of 4."""
    if maxc <= 0:
        return
    bits = int(bits)
    if bits not in _mods:
        assert bits in (2, 3, 4)
        _mods[bits] = cp.RawModule(code=_SRC, options=('-std=c++14', f'-DBITS={bits}')).get_function('bgemm_q')
    p = lambda t: 0 if t is None else t.data_ptr()
    _mods[bits](((N + 127) // 128, (int(maxc) + 63) // 64, G), (256,),
                (wptr.data_ptr(), roff.data_ptr(), X.data_ptr(), p(xmap), i32(ldx),
                 Y.data_ptr(), p(cmap), i32(ldy), p(rscale), i32(N), i32(K), i32(acc)), stream=stream())
