"""Batched GEMV for speculative verification: every weight row is read ONCE and multiplied with up to NB vectors.

  y[ymoff[m] + yrow[m,b]*ystride + n] += gsc[m] * wts[m,b] * sum_k W_m[n,k] * x[xmoff[m] + xrow[m,b]*xstride + k]

Matrix m = blockIdx.y (pointer arrays as in kern.rgemv), b < NB = vectors of that matrix (xrow < 0: unused).
K is a compile-time multiple of 512: the K loop runs in chunks of 512 (one 16-element group per lane); the x chunk
of all NB vectors is staged in shared memory once per block and shared by its 8 warps (RW rows each).
Formats: 0 nvfp4 (+fp8 group scales), 1 fp8 (per-tensor scale via gsc), 2 fp32, 3 bf16.
"""
import cupy as cp
import torch
from kern import stream, i32

_SRC = r'''
#include <cuda_fp16.h>
__device__ __forceinline__ float fp8_e4m3(unsigned b) {
  unsigned s = (b >> 7) & 1, e = (b >> 3) & 15, m = b & 7;
  float v = e ? __int_as_float(((e + 120) << 23) | (m << 20)) : (float)m * 0.001953125f;
  return s ? -v : v;
}
// x chunk in shared memory: group g (16 floats) of vector b at  b*512 + g*16, the four float4 of a group rotated by
// (g & 3) so that the 8 lanes of a quarter-warp hit different banks (2-way at most)
#ifndef NB
#define NB 1
#define RW 1
#define KK 512
#define FMT 0
#define FULLX 0
#endif
__constant__ float E2M1[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
#if FULLX
#define XST KK          // whole x vectors staged once; the block loops over many row groups
#else
#define XST 512         // x staged per 512-wide K chunk; one row group per block
#endif
#define XS(b, g, c) (xs + (b) * XST + (g) * 16 + ((((c) + (g)) & 3) << 2))

extern "C" __global__ void bgemv(const long long* __restrict__ wptr, const long long* __restrict__ sptr,
    const float* __restrict__ gsc, const float* __restrict__ x, const long long* __restrict__ xmoff, int xstride,
    float* __restrict__ y, const long long* __restrict__ ymoff, int ystride,
    const int* __restrict__ xrow, const int* __restrict__ yrow, const float* __restrict__ wts,
    const int* __restrict__ mcount, int N)
{
  __shared__ __align__(16) float xs[NB * XST];
  __shared__ float lut4[16];
#if FMT == 1
  __shared__ float lut8[256];
  lut8[threadIdx.x] = fp8_e4m3(threadIdx.x);
#endif
  const int m = blockIdx.y;
  if (mcount && m >= *mcount) return;
  if (threadIdx.x < 16) lut4[threadIdx.x] = E2M1[threadIdx.x];
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  int xr[NB];
#pragma unroll
  for (int b = 0; b < NB; b++) xr[b] = xrow[m * NB + b];
  const float* xm = x + xmoff[m];
  const unsigned char* Wb = (const unsigned char*)wptr[m];
#if FMT == 0
  const unsigned char* Sb = (const unsigned char*)sptr[m];
#endif
  const float gs = gsc ? gsc[m] : 1.f;
  float* ym = y + ymoff[m];
  const int ngroups = (N + 8 * RW - 1) / (8 * RW);
#if FULLX
  for (int i = threadIdx.x; i < NB * (KK / 4); i += 256) {
    const int b = i / (KK / 4), q = i % (KK / 4), g = q >> 2, c = q & 3;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if (xr[b] >= 0) v = *(const float4*)(xm + (size_t)xr[b] * xstride + q * 4);
    *(float4*)XS(b, g, c) = v;
  }
  __syncthreads();
  for (int rg = blockIdx.x; rg < ngroups; rg += gridDim.x) {
#else
  { const int rg = blockIdx.x;
#endif
    const int row0 = (rg * 8 + w) * RW;
    float acc[RW][NB];
#pragma unroll
    for (int r = 0; r < RW; r++)
#pragma unroll
      for (int b = 0; b < NB; b++) acc[r][b] = 0.f;
    for (int k0 = 0; k0 < KK; k0 += 512) {
#if !FULLX
      __syncthreads();
      for (int i = threadIdx.x; i < NB * 128; i += 256) {        // NB x 512 floats as float4
        const int b = i >> 7, q = i & 127, g = q >> 2, c = q & 3;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (xr[b] >= 0) v = *(const float4*)(xm + (size_t)xr[b] * xstride + k0 + q * 4);
        *(float4*)XS(b, g, c) = v;
      }
      __syncthreads();
      const int gx = lane;                                         // group index inside the staged chunk
#else
      const int gx = (k0 >> 4) + lane;
#endif
      if (row0 >= N) continue;
      const int kg = (k0 >> 4) + lane;                             // global group index of this lane
      float wv[RW][16];                                            // decode the RW weight rows of this chunk once
#pragma unroll
      for (int r = 0; r < RW; r++) {
        const int n = min(row0 + r, N - 1);
#if FMT == 0
        uint2 q = *((const uint2*)(Wb + (size_t)n * (KK / 2)) + kg);
        const float s = fp8_e4m3(Sb[(size_t)n * (KK / 16) + kg]);
#pragma unroll
        for (int i = 0; i < 8; i++) { wv[r][i] = lut4[(q.x >> (4 * i)) & 15] * s; wv[r][8 + i] = lut4[(q.y >> (4 * i)) & 15] * s; }
#elif FMT == 1
        uint4 q = *((const uint4*)(Wb + (size_t)n * KK) + kg);
        const unsigned u[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
        for (int i = 0; i < 16; i++) wv[r][i] = lut8[(u[i >> 2] >> (8 * (i & 3))) & 255];
#elif FMT == 2
        const float4* p = (const float4*)((const float*)Wb + (size_t)n * KK) + kg * 4;
#pragma unroll
        for (int c = 0; c < 4; c++) { float4 t = p[c]; wv[r][4 * c] = t.x; wv[r][4 * c + 1] = t.y; wv[r][4 * c + 2] = t.z; wv[r][4 * c + 3] = t.w; }
#else
        const uint4* p = (const uint4*)((const unsigned short*)Wb + (size_t)n * KK) + kg * 2;
#pragma unroll
        for (int c = 0; c < 2; c++) {
          uint4 t = p[c]; const unsigned u[4] = {t.x, t.y, t.z, t.w};
#pragma unroll
          for (int i = 0; i < 4; i++) { wv[r][8 * c + 2 * i] = __uint_as_float(u[i] << 16); wv[r][8 * c + 2 * i + 1] = __uint_as_float(u[i] & 0xffff0000u); }
        }
#endif
      }
#pragma unroll
      for (int b = 0; b < NB; b++) {                               // each x group is loaded once and used for RW rows
        float xv[16];
#pragma unroll
        for (int c = 0; c < 4; c++) { float4 t = *(const float4*)XS(b, gx, c); xv[4 * c] = t.x; xv[4 * c + 1] = t.y; xv[4 * c + 2] = t.z; xv[4 * c + 3] = t.w; }
#pragma unroll
        for (int r = 0; r < RW; r++) {
          float a0 = 0.f, a1 = 0.f;
#pragma unroll
          for (int i = 0; i < 16; i += 2) { a0 = fmaf(wv[r][i], xv[i], a0); a1 = fmaf(wv[r][i + 1], xv[i + 1], a1); }
          acc[r][b] += a0 + a1;
        }
      }
    }
    if (row0 < N) {
#pragma unroll
      for (int r = 0; r < RW; r++) {
        const int n = row0 + r;
#pragma unroll
        for (int b = 0; b < NB; b++) {
          float v = acc[r][b];
#pragma unroll
          for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
          if (lane == 0 && n < N && xr[b] >= 0)
            atomicAdd(ym + (size_t)yrow[m * NB + b] * ystride + n, gs * (wts ? wts[m * NB + b] : 1.f) * v);
        }
      }
    }
  }
}

// argmax + max softmax probability per row (rows of length V), one block per row
extern "C" __global__ void row_argmax(const float* __restrict__ lg, int V, long long* __restrict__ idx, float* __restrict__ prob) {
  __shared__ float sv[256]; __shared__ int si[256]; __shared__ float ss[256];
  const float* r = lg + (size_t)blockIdx.x * V;
  float best = -3.4e38f; int bi = 0;
  for (int i = threadIdx.x; i < V; i += 256) { float v = r[i]; if (v > best) { best = v; bi = i; } }
  sv[threadIdx.x] = best; si[threadIdx.x] = bi;
  __syncthreads();
  for (int o = 128; o; o >>= 1) {
    if (threadIdx.x < o) {
      float a = sv[threadIdx.x], b = sv[threadIdx.x + o]; int ia = si[threadIdx.x], ib = si[threadIdx.x + o];
      if (b > a || (b == a && ib < ia)) { sv[threadIdx.x] = b; si[threadIdx.x] = ib; }
    }
    __syncthreads();
  }
  const float mx = sv[0];
  float s = 0.f;
  for (int i = threadIdx.x; i < V; i += 256) s += __expf(r[i] - mx);
  ss[threadIdx.x] = s;
  __syncthreads();
  for (int o = 128; o; o >>= 1) { if (threadIdx.x < o) ss[threadIdx.x] += ss[threadIdx.x + o]; __syncthreads(); }
  if (threadIdx.x == 0) { idx[blockIdx.x] = si[0]; if (prob) prob[blockIdx.x] = 1.f / ss[0]; }
}
'''
_mods = {}
FMT = {'nvfp4': 0, 'fp8': 1, 'f32': 2, 'bf16': 3}


def fn(name, **defs):
    key = tuple(sorted(defs.items()))
    if key not in _mods:
        _mods[key] = cp.RawModule(code=_SRC, options=('-std=c++14',) + tuple(f'-D{k}={v}' for k, v in key))
    return _mods[key].get_function(name)


def nb_of(n):
    """compile-time vector count bucket"""
    for nb in (1, 2, 4, 8, 16):
        if n <= nb:
            return nb
    raise ValueError(n)


def bgemv(fmt, wptr, sptr, gsc, x, xmoff, xstride, y, ymoff, ystride, xrow, yrow, wts, N, K, M, nb, mcount=None):
    """see module doc; xrow/yrow int32 [M, nb], wts float [M, nb] or None, xmoff/ymoff int64 [M] (elements)"""
    assert K % 512 == 0
    p = lambda t: 0 if t is None else t.data_ptr()
    rw = 4 if nb <= 2 else 2
    groups = (N + 8 * rw - 1) // (8 * rw)
    full = int(groups > 120 and nb * K * 4 <= 32768)        # big N: stage x once per block, blocks loop over rows
    gx = min(groups, 15 * 8) if full else groups
    fn('bgemv', FMT=FMT[fmt], KK=K, RW=rw, NB=nb, FULLX=full)((gx, M), (256,),
        (wptr.data_ptr(), p(sptr), p(gsc), x.data_ptr(), xmoff.data_ptr(), i32(xstride), y.data_ptr(), ymoff.data_ptr(),
         i32(ystride), xrow.data_ptr(), yrow.data_ptr(), p(wts), p(mcount), i32(N)), stream=stream())
