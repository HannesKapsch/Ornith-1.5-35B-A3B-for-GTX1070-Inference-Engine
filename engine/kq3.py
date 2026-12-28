"""CUDA decode kernels for column-major Q2/Q3/Q4 expert parts (layout: pack_q.py). Exact fp32 math.
gemv_q: y[m*ystride + n] += wts[m] * sum_k W_m[n,k] * x[m*xstride + k], many matrices per launch through an address array.
One block = (BT rows, one tile of CW columns, one matrix). Plain loads only (no __ldg): slot contents change between tokens."""
import cupy as cp
import kern

SRC = r'''
#include <cuda_fp16.h>
#define KN ((size_t)KF * N)
#if BITS == 2
#define BL 16
#elif BITS == 4
#define BL 32
#endif
#define SP(l, h, k) ((((l) >> (2 * (k))) & 0x03030303u) | ((((h) >> (k)) & 0x01010101u) << 2))
extern "C" __global__ void kq(const long long* wptr, const float* __restrict__ x, int xstride, float* __restrict__ y, int ystride,
    const float* wts, const int* mcount, const long long* wdst, int N, const int* xidx, const int* yidx) {
  const int m = blockIdx.z;
  if (mcount && m >= *mcount) return;
  const int c0 = blockIdx.y * CW, r = blockIdx.x * blockDim.x + threadIdx.x;
  __shared__ float X[CW];
#if IDX
  const int mx = xidx ? xidx[m] : m, my = yidx ? yidx[m] : m;
#else
  const int mx = m, my = m;
#endif
  const float* xm = x + (size_t)mx * xstride + c0;
  for (int i = threadIdx.x; i < CW; i += blockDim.x) X[i] = xm[i];
  __syncthreads();
#if BITS != 3
  __shared__ float sx[CW / BL];
  for (int i = threadIdx.x; i < CW / BL; i += blockDim.x) { float t = 0.f; for (int j = 0; j < BL; j++) t += X[i * BL + j]; sx[i] = t; }
  __syncthreads();
#endif
  if (r >= N) return;
  const unsigned char* P = (const unsigned char*)wptr[m];
#if COR
  unsigned char* Q = (unsigned char*)wdst[m];
#endif
  float acc = 0.f;
#if BITS == 3
  const uint2* W = (const uint2*)P; const unsigned* H = (const unsigned*)(P + KN / 4); const int* S = (const int*)(P + KN / 8 * 3); const __half* Dd = (const __half*)(P + KN / 16 * 7);
#if COR
  uint2* Wq = (uint2*)Q; unsigned* Hq = (unsigned*)(Q + KN / 4); int* Sq = (int*)(Q + KN / 8 * 3); __half* Dq = (__half*)(Q + KN / 16 * 7);
#endif
  for (int b = 0; b < CW / 256; b++) {
    const size_t od = (size_t)(c0 / 256 + b) * N + r; const __half dh = Dd[od]; const float d = __half2float(dh); float g = 0.f;
#if COR
    if (Q) Dq[od] = dh;
#endif
#pragma unroll
    for (int e = 0; e < 4; e++) {
      const size_t o0 = (size_t)(c0 / 32 + b * 8 + 2 * e) * N + r, os = (size_t)(c0 / 64 + b * 4 + e) * N + r;
      uint2 l[2]; unsigned h[2]; l[0] = W[o0]; h[0] = H[o0]; l[1] = W[o0 + N]; h[1] = H[o0 + N]; const int s = S[os];
#if COR
      if (Q) { Wq[o0] = l[0]; Hq[o0] = h[0]; Wq[o0 + N] = l[1]; Hq[o0 + N] = h[1]; Sq[os] = s; }
#endif
#pragma unroll
      for (int k = 0; k < 2; k++)
#pragma unroll
        for (int z = 0; z < 2; z++) {
          const unsigned lw = z ? l[k].y : l[k].x, hw = h[k] >> (4 * z); const float sc = (float)((s << (24 - 8 * (2 * k + z))) >> 24);
          float f = 0.f; const float* p = X + (b * 8 + 2 * e + k) * 32 + z * 16;
#pragma unroll
          for (int j = 0; j < 4; j++) { const unsigned v = SP(lw, hw, j);
#pragma unroll
            for (int i = 0; i < 4; i++) f = fmaf((float)(int)((v >> (8 * i)) & 255) - 4.f, p[4 * j + i], f); }
          g = fmaf(f, sc, g);
        }
    }
    acc = fmaf(g, d, acc);
  }
#else
  const uint2* W = (const uint2*)P; const unsigned* S = (const unsigned*)(P + KN / 8 * BITS); const __half2* Dd = (const __half2*)(P + KN / 8 * BITS + KN / 16);
#if COR
  uint2* Wq = (uint2*)Q; unsigned* Sq = (unsigned*)(Q + KN / 8 * BITS); __half2* Dq = (__half2*)(Q + KN / 8 * BITS + KN / 16);
#endif
  for (int b = 0; b < CW / 256; b++) {
    const size_t od = (size_t)(c0 / 256 + b) * N + r; const __half2 dh = Dd[od]; const float2 d = __half22float2(dh); float g = 0.f, h = 0.f;
#if COR
    if (Q) Dq[od] = dh;
#endif
#pragma unroll 1
    for (int e = 0; e < 4; e++) {
      const size_t c = c0 / 64 + b * 4 + e, os = c * N + r; const unsigned sm = S[os]; uint2 w[BITS];
#pragma unroll
      for (int k = 0; k < BITS; k++) w[k] = W[(c * BITS + k) * N + r];
#if COR
      if (Q) { Sq[os] = sm;
#pragma unroll
        for (int k = 0; k < BITS; k++) Wq[(c * BITS + k) * N + r] = w[k]; }
#endif
#if BITS == 2
#pragma unroll
      for (int k = 0; k < 4; k++) { const unsigned v = (k & 1) ? w[k >> 1].y : w[k >> 1].x; const float* p = X + (b * 4 + e) * 64 + k * 16; float f = 0.f;
#pragma unroll
        for (int i = 0; i < 16; i++) f = fmaf((float)((v >> (2 * i)) & 3u), p[i], f);
        const unsigned z = (sm >> (8 * k)) & 255u; g = fmaf(f, (float)(z & 15u), g); h = fmaf(sx[(b * 4 + e) * 4 + k], (float)(z >> 4), h); }
#else
#pragma unroll
      for (int k = 0; k < 2; k++) { const float* p = X + (b * 4 + e) * 64 + k * 32; float f = 0.f;
#pragma unroll
        for (int i = 0; i < 32; i++) { const uint2 u = w[2 * k + (i >> 4)]; const unsigned v = (i & 8) ? u.y : u.x; f = fmaf((float)((v >> (4 * (i & 7))) & 15u), p[i], f); }
        g = fmaf(f, (float)((sm >> (16 * k)) & 255u), g); h = fmaf(sx[(b * 4 + e) * 2 + k], (float)((sm >> (16 * k + 8)) & 255u), h); }
#endif
    }
    acc = fmaf(g, d.x, acc) - h * d.y;
  }
#endif
  atomicAdd(y + (size_t)my * ystride + r, wts ? acc * wts[m] : acc);
}
'''

BT = 256                                          # threads (rows) per block
_fn = {}


def part_bytes(bits, K, N):
    return K * N // 128 * {2: 42, 3: 57, 4: 74}[bits]


def _get(bits, K, cor, idx):
    key = (bits, K, cor, idx)
    if key not in _fn:
        o = dict(BITS=bits, KF=K, CW=min(K, 1024), COR=cor, IDX=idx)
        _fn[key] = cp.RawModule(code=SRC, options=('-std=c++14', *(f'-D{a}={b}' for a, b in o.items()))).get_function('kq')
    return _fn[key]


def gemv_q(bits, K, N, wptr, x, y, M, xstride=0, ystride=0, wts=None, mcount=None, wdst=None, xidx=None, yidx=None):
    """y[m*ystride + n] += wts[m] * sum_k W_m[n,k] * x[m*xstride + k], m < min(M, mcount). wptr/wdst: int64 part addresses
    (8-byte aligned, VRAM or cupy-pinned host memory). wdst[m] != 0: the whole part is also written there.
    xidx/yidx (int32 [M]): matrix m reads x row xidx[m] and adds to y row yidx[m] instead of row m (several agents per launch)."""
    p = lambda t: 0 if t is None else t.data_ptr()
    _get(bits, K, int(wdst is not None), int(xidx is not None or yidx is not None))(((N + BT - 1) // BT, K // min(K, 1024), M), (BT,),
        (wptr.data_ptr(), x.data_ptr(), cp.int32(xstride), y.data_ptr(), cp.int32(ystride), p(wts), p(mcount), p(wdst), cp.int32(N), p(xidx), p(yidx)),
        stream=kern.stream())
