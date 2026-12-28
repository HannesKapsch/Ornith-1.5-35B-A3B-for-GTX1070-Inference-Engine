"""Fixed matrices (attention / DeltaNet projections) as 6-bit (or 8-bit) INTEGERS, multiplied with x rounded to 8 bits: four products per __dp4a.
Layout, column-major in groups of 16 columns: low 4 bits uint2 [K/16][N], high 2 bits uint [K/16][N] (8 bit: uint4 [K/16][N]), half scale
[K/128][N]. Stored value = w + 32 (8 bit: signed). x gets one scale per 32 columns inside every block. Several x (NX) share every load.
Measured on a GTX 1070 (2.7 bytes less per 8 weights): Q,K,V 92.7 -> 63.8 us, PPL -1.8 +-1.0 % (no measurable loss), 4 bits: +7 % (rejected)."""
import cupy as cp, numpy as np, torch
XB, WG = 32, 128
SRC = r'''
#include <cuda_fp16.h>
#define OFFS (BITS == 8 ? 0 : 32)
#define XB 32
#define WG 128
#define FOR(i, n) _Pragma("unroll") for (int i = 0; i < (n); i++)
// y rows r < NS go to y[m * ys + r], the others to y2[m * ys2 + r - NS]
extern "C" __global__ void kint(const unsigned char* W, const unsigned char* H, const __half* S, const float* __restrict__ x, int xs,
    float* y, int ys, float* y2, int ys2, int NS, int N) {
  __shared__ int X[NX][CW / 4]; __shared__ float sx[NX][CW / XB]; __shared__ int ox[NX][CW / XB];
  const int c0 = blockIdx.y * CW, t = threadIdx.x, r = blockIdx.x * blockDim.x + t;
  for (int u = t; u < NX * CW / XB; u += blockDim.x) {
    const int m = u / (CW / XB), i = u % (CW / XB); const float* p = x + (size_t)m * xs + c0 + i * XB;
    float a = 1e-20f; for (int j = 0; j < XB; j++) a = fmaxf(a, fabsf(p[j]));
    const float q = 127.f / a; int s = 0; sx[m][i] = a / 127.f;
    for (int j = 0; j < XB; j += 4) { unsigned v = 0; for (int k = 0; k < 4; k++) { const int b = __float2int_rn(p[j + k] * q); s += b; v |= (unsigned)(b & 255) << (8 * k); } X[m][(i * XB + j) / 4] = (int)v; }
    ox[m][i] = s * OFFS;
  }
  __syncthreads();
  if (r >= N) return;
  float acc[NX]; FOR(m, NX) acc[m] = 0.f;
  for (int g = 0; g < CW / WG; g++) {
    float f[NX]; FOR(m, NX) f[m] = 0.f;
    const float sc = __half2float(S[(size_t)(c0 / WG + g) * N + r]);
    FOR(b, WG / XB) {
      int I[NX]; FOR(m, NX) I[m] = 0;
      const int j0 = (g * WG + b * XB) / 16;
#if BITS == 8
      uint4 l[2]; FOR(j, 2) l[j] = ((const uint4*)W)[(size_t)(c0 / 16 + j0 + j) * N + r];
      FOR(j, 2) FOR(m, NX) { const int* p = X[m] + (j0 + j) * 4;
        I[m] = __dp4a((int)l[j].x, p[0], I[m]); I[m] = __dp4a((int)l[j].y, p[1], I[m]); I[m] = __dp4a((int)l[j].z, p[2], I[m]); I[m] = __dp4a((int)l[j].w, p[3], I[m]); }
#else
      uint2 l[2]; unsigned h[2];
      FOR(j, 2) { const size_t o = (size_t)(c0 / 16 + j0 + j) * N + r; l[j] = ((const uint2*)W)[o]; h[j] = ((const unsigned*)H)[o]; }
      FOR(j, 2) FOR(k, 4) {
        const unsigned lw = ((k < 2 ? l[j].x : l[j].y) >> (4 * (k & 1))) & 0x0f0f0f0fu; const int w = (int)(lw | (((h[j] >> (2 * k)) & 0x03030303u) << 4));
        FOR(m, NX) I[m] = __dp4a(w, X[m][(j0 + j) * 4 + k], I[m]); }
#endif
      const int q = g * (WG / XB) + b; FOR(m, NX) f[m] = fmaf((float)(I[m] - ox[m][q]), sx[m][q], f[m]);
    }
    FOR(m, NX) acc[m] = fmaf(f[m], sc, acc[m]);
  }
  FOR(m, NX) { float* o = r < NS ? y + (size_t)m * ys + r : y2 + (size_t)m * ys2 + r - NS;
#if ADD
    atomicAdd(o, acc[m]);
#else
    *o = acc[m];
#endif
  }
}
// x -> the values the decode kernel computes with (8 bits, one scale per 32), in place: reading a prompt = stepping through it
extern "C" __global__ void kround(float* x, long long n) {
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n / XB; i += (long long)gridDim.x * blockDim.x) {
    float* p = x + i * XB; float a = 1e-20f; for (int j = 0; j < XB; j++) a = fmaxf(a, fabsf(p[j]));
    const float q = 127.f / a, s = a / 127.f; for (int j = 0; j < XB; j++) p[j] = (float)__float2int_rn(p[j] * q) * s; }
}
// rows as bf16 [N][K] for the prompt reading (bgemm)
extern "C" __global__ void kunpack(const unsigned char* W, const unsigned char* H, const __half* S, unsigned short* D, int N, int K) {
  const int r = blockIdx.x * 16 + threadIdx.x / 16, k = threadIdx.x % 16; if (r >= N) return;
  for (int g = 0; g < K / 16; g++) { const size_t o = (size_t)g * N + r; int v;
#if BITS == 8
    const uint4 l = ((const uint4*)W)[o]; const unsigned w = k < 8 ? (k < 4 ? l.x : l.y) : (k < 12 ? l.z : l.w); v = (int)(signed char)(w >> (8 * (k & 3)));
#else
    const uint2 l = ((const uint2*)W)[o]; const int kk = k >> 2, b = 8 * (k & 3);
    v = (int)((((kk < 2 ? l.x : l.y) >> (4 * (kk & 1) + b)) & 15u) | (((((const unsigned*)H)[o] >> (2 * kk + b)) & 3u) << 4)) - 32;
#endif
    const unsigned u = __float_as_uint((float)v * __half2float(S[(size_t)(g / 8) * N + r])); D[(size_t)r * K + g * 16 + k] = (unsigned short)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16); }
}'''
_c = {}
def _get(name, bits, CW=2048, NX=1, ADD=0):
    k = (bits, CW, NX, ADD)
    if k not in _c: _c[k] = cp.RawModule(code=SRC, options=('-std=c++14', *(f'-D{a}={b}' for a, b in zip(('BITS', 'CW', 'NX', 'ADD'), k))))
    return _c[k].get_function(name)

def round_x(x, n, stream=None):
    _get('kround', 6)((min(480, (n // XB + 127) // 128),), (128,), (np.int64(x.data_ptr()), np.int64(n)), stream=stream)

def _quant(W, bits):
    """fp32 [N, K] on the GPU -> (ints, scales [N, K/WG]); the scale of every group is searched for the least square error"""
    N, K = W.shape; G = W.view(N, K // WG, WG); lo, hi = (-127, 127) if bits == 8 else (-32, 31)
    m = G.abs().amax(-1, keepdim=True).clamp_min(1e-20); best = torch.full_like(m, 1e30); S = m / hi
    for f in (1.0, .95, .9, .85, .8, .74, .68, .62):
        s = m / hi * f; e = (G - (G / s).round().clamp(lo, hi) * s).square().sum(-1, keepdim=True); k = e < best; best = torch.where(k, e, best); S = torch.where(k, s, S)
    S = S.half().float().clamp_min(1e-7); return (G / S).round().clamp(lo, hi).view(N, K).to(torch.int32), S.view(N, K // WG)

class Mat:
    def __init__(self, D, bits=6):
        self.N, self.K = D.shape; self.bits = bits; N, K = D.shape; Wn = []; Hn = []; Sn = []
        sh = torch.tensor([0, 8, 16, 24], device=D.device); w4 = lambda v: (v.long() << sh).sum(-1); u32 = lambda v: torch.where(v > 0x7fffffff, v - (1 << 32), v).to(torch.int32)
        for r in range(0, N, 2048):                              # in pieces: little VRAM
            Q, S = _quant(D[r:r + 2048], bits); q = (Q + (0 if bits == 8 else 32)).view(-1, K // 16, 4, 4); Sn.append(S.half().T)
            if bits == 8: Wn.append(u32(w4(q & 255)).permute(1, 0, 2)); continue
            l, h = w4(q & 15), w4(q >> 4)
            Wn.append(u32(torch.stack([l[..., 0] | l[..., 1] << 4, l[..., 2] | l[..., 3] << 4], -1)).permute(1, 0, 2)); Hn.append(u32(h[..., 0] | h[..., 1] << 2 | h[..., 2] << 4 | h[..., 3] << 6).T)
        cat = lambda v: torch.cat(v, 1).cpu();                   # to the card later (to_gpu): otherwise the pieces fragment the VRAM
        self.W, self.S, self.H = cat(Wn), cat(Sn), cat(Hn) if Hn else None
    def to_gpu(self):
        self.W, self.S, self.H = (None if v is None else v.cuda() for v in (self.W, self.S, self.H)); return self
    def ptrs(self): return np.int64(self.W.data_ptr()), np.int64(self.H.data_ptr() if self.H is not None else 0), np.int64(self.S.data_ptr())
    def mul(self, x, y, y2=None, NS=None, n=1, xs=0, ys=0, ys2=0, add=False, stream=None):
        """y = W x for n rows of x (add: y += W x); rows >= NS go to y2"""
        CW = 1024 if add else self.K                             # parts of a row are added up with atomics
        _get('kint', self.bits, CW, n, int(add))(((self.N + 127) // 128, self.K // CW), (128,), (*self.ptrs(), np.int64(x.data_ptr()), np.int32(xs), np.int64(y.data_ptr()), np.int32(ys),
            np.int64(0 if y2 is None else y2.data_ptr()), np.int32(ys2), np.int32(self.N if NS is None else NS), np.int32(self.N)), stream=stream)
    def unpack(self, D, stream=None):
        _get('kunpack', self.bits)(((self.N + 15) // 16,), (256,), (*self.ptrs(), np.int64(D.data_ptr()), np.int32(self.N), np.int32(self.K)), stream=stream)
