"""KV cache with 4 bits per value (KVB=4): half the bytes of the int8 cache (5,440 instead of 10,880 per token).
COMMON / LONG: source put into kern.py and kern_prefill.py. The rest: statistics and the same rounding in torch (conversion of int8 caches)."""
import os
import numpy as np
import torch

KVB = int(os.environ.get('KVB', '8'))                     # bits of the KV cache: 8 = as before, 4 = this file
TAUR = float(os.environ.get('KV_TAUR', '2e-5'))     # the same for reading prompts (per head); raised per layer if the lists get too long
TAU = float(os.environ.get('KV_TAU', '1e-4'))             # long contexts: V rows with a softmax weight below TAU in all 8 heads are not read
STAT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'kv4_stat.npz')      # mean, std of V: [layer, kv head, 2, 256]
KVV = int(os.environ.get('KVV', '0'))                     # 1: V (4 bit) lives in pinned RAM, only K on the card (needs KVB=4): 2,720 bytes of VRAM per token
PFA_ON = os.environ.get('PFA', '1') == '1'                 # reading: K-only scan + V of the listed keys (0: attn_prefill12 reads every V row)
PFA_MB = int(os.environ.get('PFA_MB', '128'))              # .. VRAM for the lists
KVV_POOL = int(os.environ.get('KVV_POOL', '376832'))      # tokens of all conversations together that the RAM for V is allocated for (2,720 bytes each)
assert KVB in (4, 8), 'KVB must be 4 or 8'
assert KVB == 4 or not KVV, 'KVV=1 needs KVB=4'

COMMON = r'''
#ifndef KV4
#define KV4 0
#endif
// KV4 = 1 (KVB=4): rows of 256 nibbles (value + 8, dim 0 in the lowest one) + 4 fp16 scales, in a rotated space:
// K' = H k, V' = H ((v - mean) / std), H = orthonormal Hadamard matrix over 32 dims (one warp), mean / std static per dimension (st).
// The exact ring holds K', V' too and the query is H q, so only the finished output is turned back: H(sum p V') * std + mean.
// st per layer: [kv head][mean 256 | 1/std 256 | std 256]
#if KV4
__device__ __forceinline__ float had32(float v) {          // 32 dims = one warp
  const int l = threadIdx.x & 31;
  for (int o = 1; o < 32; o <<= 1) { const float p = __shfl_xor_sync(0xffffffffu, v, o); v = (l & o) ? p - v : v + p; }
  return v * 0.17677669529663687f;
}
__device__ __forceinline__ void nib8(unsigned w, float* o) {
#pragma unroll
  for (int i = 0; i < 8; i++) o[i] = __int_as_float(0x4B000000 | ((w >> (4 * i)) & 15u)) - 8388616.f;
}
// 256 threads: k, v (rotated) -> nibble rows and scales. Signed scale (the largest value becomes -8), 8 candidates, least square error
__device__ void store4(float k, float v, unsigned* Kd, unsigned* Vd, __half* Ks, __half* Vs) {
  __shared__ float x4[2][256], sc4[64], er4[64]; __shared__ unsigned char n4[2][256];
  const float F[8] = {1.f, .95f, .9f, .85f, .8f, .75f, .7f, .65f};
  const int t = threadIdx.x; x4[0][t] = k; x4[1][t] = v;
  __syncthreads();
  if (t < 64) {                                            // thread = (K/V, group, candidate)
    const float* x = x4[t >> 5] + ((t >> 3) & 3) * 64; float m = 0.f, a = 0.f;
    for (int i = 0; i < 64; i++) if (fabsf(x[i]) > a) { a = fabsf(x[i]); m = x[i]; }
    float s = __half2float(__float2half((a > 0.f ? -m * 0.125f : 1.f) * F[t & 7])); if (s == 0.f) s = 1.f;
    float e = 0.f; for (int i = 0; i < 64; i++) { const float d = x[i] - fmaxf(-8.f, fminf(7.f, rintf(x[i] / s))) * s; e += d * d; }
    sc4[t] = s; er4[t] = e;
  }
  __syncthreads();
  for (int w = 0; w < 2; w++) {
    const int b = w * 32 + (t >> 6) * 8; int j = 0;
    for (int f = 1; f < 8; f++) if (er4[b + f] < er4[b + j]) j = f;
    const float s = sc4[b + j]; n4[w][t] = (unsigned char)(max(-8, min(7, __float2int_rn(x4[w][t] / s))) + 8);
    if ((t & 63) == 0) (w ? Vs : Ks)[t >> 6] = __float2half(s);
  }
  __syncthreads();
  if (t < 64) { const unsigned char* n = n4[t >> 5] + (t & 31) * 8; unsigned r = 0; for (int i = 0; i < 8; i++) r |= (unsigned)n[i] << (4 * i); ((t >> 5) ? Vd : Kd)[t & 31] = r; }
}
#endif
'''
LONG = r'''
#if KV4 && defined(CK)
// ---------------------------------------------------------------- long contexts with 4-bit K / V (KVB=4)
// attn4_score: weights of all old keys (before the exact window), K only: an int8 query times nibbles with __dp4a, 8 heads share each load.
// attn_partial8: the window (splits 0..7). attn4_tot: softmax total. attn4_fetch: V rows of the keys with weight >= TAU in one of the 8 heads.
#ifndef TAU
#define TAU 1e-4f
#endif
#define OSP 8                                  // splits: 0..7 window, then the old keys: 256 each in pm / pl, 1024 each in pacc
#define NOLD max(0, (int)pos_p[0] + 1 - WIN)
// grid (key blocks of 256, 2 kv heads) x 256. A warp takes 32 keys, 4 per round; S[(kv head * smax + key) * 8 + head] = score
extern "C" __global__ void __launch_bounds__(256, 2) attn4_score(const float* __restrict__ qr, const void* __restrict__ Kc, const __half* __restrict__ Ks, const long long* __restrict__ pos_p,
    float* __restrict__ S, float* __restrict__ pm, float* __restrict__ pl, int maxT, int nsplit, int smax) {
  __shared__ float qs[32]; __shared__ int qo[32]; __shared__ float bm[64];
  const int g = blockIdx.y, sp = blockIdx.x, tid = threadIdx.x, lane = tid & 31, w = tid >> 5, n = NOLD, t0 = sp * 256;
  if (t0 >= n) return;
  if (tid < 32) {                              // scale of the query: [head][group of 64 dims]
    const float* q = qr + (g * 8 + (tid >> 2)) * 256 + (tid & 3) * 64; float a = 1e-20f; for (int i = 0; i < 64; i++) a = fmaxf(a, fabsf(q[i]));
    const float r = 127.f / a; int s = 0; for (int i = 0; i < 64; i++) s += __float2int_rn(q[i] * r);
    qs[tid] = a / 127.f * 0.0625f; qo[tid] = 8 * s;
  }
  __syncthreads();
  const int gr = lane >> 3, u = (lane & 7) >> 1, hh = (lane & 1) * 4;
  int q0[8], q1[8]; float f0[4]; int o0[4];
#pragma unroll
  for (int h = 0; h < 8; h++) {                // my 8 dims as int8: even ones, odd ones
    const float* q = qr + (g * 8 + h) * 256 + lane * 8; const float r = 0.0625f / qs[h * 4 + gr]; unsigned a = 0, b = 0;
#pragma unroll
    for (int i = 0; i < 4; i++) { a |= (unsigned)(__float2int_rn(q[2 * i] * r) & 255) << (8 * i); b |= (unsigned)(__float2int_rn(q[2 * i + 1] * r) & 255) << (8 * i); }
    q0[h] = (int)a; q1[h] = (int)b;
  }
#pragma unroll
  for (int j = 0; j < 4; j++) { f0[j] = qs[(hh + j) * 4 + gr]; o0[j] = qo[(hh + j) * 4 + gr]; }
  const int head = hh + ((lane >> 3) & 1) * 2 + (lane >> 4);
  float v[8], m = -INF;
#pragma unroll
  for (int r = 0; r < 8; r++) {
    const int tb = t0 + w * 32 + r * 4;        // 4 keys lie in one chunk
    v[r] = -INF;
    if (tb >= n) continue;
    const unsigned* kp = (const unsigned*)Kc + KROW(g, tb) * 32 + lane;
    int d[32];
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const unsigned x = kp[k * 32]; const int a = (int)(x & 0x0f0f0f0fu), b = (int)((x >> 4) & 0x0f0f0f0fu);
#pragma unroll
      for (int h = 0; h < 8; h++) d[k * 8 + h] = __dp4a(q1[h], b, __dp4a(q0[h], a, 0));
    }
#define RS4(T_, A_, N_, O_) { const bool up = (lane & (O_)) != 0; _Pragma("unroll") for (int x = 0; x < (N_); x++) { \
      const T_ snd = up ? A_[x] : A_[x + (N_)], kp_ = up ? A_[x + (N_)] : A_[x]; A_[x] = kp_ + __shfl_xor_sync(0xffffffffu, snd, (O_)); } }
    RS4(int, d, 16, 4) RS4(int, d, 8, 2) RS4(int, d, 4, 1)       // -> key u, heads hh .. hh + 3, my 64 dims
    const float ks = __half2float(Ks[SROW(g, tb + u) * 4 + gr]);
    float f[4];
#pragma unroll
    for (int j = 0; j < 4; j++) f[j] = (float)(d[j] - o0[j]) * (f0[j] * ks);
    RS4(float, f, 2, 8) RS4(float, f, 1, 16)
    if (tb + u < n) { v[r] = f[0]; m = fmaxf(m, f[0]); S[((size_t)g * smax + tb + u) * 8 + head] = f[0]; }
  }
  m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2)); m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 4));
  if (u == 0) bm[w * 8 + head] = m;
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 8; i++) m = fmaxf(m, bm[i * 8 + head]);
  float s = 0.f;
#pragma unroll
  for (int r = 0; r < 8; r++) if (v[r] != -INF) s += __expf(v[r] - m);
  s += __shfl_xor_sync(0xffffffffu, s, 2); s += __shfl_xor_sync(0xffffffffu, s, 4);
  __syncthreads();
  if (u == 0) bm[w * 8 + head] = s;
  __syncthreads();
  if (tid < 8) { float a = 0.f; for (int i = 0; i < 8; i++) a += bm[i * 8 + tid]; s = a; }
  if (tid < 32 && u == 0) qs[head] = m;
  __syncthreads();
  if (tid < 8) { const size_t o = (size_t)(g * 8 + tid) * nsplit + OSP + sp; pm[o] = qs[tid]; pl[o] = s; }
}
// one block: ML[head] = (max, sum) over window and old keys
extern "C" __global__ void attn4_tot(const long long* __restrict__ pos_p, const float* __restrict__ pm, const float* __restrict__ pl, float* __restrict__ ML, int nsplit) {
  const int h = threadIdx.x >> 5, lane = threadIdx.x & 31, ns = OSP + (NOLD + 255) / 256; const size_t o = (size_t)h * nsplit; float m = -INF, s = 0.f;
  for (int i = lane; i < ns; i += 32) m = fmaxf(m, pm[o + i]);
  m = warp_max(m);
  for (int i = lane; i < ns; i += 32) s += pm[o + i] == -INF ? 0.f : __expf(pm[o + i] - m) * pl[o + i];
  s = warp_sum(s);
  if (lane == 0) { ML[2 * h] = m; ML[2 * h + 1] = s; }
}
// grid (key blocks of 1024, 2) x 256: sum p V' of the selected old rows -> pacc split OSP + block, pl of [head 0][nsplit / 2 + block] = rows read
extern "C" __global__ void __launch_bounds__(256, 2) attn4_fetch(const void* __restrict__ Vc, const __half* __restrict__ Vs, const long long* __restrict__ pos_p, const float* __restrict__ S,
    const float* __restrict__ pm, const float* __restrict__ ML, float* __restrict__ pacc, int* __restrict__ cnt, int maxT, int nsplit, int smax) {
  __shared__ __align__(16) float P[256 * 8]; __shared__ float M[8], C[8]; __shared__ unsigned bits[8]; __shared__ int hit[4];
  const int g = blockIdx.y, sp = blockIdx.x, tid = threadIdx.x, lane = tid & 31, w = tid >> 5, n = NOLD, T0 = sp * 1024;
  if (T0 >= n) return;
  if (tid < 8) { M[tid] = ML[2 * (g * 8 + tid)]; C[tid] = 1.f / ML[2 * (g * 8 + tid) + 1]; }
  if (tid < 4) hit[tid] = 0;
  __syncthreads();
  if (tid < 32) {                              // which 256-key blocks can hold a weight >= TAU at all?
    const int k = tid >> 3, h = tid & 7, t0 = T0 + k * 256;
    if (t0 < n && __expf(pm[(size_t)(g * 8 + h) * nsplit + OSP + t0 / 256] - M[h]) * C[h] >= TAU) hit[k] = 1;
  }
  __syncthreads();
  float acc[8][8]; int rows = 0;
#pragma unroll
  for (int h = 0; h < 8; h++)
#pragma unroll
    for (int i = 0; i < 8; i++) acc[h][i] = 0.f;
  for (int k = 0; k < 4; k++) {
    if (!hit[k]) continue;
    const int t = T0 + k * 256 + tid; bool on = false;
    if (t < n) {
      const float4* s = (const float4*)(S + ((size_t)g * smax + t) * 8); const float4 a = s[0], b = s[1]; const float x[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w}; float p[8];
#pragma unroll
      for (int h = 0; h < 8; h++) { p[h] = __expf(x[h] - M[h]) * C[h]; on = on || p[h] >= TAU; }
      ((float4*)P)[tid * 2] = make_float4(p[0], p[1], p[2], p[3]); ((float4*)P)[tid * 2 + 1] = make_float4(p[4], p[5], p[6], p[7]);
    }
    const unsigned mk = __ballot_sync(0xffffffffu, on);
    if (lane == 0) bits[w] = mk;
    __syncthreads();
    int r = 0;
#pragma unroll 1
    for (int i = 0; i < 8; i++) for (unsigned b = bits[i]; b; b &= b - 1) {
      if ((r++ & 7) != w) continue;
      const int j = i * 32 + __ffs((int)b) - 1, tk = T0 + k * 256 + j; float vv[8];
      nib8(((const unsigned*)Vc)[KROW(g, tk) * 32 + lane], vv); const float sv = __half2float(Vs[SROW(g, tk) * 4 + (lane >> 3)]);
      const float4 a = ((const float4*)P)[j * 2], b4 = ((const float4*)P)[j * 2 + 1]; const float p[8] = {a.x * sv, a.y * sv, a.z * sv, a.w * sv, b4.x * sv, b4.y * sv, b4.z * sv, b4.w * sv};
#pragma unroll
      for (int h = 0; h < 8; h++)
#pragma unroll
        for (int d = 0; d < 8; d++) acc[h][d] = fmaf(p[h], vv[d], acc[h][d]);
    }
    rows += r;
    __syncthreads();
  }
  if (tid == 0) cnt[g * (nsplit / 2) + sp] = rows;
  if (!rows) return;
  float* A = P;                                // the warps add their parts one after the other
#pragma unroll 1
  for (int i = 0; i < 8; i++) {
    if (i == w)
#pragma unroll
      for (int h = 0; h < 8; h++)
#pragma unroll
        for (int d = 0; d < 8; d++) { float* q = A + h * 256 + lane * 8 + d; *q = i ? *q + acc[h][d] : acc[h][d]; }
    __syncthreads();
  }
#pragma unroll
  for (int h = 0; h < 8; h++) pacc[((size_t)(g * 8 + h) * nsplit + OSP + sp) * 256 + tid] = A[h * 256 + tid];
}
extern "C" __global__ void attn4_combine(const long long* __restrict__ pos_p, const float* __restrict__ pm, const float* __restrict__ pacc, const float* __restrict__ ML,
    const int* __restrict__ cnt, const float* __restrict__ gate, float* __restrict__ out, int nsplit, const float* __restrict__ st) {
  const int h = blockIdx.x, d = threadIdx.x, g = h >> 3, nb = (NOLD + 1023) / 1024; const float M = ML[2 * h]; float a = 0.f; const size_t o = (size_t)h * nsplit;
  for (int s = 0; s < OSP; s++) { const float m = pm[o + s]; if (m != -INF) a += __expf(m - M) * pacc[(o + s) * 256 + d]; }
  a /= ML[2 * h + 1];
  for (int s = 0; s < nb; s++) if (cnt[g * (nsplit / 2) + s]) a += pacc[(o + OSP + s) * 256 + d];
  a = had32(a) * st[g * 768 + 512 + d] + st[g * 768 + d];
  out[h * 256 + d] = a * (1.f / (1.f + __expf(-gate[h * 256 + d])));
}
#endif
'''

PFA = r'''
#if KV4 && defined(CK) && !PFW
// ---------------------------------------------------------------- reading behind a long context (PFA=1)
// 1. attn_prefill12 with PFW=1: only the exact window; raw sums in O, (max, sum) of every (token, head) in ML
// 2. pfa_scan: K only, all older keys, newest first. A warp = 4 tokens x 8 heads; its lanes multiply 32 dims of a key with the 8 heads of one
//    token (__dp4a), and after the reduce-scatter every lane owns ONE (token, head): it adds up its softmax and lists the keys with weight >= TAU
//    of the sum so far (the sum only grows, so nothing is missed). Lists = chains of pages of 64 entries, entry 0 = page before.
// 3. pfa_fetch: one warp per (token, head) reads the V rows of its list, adds them to O and turns the result back
extern "C" __global__ void __launch_bounds__(256, 2) pfa_scan(const float* __restrict__ QR, const void* __restrict__ Kc, const __half* __restrict__ Ks, const float* __restrict__ ML,
    int4* __restrict__ HD, uint2* __restrict__ PG, int* __restrict__ ctr, int T, int p0, int maxT, int win, int npg, int s0, float tau) {
  __shared__ __align__(16) unsigned Kt[64 * 32]; __shared__ float Kst[64 * 4];
  const int g = blockIdx.y, tid = threadIdx.x, lane = tid & 31, w = tid >> 5, u = lane & 7, t0 = s0 + blockIdx.x * 32, tb = t0 + w * 4, tk = tb + (lane >> 3);
  if (t0 >= T) return;
  const int ef = tb < T ? p0 + tb - win + 1 : 0, top = p0 + min(t0 + 28, (T - 1) / 4 * 4) - win + 1;       // my old keys: 0 .. ef - 1 (as in attn_prefill12)
  const bool live = tk < T;
  int q0[8][4], q1[8][4], o[4]; float f[4];
#pragma unroll
  for (int h = 0; h < 8; h++) {
    const float* q = QR + (size_t)min(tk, T - 1) * 4096 + (g * 8 + h) * 256 + u * 32; float a = 1e-20f;
#pragma unroll
    for (int i = 0; i < 32; i++) a = fmaxf(a, fabsf(q[i]));
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1));
    const float r = 127.f / a; int s = 0;
#pragma unroll
    for (int j = 0; j < 4; j++) { unsigned x = 0, y = 0;
#pragma unroll
      for (int i = 0; i < 4; i++) { const int b = __float2int_rn(q[j * 8 + 2 * i] * r), c = __float2int_rn(q[j * 8 + 2 * i + 1] * r); s += b + c; x |= (unsigned)(b & 255) << (8 * i); y |= (unsigned)(c & 255) << (8 * i); }
      q0[h][j] = (int)x; q1[h][j] = (int)y; }
    s += __shfl_xor_sync(0xffffffffu, s, 1);
    if ((h >> 2) == (lane & 1)) { f[h & 3] = a / 127.f * 0.0625f; o[h & 3] = 0x4B400000 - 8 * s; }
  }
  const int Q = (tk < T ? tk : T - 1) * 16 + g * 8 + (lane & 1) * 4 + ((lane >> 1) & 1) * 2 + ((lane >> 2) & 1);
  const float M = ML[2 * Q]; float L = ML[2 * Q + 1]; int page = -1, cnt = 63;
  uint4 pk[2]; uint2 ps = make_uint2(0, 0);
#define PLOAD(B) { const size_t r_ = KROW(g, (B) * 64), s_ = SROW(g, (B) * 64); const uint4* k_ = (const uint4*)((const unsigned*)Kc + r_ * 32); \
    pk[0] = k_[tid]; pk[1] = k_[tid + 256]; if (tid < 64) ps = ((const uint2*)(Ks + s_ * 4))[tid]; }
  int B = (top + 63) / 64 - 1;
  if (B >= 0) PLOAD(B)
  for (; B >= 0; B--) {
    __syncthreads();
    ((uint4*)Kt)[tid] = pk[0]; ((uint4*)Kt)[tid + 256] = pk[1];
    if (tid < 64) { const __half2* h_ = (const __half2*)&ps; const float2 a = __half22float2(h_[0]), b = __half22float2(h_[1]); Kst[tid * 4] = a.x; Kst[tid * 4 + 1] = a.y; Kst[tid * 4 + 2] = b.x; Kst[tid * 4 + 3] = b.y; }
    __syncthreads();
    if (B) PLOAD(B - 1)                          // in flight while this tile is computed
    if (B * 64 >= ef) continue;
#pragma unroll 2
    for (int j = 63; j >= 0; j--) {
      const uint4 k = ((const uint4*)Kt)[j * 8 + u];
      const int a0 = (int)(k.x & 0x0f0f0f0fu), b0 = (int)((k.x >> 4) & 0x0f0f0f0fu), a1 = (int)(k.y & 0x0f0f0f0fu), b1 = (int)((k.y >> 4) & 0x0f0f0f0fu);
      const int a2 = (int)(k.z & 0x0f0f0f0fu), b2 = (int)((k.z >> 4) & 0x0f0f0f0fu), a3 = (int)(k.w & 0x0f0f0f0fu), b3 = (int)((k.w >> 4) & 0x0f0f0f0fu);
      int d[8];
#pragma unroll
      for (int h = 0; h < 8; h++) d[h] = __dp4a(q1[h][3], b3, __dp4a(q0[h][3], a3, __dp4a(q1[h][2], b2, __dp4a(q0[h][2], a2, __dp4a(q1[h][1], b1, __dp4a(q0[h][1], a1, __dp4a(q1[h][0], b0, __dp4a(q0[h][0], a0, 0))))))));
      const float ks = Kst[j * 4 + (u >> 1)]; float x[4];
#pragma unroll
      for (int i = 0; i < 4; i++) { const int snd = (lane & 1) ? d[i] : d[i + 4], kp = (lane & 1) ? d[i + 4] : d[i]; x[i] = (__int_as_float(kp + __shfl_xor_sync(0xffffffffu, snd, 1) + o[i]) - 12582912.f) * (f[i] * ks); }
#pragma unroll
      for (int i = 0; i < 2; i++) { const float snd = (lane & 2) ? x[i] : x[i + 2], kp = (lane & 2) ? x[i + 2] : x[i]; x[i] = kp + __shfl_xor_sync(0xffffffffu, snd, 2); }
      const float s = ((lane & 4) ? x[1] : x[0]) + __shfl_xor_sync(0xffffffffu, (lane & 4) ? x[0] : x[1], 4);
      const int key = B * 64 + j; const float e = key < ef ? __expf(fminf(s - M, 80.f)) : 0.f;
      L += e;
      if (e >= tau * L && live) {
        if (cnt == 63) { int np = atomicAdd(ctr, 1); if (np >= npg) np = npg - 1; PG[(size_t)np * 64] = make_uint2((unsigned)page, 0); page = np; cnt = 0; }
        PG[(size_t)page * 64 + ++cnt] = make_uint2((unsigned)key, __float_as_uint(e));
      }
    }
  }
  if (live) HD[Q] = make_int4(page, page < 0 ? 0 : cnt, __float_as_int(L), 0);
}
// grid (tokens, 2 kv heads) x 256
extern "C" __global__ void pfa_fetch(const void* __restrict__ Vc, const __half* __restrict__ Vs, const float* __restrict__ GATE, const int4* __restrict__ HD, const uint2* __restrict__ PG,
    const int* __restrict__ ctr, int maxT, int npg, int s0, float* __restrict__ O, const float* __restrict__ st, float tau) {
  const int g = blockIdx.y, tk = s0 + blockIdx.x, h = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (*ctr > npg) return;                        // too many candidates: O still holds the window sums, the host runs smaller pieces
  const int4 H = HD[tk * 16 + g * 8 + h]; const float L = __int_as_float(H.z), thr = tau * L; float a[8]; int page = H.x, c = H.y;
  float* op = O + (size_t)tk * 4096 + (g * 8 + h) * 256 + lane * 8; const float* gp = GATE + (size_t)tk * 4096 + (g * 8 + h) * 256 + lane * 8;
#pragma unroll
  for (int i = 0; i < 8; i++) a[i] = op[i];
  while (page >= 0) {
    const uint2* P = PG + (size_t)page * 64;
#pragma unroll 4
    for (int i = 1; i <= c; i++) {
      const uint2 x = P[i]; const float e = __uint_as_float(x.y);
      if (e >= thr) { const int k = (int)x.x; float v[8]; nib8(((const unsigned*)Vc)[VR4(g, k) * 32 + lane], v); const float p = e * __half2float(Vs[VS4(g, k) * 4 + (lane >> 3)]);
#pragma unroll
        for (int d = 0; d < 8; d++) a[d] = fmaf(p, v[d], a[d]); }
    }
    page = (int)P[0].x; c = 63;
  }
#pragma unroll
  for (int b = 1; b < 8; b <<= 1)
#pragma unroll
    for (int d = 0; d < 8; d++) if (!(d & b)) { const float p = a[d], q = a[d | b]; a[d] = p + q; a[d | b] = p - q; }
  const float* sp = st + g * 768 + lane * 8; const float n = 0.17677669529663687f / L;
#pragma unroll
  for (int d = 0; d < 8; d++) {
    float p = __shfl_xor_sync(0xffffffffu, a[d], 1), y = (lane & 1) ? p - a[d] : a[d] + p; p = __shfl_xor_sync(0xffffffffu, y, 2); y = (lane & 2) ? p - y : y + p;
    op[d] = (y * n * sp[512 + d] + sp[d]) * (1.f / (1.f + __expf(-gp[d])));
  }
}
#endif
'''


def stat(dev='cuda'):
    """[layer, kv head, 3, 256]: mean | 1 / std | std"""
    m = torch.from_numpy(np.load(STAT)['stat']).to(dev).float()
    return torch.stack([m[:, :, 0], 1 / m[:, :, 1], m[:, :, 1]], 2).contiguous()


_H = {}


def had(x):
    """orthonormal Hadamard transform of every 32 values of the last dimension (its own inverse)"""
    if x.device not in _H:
        h = torch.ones(1, 1)
        while len(h) < 32:
            h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)])
        _H[x.device] = (h / 32 ** .5).to(x.device)
    return (x.reshape(-1, 32) @ _H[x.device]).view(x.shape)


def rotate(x, st=None):
    """rows [.., n, 256] -> the space of the cache; st = stat()[layer] for V, None for K"""
    return had(x if st is None else (x - st[:, 0:1]) * st[:, 1:2])


def pack(x):
    """rotated rows [.., 256] -> (nibble rows uint8 [.., 128], fp16 scales [.., 4]), same rounding as store4"""
    G = x.reshape(-1, 4, 64); m = G.gather(-1, G.abs().argmax(-1, keepdim=True)); best = None
    for f in (1., .95, .9, .85, .8, .75, .7, .65):
        s = (torch.where(m == 0, torch.ones_like(m), -m / 8) * f).half().float(); s[s == 0] = 1.
        e = (G - (G / s).round().clamp(-8, 7) * s).square().sum(-1, keepdim=True)
        if best is None: best, S = e, s
        else: k = e < best; best = torch.where(k, e, best); S = torch.where(k, s, S)
    q = ((G / S).round().clamp(-8, 7) + 8).to(torch.uint8).view(-1, 256)
    return (q[:, 0::2] | q[:, 1::2] << 4).view(*x.shape[:-1], 128), S.half().view(*x.shape[:-1], 4)


def unpack(q, s):
    v = torch.stack([q & 15, q >> 4], -1).flatten(-2).float() - 8
    return (v.view(*q.shape[:-1], 4, 64) * s.float().unsqueeze(-1)).flatten(-2)


def convert8(raw, n, nf, CK, st):
    """int8 cache rows of n tokens (raw arena chunks of the 8-bit engine) -> arena chunks of the 4-bit engine, on st's device"""
    kb, sb = 2 * CK * 256, 2 * CK * 16; k4, s4 = kb // 2, sb // 2; C8, C4 = nf * 2 * (kb + sb), nf * 2 * (k4 + s4); out = []
    for c in range(-(-n // CK)):
        a = raw[c * C8:(c + 1) * C8].to(st.device); o = torch.empty(C4, dtype=torch.uint8, device=st.device)
        for w in (0, 1):
            for i in range(nf):
                v = a[w * nf * kb + i * kb:][:kb].view(torch.int8).view(2, CK, 8, 32).float(); s = a[2 * nf * kb + w * nf * sb + i * sb:][:sb].view(torch.float16).view(2, CK, 8, 1).float()
                m = min(CK, n - c * CK); x = (v * s).view(2, CK, 256); x[:, m:] = 0
                q, s = pack(rotate(x, st[i] if w else None))
                o[w * nf * k4 + i * k4:][:k4] = q.reshape(-1); o[2 * nf * k4 + w * nf * s4 + i * s4:][:s4] = s.reshape(-1).view(torch.uint8)
        out.append(o)
    return torch.cat(out)


def convert_ring(Kr, Vr, st):
    """exact window [layer, kv head, rows, 256] of the 8-bit engine -> rotated space"""
    K, V = Kr.to(st.device).float(), Vr.to(st.device).float()
    return rotate(K).half(), torch.stack([rotate(V[i], st[i]) for i in range(len(V))]).half()


class Rows:
    """chunk access of an engine (mixed into Ornith2). A full chunk = K rows | V rows | K scales | V scales of all layers, FSB bytes: the
    format of checkpoints and snapshots. With KVV the V parts are in self.hv (RAM), chunk c at c * CSB like the K parts in the arena."""
    hv = None

    def kv_parts(self, c, a=None):
        """views of the parts of chunk c; a = a full chunk instead of the cache"""
        nf, F = self.nfull, self.FSB; r, s = F // 34 * 16, F // 34
        if a is not None or self.hv is None:
            a = self.arena[c * F:(c + 1) * F] if a is None else a
            return a[:r], a[r:2 * r], a[2 * r:2 * r + s], a[2 * r + s:]
        C = self.CSB; k, v = self.arena[c * C:(c + 1) * C], self.hv[c * C:(c + 1) * C]
        return k[:r], v[:r], k[r:], v[r:]

    def kv_get(self, c, out):
        for x, y in zip(self.kv_parts(0, out), self.kv_parts(c)): x.copy_(y)

    def kv_put(self, c, full):
        for x, y in zip(self.kv_parts(c), self.kv_parts(0, full)): x.copy_(y)

    def vchunks(self, k):
        """places of the first k chunks of the conversation that is being read"""
        return range(k)


class Long:
    """long-context decode attention of one engine (engine2, multi_q3): scratch memory and the six launches"""

    def __init__(self, max_ctx, nsplit, dev='cuda'):
        self.smax, self.nsplit = max_ctx, nsplit
        self.S = torch.empty(2 * max_ctx * 8, device=dev)             # score of every old key for 8 heads
        self.ML = torch.zeros(32, device=dev)
        self.cnt = torch.zeros(2 * (nsplit // 2), dtype=torch.int32, device=dev)      # V rows read per block (last layer that ran)

    def run(self, f, ns, qr, kvp, pos, pm, pl, pacc, maxT, Kr, Vr, gate, out, st, s):
        """f(name) = kernel compiled with SUB=4; ns = tiles of 64 keys covered; the other arguments are addresses"""
        import cupy as cp
        i32 = cp.int32; kc, vc, ks, vs = kvp; n, m, S, ML = i32(self.nsplit), i32(self.smax), self.S.data_ptr(), self.ML.data_ptr()
        f('attn4_score')(((ns + 3) // 4, 2), (256,), (qr, kc, ks, pos, S, pm, pl, i32(maxT), n, m), stream=s)
        f('attn_partial8')((2, 8), (256,), (qr, kc, vc, ks, vs, pos, pm, pl, pacc, i32(maxT), n, Kr, Vr), stream=s)
        f('attn4_tot')((1,), (512,), (pos, pm, pl, ML, n), stream=s)
        f('attn4_fetch')(((ns + 15) // 16, 2), (256,), (vc, vs, pos, S, pm, ML, pacc, self.cnt.data_ptr(), i32(maxT), n, m), stream=s)
        f('attn4_combine')((16,), (256,), (pos, pm, pacc, ML, self.cnt.data_ptr(), gate, out, n, st), stream=s)


class Read:
    """reading attention of a prompt piece behind old rows: launches of PFA"""
    SUB = None                                    # tokens per scan: as many blocks as fit on the card at once (2 per SM)

    @staticmethod
    def need(T):
        return (min(PFA_MB, 8 + T // 4) << 20) + T * 16 * 24 + 4096 if KVB == 4 and PFA_ON else 0

    def __init__(self, mem, T):
        """mem: uint8 tensor of need(T) bytes"""
        o = -mem.data_ptr() % 256; n = T * 16; self.ML = mem[o:o + 8 * n]; self.HD = mem[o + 8 * n:o + 24 * n]; o += 24 * n + 256; o -= (mem.data_ptr() + o) % 256
        Read.SUB = Read.SUB or 32 * torch.cuda.get_device_properties(0).multi_processor_count
        self.npg = (mem.numel() - o) // 512; self.PG = mem[o:]; self.ctr = torch.zeros(256, dtype=torch.int32, device=mem.device); self.redo = self.old = 0; self.pages = 0

    tau = {}                                      # layer -> threshold in use, kept from piece to piece

    def run(self, l, f, w, T, p0, qr, gate, kvp, maxT, win, out, st, s):
        """l: layer; f(name): kernel; w(): window launch into out / ML. False: does not fit, use the old kernel"""
        import cupy as cp
        i = cp.int32; kc, vc, ks, vs = kvp; ML, HD, PG = (t.data_ptr() for t in (self.ML, self.HD, self.PG)); w(ML)
        todo = [(a, min(self.SUB, T - a)) for a in range(0, T, self.SUB)]; tau = max(TAUR, self.tau.get(l, TAUR)); fill = 0.
        while todo:
            self.ctr.zero_()
            for k, (a, n) in enumerate(todo):
                c = self.ctr.data_ptr() + 4 * k
                f('pfa_scan')(((n + 31) // 32, 2), (256,), (qr, kc, ks, ML, HD, PG, c, i(a + n), i(p0), i(maxT), i(win), i(self.npg), i(a), cp.float32(tau)), stream=s)
                f('pfa_fetch')((n, 2), (256,), (vc, vs, gate, HD, PG, c, i(maxT), i(self.npg), i(a), out, st, cp.float32(tau)), stream=s)
            c = self.ctr[:len(todo)].tolist(); self.pages = max(self.pages, max(c)); big = [x for x, k in zip(todo, c) if k > self.npg]; self.redo += len(big)
            fill = max(k / n for k, (_, n) in zip(c, todo)) * self.SUB / ((PFA_MB << 20) // 512)      # as if the piece was a full one
            if big and tau < 3e-4:                # longer lists than places: drop weaker rows
                tau = min(3e-4, tau * max(1.7, min(5., fill))); todo = big; continue
            if any(n <= 32 for _, n in big): self.old += 1; return False
            todo = [(a + b, min(n // 64 * 32, n - b)) for a, n in big for b in range(0, n, n // 64 * 32)] if big else []
            assert len(todo) <= 256
        self.tau[l] = max(TAUR, tau / 1.5) if fill < .3 else tau
        return True
