// gemm.cu -- STEP v21: v20 + big 256x128 block tile for the FP16/BF16 Tensor Core kernel
// v21 change (only this): k_v6_tc is templated on the tile config like k_oz_gemm (v18).
//   Big problems (>= 2 waves of 256x128 tiles) use TcConfigBig (16 warps of 64x32,
//   3 stages): less L2->SM traffic per MMA. Small problems keep TcConfig (128x128).
//   Used by run_tc (tensor-core path) and run_tc2 (tensor-core-x2 path).
//   In-place (unpacked) A needs M % 256 == 0 with the big tile. -DPP_TC_BIG=0 disables.
// ---- v20 notes ----
// gemm.cu -- STEP v20: v19 + 8-bit balanced Ozaki digits (fewer INT8 products)
// v20 change (only this): Ozaki digits were 7-bit truncated (|d| <= 127, 7 bits per digit).
//   Now (for S <= 7) they are base-256 digits rounded to nearest, d in [-128, 127]:
//     q = round(x * 2^(8S-1-e)),  q = sum_s d_s 256^(S-1-s)
//   so S digits carry 8S-1 bits plus round-to-nearest (error bound = 8S truncated bits),
//   instead of 7S. tol 1e-12 now needs S=6 (21 INT8 GEMMs) instead of S=7 (28).
//   * row exponent with 1/128 slack (max * 129/128 < 2^e) keeps the top digit <= 127
//   * products are <= 128*128, so the INT32-safe chain is 2040 k-blocks (was 2080)
//   * error model: same calibrated formula with bits = 8S (was 7S)
//   S >= 8 (very tight tol) keeps the v19 7-bit digits.
// ---- v19 notes ----
// gemm.cu -- STEP v19: v18 + faster Ozaki digit split (k_oz_pack)
// v19 change (only this): k_oz_pack used 3*S FP64 ops per element (x*=128, trunc, x-=dg) and
//   1-byte stores. FP64 runs at 1/64 rate on RTX 5090, so for S=7 the pack was FP64-bound
//   (4.6 ms per call on a14, ~4x its memory time). Now: one exact scaling
//   q = trunc(x * 2^(7S-e)) into an int64, then the S base-128 digits come from integer
//   % 128 and / 128 (same digits as before: truncation toward zero keeps every digit's
//   sign equal to x's). Each thread writes 4 consecutive k as one 32-bit store per slice.
//   S > 8 (7S > 56 bits) keeps the old FP64 loop.
// ---- v18 notes ----
// gemm.cu -- STEP v18: v17 + bigger INT8 block tile (256x128) for the Ozaki GEMM
// v18 change (only this): k_oz_gemm is templated on the tile config. Big problems use
//   TcConfigBig (256x128 block, 16 warps of 64x32, 3 stages, 90 KiB smem): each byte loaded
//   from L2 feeds 85 instead of 64 MACs per row -> ~25% less L2->SM traffic.
//   Small problems (not enough 256x128 tiles to fill the GPU twice) keep the 128x128 config.
//   Needs the v18 gemm_device.cuh (TcCfg template). Compile with -DPP_OZ_BIG=0 to disable.
// ---- v17 notes ----
// gemm.cu -- STEP v17: v16 + block swizzle (grouped raster) for L2 reuse on the Tensor Core kernels
// v17 change (only this): k_v6_tc and k_oz_gemm remap (blockIdx.x, blockIdx.y) so that
//   PP_SWZ consecutive block-rows walk the columns together. The ~170 resident blocks then
//   cover a ~16 x 11 patch of C instead of ~3 x 64, so A/B tiles are re-used from L2
//   instead of being re-read from DRAM. Compile with -DPP_SWZ=1 to get v16 order back.
// ---- v16 notes ----
// gemm.cu -- STEP v16: v15 + less memory traffic around the Tensor Core paths
//
// Everything is identical to v15 except how the operands are prepared for tc_mainloop.
//  1. No pack for operands that tc_mainloop can read in place: native FP16/BF16 input,
//     K-contiguous (op(A) = N, op(B) = T), rows a multiple of 128, K a multiple of 32,
//     16-byte aligned rows and batches.  The pack read + wrote the whole operand once
//     more (v5: 18.6% of a01).  Public cases: A of a01, a03, a26?, a29-a32 and both
//     operands of a02 / a29 are used in place.
//  2. Pack kernels compute in float when the input is not FP64 (v15: everything went
//     through a double smem tile and double ldexp; FP32 inputs now never touch the
//     FP64 units).  Scaling by 2^s and the hi/lo split are exact in float as well
//     (|x'| < 2^14; x' - fp16(x') is representable in float).
//  3. The per-row exponent pass also uses float max/frexpf for non-FP64 input.
// PP_GEMM_DEBUG=1 prints which operands were packed.
//
// From v15: Tensor Core -> Tensor Core x2 -> FP32 SIMT (+split-K) -> Ozaki -> FP64 SIMT.
// PP_GEMM_FORCE=tc|tc2|fp32|fp64|ozakiN overrides the path.
#include "gemm_device.cuh"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

using namespace ppg;

// ---------------------------------------------------------------- conversion helper
template <class CT, class T> __device__ __forceinline__ CT cvt(T v);
template <> __device__ __forceinline__ float cvt<float, __half>(__half v) { return __half2float(v); }
template <> __device__ __forceinline__ float cvt<float, __nv_bfloat16>(__nv_bfloat16 v) { return __bfloat162float(v); }
template <> __device__ __forceinline__ float cvt<float, float>(float v) { return v; }
template <> __device__ __forceinline__ float cvt<float, double>(double v) { return (float)v; }
template <> __device__ __forceinline__ double cvt<double, __half>(__half v) { return (double)__half2float(v); }
template <> __device__ __forceinline__ double cvt<double, __nv_bfloat16>(__nv_bfloat16 v) { return (double)__bfloat162float(v); }
template <> __device__ __forceinline__ double cvt<double, float>(float v) { return (double)v; }
template <> __device__ __forceinline__ double cvt<double, double>(double v) { return v; }

__device__ __forceinline__ float fma_ct(float a, float b, float c) { return fmaf(a, b, c); }
__device__ __forceinline__ double fma_ct(double a, double b, double c) { return fma(a, b, c); }

// ---------------------------------------------------------------- GEMM kernel (v4, templated)
constexpr int BDX = 16, BDY = 16, NT = BDX * BDY;   // 256 threads, same as v4
constexpr int BK = 16;                               // k-steps per tile, same as v4
constexpr int PAD = 4;                               // smem row padding, same as v4

template <class T, class CT, int TM, int TN, bool SPLIT>
__global__ void __launch_bounds__(NT) k_v5_gemm(pp_gemm_desc d, const T *A, const T *B, void *C,
                                               int splits, int kper, double *P) {
    constexpr int BM = BDY * TM, BN = BDX * TN;
    constexpr int LA = BM * BK / NT, LB = BN * BK / NT;
    __shared__ CT As[BK][BM + PAD];
    __shared__ CT Bs[BK][BN + PAD];
    // split-K (v10): blockIdx.z = batch * splits + split; this block covers k in [kbeg, kend)
    // SPLIT = false compiles exactly the v9 kernel (whole K, direct epilogue)
    int b, sp, kbeg, kend;
    if constexpr (SPLIT) { b = blockIdx.z / splits; sp = blockIdx.z - b * splits; kbeg = sp * kper; kend = min(d.K, kbeg + kper); }
    else                 { b = blockIdx.z; sp = 0; kbeg = 0; kend = d.K; }
    int tx = threadIdx.x, ty = threadIdx.y, tid = ty * BDX + tx;
    int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const T *Ab = A + (int64_t)b * d.strideA;
    const T *Bb = B + (int64_t)b * d.strideB;

    int ai[LA], ak[LA], bj[LB], bk[LB];
#pragma unroll
    for (int t = 0; t < LA; ++t) {
        int e = tid + t * NT;
        if (d.opA == PP_OP_N) { ai[t] = e / BK; ak[t] = e % BK; } else { ak[t] = e / BM; ai[t] = e % BM; }
    }
#pragma unroll
    for (int t = 0; t < LB; ++t) {
        int e = tid + t * NT;
        if (d.opB == PP_OP_N) { bk[t] = e / BN; bj[t] = e % BN; } else { bj[t] = e / BK; bk[t] = e % BK; }
    }

    T ra[LA], rb[LB];                       // prefetch registers (raw input values)
    const T zero = static_cast<T>(0.0f);
    auto load_regs = [&](int k0) {
#pragma unroll
        for (int t = 0; t < LA; ++t) {
            int gi = m0 + ai[t], gk = k0 + ak[t];
            ra[t] = (gi < d.M && gk < kend)
                        ? (d.opA == PP_OP_N ? Ab[(int64_t)gi * d.lda + gk] : Ab[(int64_t)gk * d.lda + gi]) : zero;
        }
#pragma unroll
        for (int t = 0; t < LB; ++t) {
            int gj = n0 + bj[t], gk = k0 + bk[t];
            rb[t] = (gj < d.N && gk < kend)
                        ? (d.opB == PP_OP_N ? Bb[(int64_t)gk * d.ldb + gj] : Bb[(int64_t)gj * d.ldb + gk]) : zero;
        }
    };
    auto store_smem = [&]() {
#pragma unroll
        for (int t = 0; t < LA; ++t) As[ak[t]][ai[t]] = cvt<CT>(ra[t]);
#pragma unroll
        for (int t = 0; t < LB; ++t) Bs[bk[t]][bj[t]] = cvt<CT>(rb[t]);
    };

    CT acc[TM][TN];
#pragma unroll
    for (int p = 0; p < TM; ++p)
#pragma unroll
        for (int q = 0; q < TN; ++q) acc[p][q] = 0;

    load_regs(kbeg);
    store_smem();
    __syncthreads();
    for (int k0 = kbeg; k0 < kend; k0 += BK) {
        bool more = k0 + BK < kend;
        if (more) load_regs(k0 + BK);
#pragma unroll
        for (int k = 0; k < BK; ++k) {
            CT a[TM], bb[TN];
#pragma unroll
            for (int p = 0; p < TM; ++p) a[p] = As[k][ty + BDY * p];
#pragma unroll
            for (int q = 0; q < TN; ++q) bb[q] = Bs[k][tx + BDX * q];
#pragma unroll
            for (int p = 0; p < TM; ++p)
#pragma unroll
                for (int q = 0; q < TN; ++q) acc[p][q] = fma_ct(a[p], bb[q], acc[p][q]);
        }
        __syncthreads();
        if (more) {
            store_smem();
            __syncthreads();
        }
    }

#pragma unroll
    for (int p = 0; p < TM; ++p)
#pragma unroll
        for (int q = 0; q < TN; ++q) {
            int i = m0 + ty + BDY * p, j = n0 + tx + BDX * q;
            if (i >= d.M || j >= d.N) continue;
            if constexpr (SPLIT) {                     // partial result, reduced by k_splitk_reduce
                P[(((int64_t)b * splits + sp) * d.M + i) * d.N + j] = (double)acc[p][q];
                continue;
            }
            int64_t c_idx = (int64_t)b * d.strideC + (int64_t)i * d.ldc + j;
            double r = d.alpha * (double)acc[p][q];
            if (d.beta != 0.0) r += d.beta * load_as_double(C, d.typeC, c_idx);
            store_from_double(C, d.typeC, c_idx, r);
        }
}

// ---------------------------------------------------------------- split-K reduction (v10)
// C = alpha * sum_s P[b][s][i][j] + beta * C, summed in FP64
__global__ void k_splitk_reduce(const double *P, int splits, pp_gemm_desc d, void *C) {
    int64_t total = (int64_t)d.batch * d.M * d.N;
    for (int64_t t = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; t < total; t += (int64_t)gridDim.x * blockDim.x) {
        int64_t mn = (int64_t)d.M * d.N;
        int b = (int)(t / mn);
        int64_t r = t - (int64_t)b * mn;
        int i = (int)(r / d.N), j = (int)(r - (int64_t)i * d.N);
        double v = 0;
        const double *pb = P + (int64_t)b * splits * mn + r;
        for (int s = 0; s < splits; ++s) v += pb[(int64_t)s * mn];
        int64_t c_idx = (int64_t)b * d.strideC + (int64_t)i * d.ldc + j;
        v *= d.alpha;
        if (d.beta != 0.0) v += d.beta * load_as_double(C, d.typeC, c_idx);
        store_from_double(C, d.typeC, c_idx, v);
    }
}

// ---------------------------------------------------------------- range check (FP64 inputs only)
// max |x| and min nonzero |x| over the logical op(X) matrix of every batch.
// Non-negative doubles compare like their bit patterns, so integer atomics work.
__global__ void k_range(const double *X, int R, int Kc, int64_t ld, int64_t stride, int batch,
                        unsigned long long *out_max, unsigned long long *out_minnz) {
    // X is stored as R rows of Kc contiguous elements (row pitch ld): the layout does not matter for max/min.
    unsigned long long mx = 0ull, mn = 0x7FF0000000000000ull;   // mn starts at +inf
    int64_t per = (int64_t)R * Kc, total = per * batch;
    for (int64_t t = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; t < total; t += (int64_t)gridDim.x * blockDim.x) {
        int64_t bb = t / per, r = (t % per) / Kc, c = t % Kc;
        double v = fabs(X[bb * stride + r * ld + c]);
        unsigned long long u = (unsigned long long)__double_as_longlong(v);
        if (u > mx) mx = u;
        if (v != 0.0 && u < mn) mn = u;
    }
    for (int o = 16; o; o >>= 1) {
        unsigned long long a = __shfl_xor_sync(0xffffffff, mx, o), c = __shfl_xor_sync(0xffffffff, mn, o);
        mx = a > mx ? a : mx;
        mn = c < mn ? c : mn;
    }
    if ((threadIdx.x & 31) == 0) { atomicMax(out_max, mx); atomicMin(out_minnz, mn); }
}


// ---------------------------------------------------------------- Tensor Core path: helpers
static inline int64_t rup(int64_t x, int64_t m) { return (x + m - 1) / m * m; }

// max |x| over the stored matrix (rows x cols, row pitch ld) of every batch, as double bits
template <class T>
__global__ void k_absmax(const T *X, int rows, int cols, int64_t ld, int64_t stride, int batch,
                         unsigned long long *out) {
    unsigned long long mx = 0ull;
    int64_t per = (int64_t)rows * cols, total = per * batch;
    for (int64_t t = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; t < total; t += (int64_t)gridDim.x * blockDim.x) {
        int64_t bb = t / per, r = (t % per) / cols, c = t % cols;
        double v = fabs(cvt<double>(X[bb * stride + r * ld + c]));
        unsigned long long u = (unsigned long long)__double_as_longlong(v);
        mx = u > mx ? u : mx;
    }
    for (int o = 16; o; o >>= 1) {
        unsigned long long a = __shfl_xor_sync(0xffffffff, mx, o);
        mx = a > mx ? a : mx;
    }
    if ((threadIdx.x & 31) == 0) atomicMax(out, mx);
}

// power-of-two exponent s such that max|x| * 2^s < 2^14 (0 if there is no scaling)
__device__ __forceinline__ int scale_exp(const unsigned long long *mx_bits) {
    if (!mx_bits) return 0;
    double mx = __longlong_as_double((long long)*mx_bits);
    if (!(mx > 0.0)) return 0;
    int e;
    frexp(mx, &e);                        // mx < 2^e
    return 14 - e;
}

// v15: per-row shift s = 14 - e (max |x| < 2^e in that row); 0 when not scaled / all-zero row
__device__ __forceinline__ int row_shift(const int *exps, int64_t idx) {
    if (!exps) return 0;
    int e = exps[idx];
    return e < -4000 ? 0 : 14 - e;
}

// v16: math type of the helper kernels: double only for FP64 input
template <class T> struct MathT { using type = float; };
template <> struct MathT<double> { using type = double; };
__device__ __forceinline__ float  ldexp_m(float x, int s)  { return ldexpf(x, s); }
__device__ __forceinline__ double ldexp_m(double x, int s) { return ldexp(x, s); }

template <class TO> __device__ __forceinline__ TO to16(float v);
template <> __device__ __forceinline__ __half to16<__half>(float v) { return __float2half_rn(v); }
template <> __device__ __forceinline__ __nv_bfloat16 to16<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }
template <class TO> __device__ __forceinline__ TO to16(double v);
template <> __device__ __forceinline__ __half to16<__half>(double v) { return __double2half(v); }
template <> __device__ __forceinline__ __nv_bfloat16 to16<__nv_bfloat16>(double v) { return __double2bfloat16(v); }

// Pack logical X(r, k) = X[r*sr + k*sk] into out[b][Rp][Kp] (K contiguous, zero padded),
// multiplied by 2^s (s from scale_exp; exact) and rounded to TO.
template <class TI, class TO>
__global__ void k_pack(const TI *X, int R, int K, int64_t sr, int64_t sk, int64_t sbatch,
                       const int *exps, TO *out, int Rp, int Kp) {
    using M = typename MathT<TI>::type;                          // v16
    __shared__ M t[32][33];
    int b = blockIdx.z;
    const TI *Xb = X + (int64_t)b * sbatch;
    int r0 = blockIdx.y * 32, k0 = blockIdx.x * 32, tx = threadIdx.x, ty = threadIdx.y;
    if (sk == 1 || sr != 1) {            // coalesced along k
        for (int i = 0; i < 4; ++i) {
            int r = r0 + ty + 8 * i, k = k0 + tx;
            t[ty + 8 * i][tx] = (r < R && k < K) ? cvt<M>(Xb[(int64_t)r * sr + (int64_t)k * sk]) : M(0);
        }
    } else {                             // coalesced along r
        for (int i = 0; i < 4; ++i) {
            int r = r0 + tx, k = k0 + ty + 8 * i;
            t[tx][ty + 8 * i] = (r < R && k < K) ? cvt<M>(Xb[(int64_t)r * sr + (int64_t)k * sk]) : M(0);
        }
    }
    __syncthreads();
    for (int i = 0; i < 4; ++i) {
        int rr = ty + 8 * i;
        int s = row_shift(exps, (int64_t)b * Rp + r0 + rr);           // v15: per row
        out[(int64_t)b * Rp * Kp + (int64_t)(r0 + rr) * Kp + k0 + tx] = to16<TO>(ldexp_m(t[rr][tx], s));
    }
}

// v14: two FP16 slices of the scaled value: hi = fp16(x), lo = fp16(x - hi).
// out[0][b][Rp][Kp] = hi, out[1][b][Rp][Kp] = lo (slice_elems apart).
template <class TI>
__global__ void k_pack2(const TI *X, int R, int K, int64_t sr, int64_t sk, int64_t sbatch,
                        const int *exps, __half *out, int Rp, int Kp, int64_t slice_elems) {
    using M = typename MathT<TI>::type;                          // v16
    __shared__ M t[32][33];
    int b = blockIdx.z;
    const TI *Xb = X + (int64_t)b * sbatch;
    int r0 = blockIdx.y * 32, k0 = blockIdx.x * 32, tx = threadIdx.x, ty = threadIdx.y;
    if (sk == 1 || sr != 1) {
        for (int i = 0; i < 4; ++i) {
            int r = r0 + ty + 8 * i, k = k0 + tx;
            t[ty + 8 * i][tx] = (r < R && k < K) ? cvt<M>(Xb[(int64_t)r * sr + (int64_t)k * sk]) : M(0);
        }
    } else {
        for (int i = 0; i < 4; ++i) {
            int r = r0 + tx, k = k0 + ty + 8 * i;
            t[tx][ty + 8 * i] = (r < R && k < K) ? cvt<M>(Xb[(int64_t)r * sr + (int64_t)k * sk]) : M(0);
        }
    }
    __syncthreads();
    for (int i = 0; i < 4; ++i) {
        int rr = ty + 8 * i;
        int s = row_shift(exps, (int64_t)b * Rp + r0 + rr);           // v15: per row
        M x = ldexp_m(t[rr][tx], s);                          // exact
        __half hi = to16<__half>(x);
        __half lo = to16<__half>(x - (M)__half2float(hi));    // residual is exact in M
        int64_t idx = (int64_t)b * Rp * Kp + (int64_t)(r0 + rr) * Kp + k0 + tx;
        out[idx] = hi;
        out[idx + slice_elems] = lo;
    }
}

// Tensor Core GEMM on packed operands: main loop from gemm_device.cuh, epilogue here.
// ---- v12 epilogue helpers
__device__ __forceinline__ float pow2f_exact(int s) {          // exact 2^s for s in [-126, 127]
    if (s < -126 || s > 127) return ldexpf(1.0f, s);
    return __int_as_float((127 + s) << 23);
}
__device__ __forceinline__ float load_as_float(const void *p, pp_dtype_t t, int64_t i) {
    switch (t) {
        case PP_FP16: return __half2float(((const __half *)p)[i]);
        case PP_BF16: return __bfloat162float(((const __nv_bfloat16 *)p)[i]);
        default:      return ((const float *)p)[i];
    }
}
__device__ __forceinline__ void store_from_float(void *p, pp_dtype_t t, int64_t i, float v) {
    switch (t) {
        case PP_FP16: ((__half *)p)[i] = __float2half_rn(v); break;
        case PP_BF16: ((__nv_bfloat16 *)p)[i] = __float2bfloat16_rn(v); break;
        default:      ((float *)p)[i] = v; break;
    }
}

// v17: grouped raster. Linear launch order (x fastest) -> groups of PP_SWZ block-rows;
// inside a group, go down the rows first, then to the next column.
#ifndef PP_TC_BIG
#define PP_TC_BIG 1
#endif
#ifndef PP_OZ_BIG
#define PP_OZ_BIG 1
#endif
#ifndef PP_SWZ
#define PP_SWZ 16
#endif
__device__ __forceinline__ void tile_swizzle(int &bm, int &bn) {
    const int gx = gridDim.x, gy = gridDim.y;
    if (PP_SWZ <= 1 || gy <= 1) { bm = blockIdx.y; bn = blockIdx.x; return; }
    const int lin = blockIdx.y * gx + blockIdx.x;
    const int per = PP_SWZ * gx;                 // blocks per group
    const int g = lin / per, first = g * PP_SWZ;
    const int rows = min(gy - first, PP_SWZ);    // last group may be shorter
    const int in = lin - g * per;
    bm = first + in % rows;
    bn = in / rows;
}

template <class T, class Cfg>     // v21: tile config is a template parameter
__global__ void __launch_bounds__(Cfg::THREADS, 1)
k_v6_tc(const __grid_constant__ TcOperands op, pp_gemm_desc d, const int *eA, const int *eB,
        int Mp, int Np, void *C) {
    extern __shared__ __align__(128) char smem[];
    float acc[Cfg::MT][Cfg::NT][4];
    int bm, bn;
    tile_swizzle(bm, bn);                       // v17
    int b = blockIdx.z, m0 = bm * Cfg::BM, n0 = bn * Cfg::BN;
    tc_mainloop<T, Cfg>(acc, smem, op, b, m0, n0, 0, op.npairs * op.kbpp);   // v14: all pairs
    // v15: undo the per-row / per-column pack scaling: value * 2^-(sA_i + sB_j)

    if (d.typeC == PP_FP64) {            // v11 epilogue, unchanged
#pragma unroll
        for (int i = 0; i < Cfg::MT; ++i)
#pragma unroll
            for (int j = 0; j < Cfg::NT; ++j)
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    int gi = m0 + tc_acc_row<Cfg>(i, r), gj = n0 + tc_acc_col<Cfg>(j, r);
                    if (gi >= d.M || gj >= d.N) continue;
                    int64_t c_idx = (int64_t)b * d.strideC + (int64_t)gi * d.ldc + gj;
                    int unscale = -(row_shift(eA, (int64_t)b * Mp + gi) + row_shift(eB, (int64_t)b * Np + gj));
                    double v = d.alpha * ldexp((double)acc[i][j][r], unscale);
                    if (d.beta != 0.0) v += d.beta * load_as_double(C, d.typeC, c_idx);
                    store_from_double(C, d.typeC, c_idx, v);
                }
        return;
    }
    // v12: float epilogue; v15: per-element exact power-of-two unscaling with ldexpf
    const float a = (float)d.alpha;
    const float bt = (float)d.beta;
    const bool scaled = eA != nullptr;
    const bool vec2 = d.typeC == PP_FP32 && d.beta == 0.0 && (d.ldc % 2 == 0) &&
                      (d.strideC % 2 == 0) && (((uintptr_t)C & 7) == 0);
#pragma unroll
    for (int i = 0; i < Cfg::MT; ++i)
#pragma unroll
        for (int j = 0; j < Cfg::NT; ++j)
#pragma unroll
            for (int h = 0; h < 2; ++h) {           // h: upper / lower 8 rows of the 16x8 fragment
                int gi = m0 + tc_acc_row<Cfg>(i, 2 * h), gj = n0 + tc_acc_col<Cfg>(j, 2 * h);   // gj is even
                if (gi >= d.M) continue;
                int64_t c_idx = (int64_t)b * d.strideC + (int64_t)gi * d.ldc + gj;
                float v0 = acc[i][j][2 * h], v1 = acc[i][j][2 * h + 1];
                if (scaled) {
                    int sa = row_shift(eA, (int64_t)b * Mp + gi);
                    v0 = ldexpf(v0, -(sa + row_shift(eB, (int64_t)b * Np + gj)));
                    v1 = ldexpf(v1, -(sa + row_shift(eB, (int64_t)b * Np + gj + 1)));
                }
                v0 *= a; v1 *= a;
                if (vec2 && gj + 1 < d.N) {          // both columns in range: one 8-byte store
                    *reinterpret_cast<float2 *>((float *)C + c_idx) = make_float2(v0, v1);
                    continue;
                }
                if (gj < d.N) {
                    if (d.beta != 0.0) v0 += bt * load_as_float(C, d.typeC, c_idx);
                    store_from_float(C, d.typeC, c_idx, v0);
                }
                if (gj + 1 < d.N) {
                    if (d.beta != 0.0) v1 += bt * load_as_float(C, d.typeC, c_idx + 1);
                    store_from_float(C, d.typeC, c_idx + 1, v1);
                }
            }
}

// ---------------------------------------------------------------- Ozaki path: kernels
__host__ __device__ __forceinline__ int fix_e(int e) { return e < -4000 ? 0 : e; }   // all-zero row

// Per-row exponent of the logical matrix X(r, k) = X[r*sr + k*sk]: max_k |x| < 2^e.
// grid = (ceil(R/32), K chunks, batch); exps must be pre-filled with 0x80808080.
template <class TIN>
__global__ void k_oz_rowexp(const TIN *X, int R, int K, int64_t sr, int64_t sk, int64_t sbatch,
                            int *exps, int Rp, int kchunk, double slack = 1.0) {   // v20: slack
    using M = typename MathT<TIN>::type;                          // v16
    const TIN *Xb = X + (int64_t)blockIdx.z * sbatch;
    int r0 = blockIdx.x * 32;
    int k0 = blockIdx.y * kchunk, k1 = min(K, k0 + kchunk);
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int *eb = exps + (int64_t)blockIdx.z * Rp;
    if (sk == 1) {                       // rows contiguous along k: lanes along k
        for (int rr = 0; rr < 4; ++rr) {
            int r = r0 + warp * 4 + rr;
            if (r >= R) break;
            M m = 0;
            for (int k = k0 + lane; k < k1; k += 32) m = max(m, abs(cvt<M>(Xb[(int64_t)r * sr + k])));
            for (int o = 16; o; o >>= 1) m = max(m, __shfl_xor_sync(0xffffffff, m, o));
            if (lane == 0 && m > 0) { int e; frexp((double)m * slack, &e); atomicMax(eb + r, e); }
        }
    } else {                             // rows contiguous along r: lanes along r
        __shared__ M red[8][32];
        int r = r0 + lane;
        M m = 0;
        if (r < R)
            for (int k = k0 + warp; k < k1; k += 8) m = max(m, abs(cvt<M>(Xb[(int64_t)k * sk + r * sr])));
        red[warp][lane] = m;
        __syncthreads();
        if (warp == 0 && r < R) {
            for (int w = 1; w < 8; ++w) m = max(m, red[w][lane]);
            if (m > 0) { int e; frexp((double)m * slack, &e); atomicMax(eb + r, e); }
        }
    }
}

// Split X(r, k) into S int8 digits: out[s][b][Rp][Kp] (K contiguous, zero padded).
template <class TIN>
__global__ void k_oz_pack(const TIN *X, int R, int K, int64_t sr, int64_t sk, int64_t sbatch,
                          const int *exps, int Rp, int Kp, int S, int8_t *out, int64_t slice_elems, int b8 = 0) {
    __shared__ double t[32][33];
    int b = blockIdx.z;
    const TIN *Xb = X + (int64_t)b * sbatch;
    int r0 = blockIdx.y * 32, k0 = blockIdx.x * 32, tx = threadIdx.x, ty = threadIdx.y;
    if (sk == 1 || sr != 1) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int r = r0 + ty + 8 * i, k = k0 + tx;
            t[ty + 8 * i][tx] = (r < R && k < K) ? cvt<double>(Xb[(int64_t)r * sr + (int64_t)k * sk]) : 0.0;
        }
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int r = r0 + tx, k = k0 + ty + 8 * i;
            t[tx][ty + 8 * i] = (r < R && k < K) ? cvt<double>(Xb[(int64_t)r * sr + (int64_t)k * sk]) : 0.0;
        }
    }
    __syncthreads();
    if (S > 8) {                                         // old path (7S bits do not fit in int64)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int rr = ty + 8 * i, r = r0 + rr, k = k0 + tx;
            int e = fix_e(exps[(int64_t)b * Rp + r]);
            double x = ldexp(t[rr][tx], -e);             // |x| < 1
            int64_t idx = (int64_t)b * Rp * Kp + (int64_t)r * Kp + k;
            for (int sl = 0; sl < S; ++sl) {
                x *= 128.0;                              // exact
                double dg = trunc(x);                    // |dg| <= 127
                x -= dg;                                 // exact
                out[idx + sl * slice_elems] = (int8_t)dg;
            }
        }
        return;
    }
    // v19: thread -> (row rr, 4 consecutive k); 256 threads = 32 rows x 8 groups of 4
    const int tid = ty * 32 + tx, rr = tid >> 3, kq = (tid & 7) * 4, r = r0 + rr;
    const int e = fix_e(exps[(int64_t)b * Rp + r]);
    int8_t *o = out + (int64_t)b * Rp * Kp + (int64_t)r * Kp + k0 + kq;   // 4-byte aligned (Kp % 64 == 0)
    if (b8) {                                            // v20: balanced base-256 digits, S <= 7
        long long q[4];
#pragma unroll
        for (int u = 0; u < 4; ++u)                      // |q| < 2^(8S-1) * 128/129, exact rounding
            q[u] = __double2ll_rn(ldexp(t[rr][kq + u], 8 * S - 1 - e));
        for (int sl = S - 1; sl >= 0; --sl) {            // least significant digit first
            uint32_t w = 0;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                long long d = sl ? ((q[u] + 128) & 255) - 128 : q[u];   // in [-128, 127]
                q[u] = (q[u] - d) >> 8;                  // exact
                w |= (uint32_t)(uint8_t)(int8_t)d << (8 * u);
            }
            *reinterpret_cast<uint32_t *>(o + sl * slice_elems) = w;
        }
        return;
    }
    long long q[4];
#pragma unroll
    for (int u = 0; u < 4; ++u)                          // |q| < 2^(7S) <= 2^56, exact
        q[u] = __double2ll_rz(ldexp(t[rr][kq + u], 7 * S - e));
    for (int sl = S - 1; sl >= 0; --sl) {                // least significant digit first
        uint32_t w = 0;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            long long d = q[u] % 128;                    // sign of q, |d| <= 127
            q[u] /= 128;                                 // exact (q - d is a multiple of 128)
            w |= (uint32_t)(uint8_t)(int8_t)d << (8 * u);
        }
        *reinterpret_cast<uint32_t *>(o + sl * slice_elems) = w;
    }
}

struct OzEpi {
    int Mp, Np, splits;
    double *W;              // [batch][splits][Mp][Np]
    int accumulate;         // 0: W = v, 1: W += v
    int pshift;             // v = int_acc * 2^pshift
};

// One anti-diagonal: exact INT32 GEMM over the pair list, then scaled into FP64 W.
template <class Cfg>     // v18: tile config is a template parameter
__global__ void __launch_bounds__(Cfg::THREADS, 1)
k_oz_gemm(const __grid_constant__ TcOperands op, const __grid_constant__ OzEpi ep, int kb_total) {
    extern __shared__ __align__(128) char smem[];
    int z = blockIdx.z, b = z / ep.splits, sp = z - b * ep.splits;
    int bm, bn;
    tile_swizzle(bm, bn);                       // v17
    int m0 = bm * Cfg::BM, n0 = bn * Cfg::BN;
    int kb0 = (int)((int64_t)kb_total * sp / ep.splits), kb1 = (int)((int64_t)kb_total * (sp + 1) / ep.splits);
    int acc[Cfg::MT][Cfg::NT][4];
    tc_mainloop<int8_t, Cfg>(acc, smem, op, b, m0, n0, kb0, kb1);
    double *Wb = ep.W + ((int64_t)b * ep.splits + sp) * ep.Mp * ep.Np;
    // v18: exact power-of-two scale computed once; the two adjacent columns of a fragment row
    // are written as one double2 (Np is even, column index is even -> 16-byte aligned).
    // The row pointer is computed once per 16-row strip; the asm barrier stops the compiler
    // from hoisting all W loads of the block before the adds (that blew past 128 registers).
    const double scale = ldexp(1.0, ep.pshift);
    const int c0 = n0 + tc_acc_col<Cfg>(0, 0);
#pragma unroll
    for (int i = 0; i < Cfg::MT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            double *row = Wb + (int64_t)(m0 + tc_acc_row<Cfg>(i, 2 * h)) * ep.Np + c0;
            double2 v[Cfg::NT];
#pragma unroll
            for (int j = 0; j < Cfg::NT; ++j)
                v[j] = make_double2((double)acc[i][j][2 * h] * scale, (double)acc[i][j][2 * h + 1] * scale);
            if (ep.accumulate) {
#pragma unroll
                for (int j = 0; j < Cfg::NT; ++j) {
                    double2 o = *reinterpret_cast<const double2 *>(row + j * 8);
                    v[j].x += o.x; v[j].y += o.y;
                }
            }
#pragma unroll
            for (int j = 0; j < Cfg::NT; ++j) *reinterpret_cast<double2 *>(row + j * 8) = v[j];
            asm volatile("" ::: "memory");
        }
}

// C = alpha * 2^(eA_i + eB_j) * sum_splits W + beta * C
__global__ void k_oz_finalize(const double *W, int splits, pp_gemm_desc d, int Mp, int Np,
                              const int *eA, const int *eB, void *C) {
    int64_t total = (int64_t)d.batch * d.M * d.N;
    for (int64_t t = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; t < total; t += (int64_t)gridDim.x * blockDim.x) {
        int j = (int)(t % d.N);
        int64_t q = t / d.N;
        int i = (int)(q % d.M), b = (int)(q / d.M);
        double v = 0;
        for (int s = 0; s < splits; ++s) v += W[(((int64_t)b * splits + s) * Mp + i) * Np + j];
        v = d.alpha * ldexp(v, fix_e(eA[(int64_t)b * Mp + i]) + fix_e(eB[(int64_t)b * Np + j]));
        int64_t ci = (int64_t)b * d.strideC + (int64_t)i * d.ldc + j;
        if (d.beta != 0.0) v += d.beta * load_as_double(C, d.typeC, ci);
        store_from_double(C, d.typeC, ci, v);
    }
}

// ---------------------------------------------------------------- host: workspace
static char *g_ws = nullptr;
static size_t g_ws_cap = 0;
static const size_t WS_LIMIT = (size_t)3500 << 20;
static char *ws_reserve(size_t bytes) {
    if (bytes > WS_LIMIT) return nullptr;
    if (bytes <= g_ws_cap) return g_ws;
    if (g_ws) cudaFree(g_ws);
    g_ws = nullptr; g_ws_cap = 0;
    if (cudaMalloc(&g_ws, bytes) != cudaSuccess) { cudaGetLastError(); return nullptr; }
    g_ws_cap = bytes;
    return g_ws;
}

// ---------------------------------------------------------------- host: dispatcher
enum Path { PATH_FP32 = 0, PATH_FP64 = 1, PATH_TC = 2, PATH_OZAKI = 3, PATH_TC2 = 4 };
static const char *path_name[] = {"fp32-simt", "fp64-simt", "tensor-core", "ozaki-int8", "tensor-core-x2"};
static int g_oz_S = 0;          // digits chosen for the Ozaki path
static int g_oz_b8 = 0;         // v20: 1 = 8-bit balanced digits
static int g_num_sms = 170;
static const double SAFETY = 0.5;            // a path is allowed if err_est <= SAFETY * tol
static const double ACC_C = 0.5;             // calibrated FP32-accumulation factor (see header)
static unsigned long long *g_range = nullptr; // [0] max, [1] min-nonzero (v5 check); [2] maxA, [3] maxB (TC scale)
static int g_debug = 0;
static const char *g_force = nullptr;

static bool fp64_fits_fp32(const pp_gemm_desc &d, const void *A, const void *B, cudaStream_t st) {
    unsigned long long init[2] = {0ull, 0x7FF0000000000000ull};
    cudaMemcpyAsync(g_range, init, sizeof(init), cudaMemcpyHostToDevice, st);
    int ra = d.opA == PP_OP_N ? d.M : d.K, ca = d.opA == PP_OP_N ? d.K : d.M;
    int rb = d.opB == PP_OP_N ? d.K : d.N, cb = d.opB == PP_OP_N ? d.N : d.K;
    k_range<<<1024, 256, 0, st>>>((const double *)A, ra, ca, d.lda, d.strideA, d.batch, g_range, g_range + 1);
    k_range<<<1024, 256, 0, st>>>((const double *)B, rb, cb, d.ldb, d.strideB, d.batch, g_range, g_range + 1);
    unsigned long long res[2];
    cudaMemcpyAsync(res, g_range, sizeof(res), cudaMemcpyDeviceToHost, st);
    cudaStreamSynchronize(st);
    double mx, mn;
    memcpy(&mx, &res[0], 8);
    memcpy(&mn, &res[1], 8);
    return mx < 1e37 && (mn == INFINITY || mn > 1e-30);
}

// split-K plan of the SIMT kernel (v10/v11): used by the dispatcher and the launcher
static void simt_split_plan(const pp_gemm_desc &d, int BM, int BN, int *splits_out, int *kper_out) {
    const int64_t tiles = (int64_t)((d.N + BN - 1) / BN) * ((d.M + BM - 1) / BM) * d.batch;
    int splits = 1;
    if (tiles * 4 < g_num_sms)                        // v11: only when the GPU would be mostly idle
        splits = (int)std::min<int64_t>((2LL * g_num_sms + tiles - 1) / tiles, std::max(1, d.K / 256));
    while (splits > 1 && (int64_t)d.batch * splits > 65535) --splits;
    int kper = d.K;
    if (splits > 1) {
        kper = (int)(((d.K + splits - 1) / splits + BK - 1) / BK * BK);   // multiple of BK
        splits = (d.K + kper - 1) / kper;                                   // no empty split
    }
    *splits_out = splits;
    *kper_out = kper;
}

static const double OZ_C = 1.0;              // calibrated Ozaki error factor, no sqrt(K) (see header)
static const double TC_C = 0.1;              // calibrated FP16-rounding factor of the TC path (see header)
// v20: bits = 7S for 7-bit truncated digits, 8S for 8-bit round-to-nearest digits
// (8S-1 kept bits + half-ulp rounding = same bound as 8S truncated bits)
static double ozaki_est(int K, int S, int b8 = 0) { (void)K; return OZ_C * (S + 1) * std::ldexp(1.0, 3 - (b8 ? 8 : 7) * S); }

static Path choose_path(const pp_gemm_desc &d, const void *A, const void *B, cudaStream_t st, double *est_out) {
    bool in16 = d.typeAB == PP_FP16 || d.typeAB == PP_BF16;
    double acc_err = ACC_C * std::sqrt((double)d.K) * std::ldexp(1.0, -24);   // FP32 accumulation (calibrated, v6)
    double est_tc = in16 ? acc_err : TC_C * 2 * std::ldexp(1.0, -11) + acc_err;   // + FP16 rounding (calibrated, v9)
    int sp32, kper32;                                                         // v11: FP32 SIMT chain length
    simt_split_plan(d, BDY * 8, BDX * 8, &sp32, &kper32);
    double acc_err32 = ACC_C * std::sqrt((double)kper32) * std::ldexp(1.0, -24);
    double est_32 = acc_err32 + (d.typeAB == PP_FP64 ? 2 * std::ldexp(1.0, -24) : 0.0);
    double est_tc2 = TC_C * 3 * std::ldexp(1.0, -22) + acc_err;              // v14: hi/lo slices
    double lim = SAFETY * d.tol;
    if (g_force) {
        if (!strncmp(g_force, "ozaki", 5)) {
            g_oz_S = std::max(2, std::min(10, atoi(g_force + 5) ? atoi(g_force + 5) : 8));
            g_oz_b8 = g_oz_S <= 7;
            *est_out = ozaki_est(d.K, g_oz_S, g_oz_b8);
            return PATH_OZAKI;
        }
        if (!strcmp(g_force, "tc2")) { *est_out = est_tc2; return PATH_TC2; }
        Path p = !strcmp(g_force, "fp64") ? PATH_FP64 : (!strcmp(g_force, "fp32") ? PATH_FP32 : PATH_TC);
        *est_out = p == PATH_TC ? est_tc : (p == PATH_FP32 ? est_32 : 0.0);
        return p;
    }
    if (est_tc <= lim) { *est_out = est_tc; return PATH_TC; }
    // v14: two FP16 slices on Tensor Cores (compute-bound shapes only)
    if (!in16 && d.M >= 1024 && d.N >= 1024 && est_tc2 <= lim) { *est_out = est_tc2; return PATH_TC2; }
    if (!in16 && est_32 <= lim && (d.typeAB == PP_FP32 || fp64_fits_fp32(d, A, B, st))) {
        *est_out = est_32;
        return PATH_FP32;
    }
    // new in v7: Ozaki on INT8 Tensor Cores (needs tiles big enough to be worth packing)
    if (d.M >= 64 && d.N >= 64) {
        for (int S = 2; S <= 7; ++S)          // v20: 8-bit digits first
            if (ozaki_est(d.K, S, 1) <= lim) { g_oz_S = S; g_oz_b8 = 1; *est_out = ozaki_est(d.K, S, 1); return PATH_OZAKI; }
        for (int S = 8; S <= 10; ++S)
            if (ozaki_est(d.K, S) <= lim) { g_oz_S = S; g_oz_b8 = 0; *est_out = ozaki_est(d.K, S); return PATH_OZAKI; }
    }
    *est_out = 0.0;
    return PATH_FP64;
}

// Ozaki path. Returns false if the workspace is not available (caller falls back to FP64 SIMT).
template <class TIN>
static bool run_ozaki(const pp_gemm_desc &d, int S, int b8, const void *A, const void *B, void *C, cudaStream_t st) {
    // v18: big 256x128 tiles only if there are enough of them (>= 2 waves without split-K)
    const int64_t big_tiles = (int64_t)rup(d.M, TcConfigBig::BM) / TcConfigBig::BM *
                              (rup(d.N, TcConfigBig::BN) / TcConfigBig::BN) * d.batch;
    const bool big = PP_OZ_BIG && big_tiles >= 2LL * g_num_sms;
    const int BMo = big ? TcConfigBig::BM : TcConfig::BM, BNo = big ? TcConfigBig::BN : TcConfig::BN;
    const int Mp = (int)rup(d.M, BMo), Np = (int)rup(d.N, BNo), Kp = (int)rup(d.K, 64);
    const int kbpp = Kp / TcConfig::BKB;                  // k-blocks (64 int8) per digit pair (same BKB in both configs)
    const int64_t tiles = (int64_t)(Mp / BMo) * (Np / BNo) * d.batch;
    // splits: enough blocks to fill the GPU, and INT32-safe (<= 2080 k-blocks = 133120 products per sum)
    int splits = 1;
    if (tiles < 2LL * g_num_sms) splits = (int)std::min<int64_t>(16, (2LL * g_num_sms + tiles - 1) / tiles);
    splits = std::max(1, std::min(splits, kbpp / 8));
    const int kmax = b8 ? 2040 : 2080;                   // v20: |d| <= 128 -> 2040*64*128*128 < 2^31
    splits = std::max(splits, (S * kbpp + kmax - 1) / kmax);
    if ((int64_t)d.batch * splits > 65535) return false;

    const int64_t slA = (int64_t)d.batch * Mp * Kp, slB = (int64_t)d.batch * Np * Kp;   // elements per digit slice
    size_t oA = 0, oB = oA + rup(S * slA, 256), oEA = oB + rup(S * slB, 256);
    size_t oEB = oEA + rup((size_t)d.batch * Mp * 4, 256), oW = oEB + rup((size_t)d.batch * Np * 4, 256);
    size_t need = oW + (size_t)d.batch * splits * Mp * Np * 8;
    char *ws = ws_reserve(need);
    if (!ws) return false;
    int8_t *dA = (int8_t *)(ws + oA), *dB = (int8_t *)(ws + oB);
    int *eA = (int *)(ws + oEA), *eB = (int *)(ws + oEB);
    double *W = (double *)(ws + oW);

    // 1. exponents
    int64_t asr = d.opA == PP_OP_N ? d.lda : 1, ask = d.opA == PP_OP_N ? 1 : d.lda;
    int64_t bsr = d.opB == PP_OP_N ? 1 : d.ldb, bsk = d.opB == PP_OP_N ? d.ldb : 1;
    cudaMemsetAsync(eA, 0x80, (size_t)d.batch * Mp * 4, st);
    cudaMemsetAsync(eB, 0x80, (size_t)d.batch * Np * 4, st);
    const int kchunk = 4096;
    k_oz_rowexp<TIN><<<dim3((d.M + 31) / 32, (d.K + kchunk - 1) / kchunk, d.batch), 256, 0, st>>>(
        (const TIN *)A, d.M, d.K, asr, ask, d.strideA, eA, Mp, kchunk, b8 ? 129.0 / 128.0 : 1.0);
    k_oz_rowexp<TIN><<<dim3((d.N + 31) / 32, (d.K + kchunk - 1) / kchunk, d.batch), 256, 0, st>>>(
        (const TIN *)B, d.N, d.K, bsr, bsk, d.strideB, eB, Np, kchunk, b8 ? 129.0 / 128.0 : 1.0);
    // 2. digits
    k_oz_pack<TIN><<<dim3(Kp / 32, Mp / 32, d.batch), dim3(32, 8), 0, st>>>(
        (const TIN *)A, d.M, d.K, asr, ask, d.strideA, eA, Mp, Kp, S, dA, slA, b8);
    k_oz_pack<TIN><<<dim3(Kp / 32, Np / 32, d.batch), dim3(32, 8), 0, st>>>(
        (const TIN *)B, d.N, d.K, bsr, bsk, d.strideB, eB, Np, Kp, S, dB, slB, b8);
    // 3. one INT8 GEMM per anti-diagonal dd: pairs (s, dd - s), weight 2^(-7(dd+2))
    TcOperands op = {};
    op.A = (const char *)dA; op.B = (const char *)dB;
    op.pitchA = op.pitchB = Kp;                           // bytes
    op.sliceA = slA; op.sliceB = slB;
    op.batchA = (int64_t)Mp * Kp; op.batchB = (int64_t)Np * Kp;
    op.kbpp = kbpp;
    OzEpi ep = {Mp, Np, splits, W, 0, 0};
    for (int dd = 0; dd < S; ++dd) {
        op.npairs = dd + 1;
        for (int sl = 0; sl <= dd; ++sl) { op.pa[sl] = (unsigned char)sl; op.pb[sl] = (unsigned char)(dd - sl); }
        ep.accumulate = dd > 0;
        ep.pshift = b8 ? 2 - 8 * (dd + 2) : -7 * (dd + 2);   // v20: x = 2^e * sum d_s 2^(1-8(s+1))
        if (big)
            k_oz_gemm<TcConfigBig><<<dim3(Np / TcConfigBig::BN, Mp / TcConfigBig::BM, d.batch * splits),
                                     TcConfigBig::THREADS, TcConfigBig::SMEM_BYTES, st>>>(op, ep, op.npairs * kbpp);
        else
            k_oz_gemm<TcConfig><<<dim3(Np / TcConfig::BN, Mp / TcConfig::BM, d.batch * splits),
                                  TcConfig::THREADS, TcConfig::SMEM_BYTES, st>>>(op, ep, op.npairs * kbpp);
    }
    // 4. combine
    int64_t total = (int64_t)d.batch * d.M * d.N;
    int blocks = (int)std::min<int64_t>((total + 255) / 256, 32LL * g_num_sms);
    k_oz_finalize<<<blocks, 256, 0, st>>>(W, splits, d, Mp, Np, eA, eB, C);
    return true;
}

template <class T, class CT, int TM, int TN>
static void launch_simt(const pp_gemm_desc &d, const void *A, const void *B, void *C, cudaStream_t st) {
    constexpr int BM = BDY * TM, BN = BDX * TN;
    dim3 block(BDX, BDY);
    const int64_t tiles = (int64_t)((d.N + BN - 1) / BN) * ((d.M + BM - 1) / BM) * d.batch;
    int splits, kper;
    simt_split_plan(d, BM, BN, &splits, &kper);          // same plan as the dispatcher used
    double *P = nullptr;
    if (splits > 1) {
        P = (double *)ws_reserve((size_t)d.batch * splits * d.M * d.N * sizeof(double));
        if (!P) { splits = 1; kper = d.K; }
    }
    if (g_debug && sizeof(CT) == 8)
        fprintf(stderr, "[pp_gemm]   fp64 tile %d x %d (%d x %d per thread)\n", BM, BN, TM, TN);
    if (g_debug && splits > 1)
        fprintf(stderr, "[pp_gemm]   split-K: %d splits of %d k-steps (tiles=%lld)\n", splits, kper, (long long)tiles);
    dim3 grid((d.N + BN - 1) / BN, (d.M + BM - 1) / BM, d.batch * splits);
    if (splits > 1) k_v5_gemm<T, CT, TM, TN, true><<<grid, block, 0, st>>>(d, (const T *)A, (const T *)B, C, splits, kper, P);
    else            k_v5_gemm<T, CT, TM, TN, false><<<grid, block, 0, st>>>(d, (const T *)A, (const T *)B, C, 1, d.K, nullptr);
    if (splits > 1) {
        int64_t total = (int64_t)d.batch * d.M * d.N;
        int blocks = (int)std::min<int64_t>((total + 255) / 256, 32LL * g_num_sms);
        k_splitk_reduce<<<blocks, 256, 0, st>>>(P, splits, d, C);
    }
}

// v21: big tile only if there are >= 2 waves of 256x128 tiles
static bool tc_use_big(const pp_gemm_desc &d) {
    int64_t t = (int64_t)rup(d.M, TcConfigBig::BM) / TcConfigBig::BM * (rup(d.N, TcConfigBig::BN) / TcConfigBig::BN) * d.batch;
    return PP_TC_BIG && t >= 2LL * g_num_sms;
}
template <class T>
static void launch_tc(bool big, const TcOperands &op, const pp_gemm_desc &d, const int *eA, const int *eB,
                      int Mp, int Np, void *C, cudaStream_t st) {
    if (big)
        k_v6_tc<T, TcConfigBig><<<dim3(Np / TcConfigBig::BN, Mp / TcConfigBig::BM, d.batch), TcConfigBig::THREADS,
                                  TcConfigBig::SMEM_BYTES, st>>>(op, d, eA, eB, Mp, Np, C);
    else
        k_v6_tc<T, TcConfig><<<dim3(Np / TcConfig::BN, Mp / TcConfig::BM, d.batch), TcConfig::THREADS,
                               TcConfig::SMEM_BYTES, st>>>(op, d, eA, eB, Mp, Np, C);
}

// Returns false if the workspace is not available (caller falls back to SIMT).
// v14: FP32-level GEMM as 3 FP16 Tensor Core products (Ahi Bhi + Ahi Blo + Alo Bhi).
template <class TI>
static bool run_tc2(const pp_gemm_desc &d, const void *A, const void *B, void *C, cudaStream_t st) {
    const bool big = tc_use_big(d);                         // v21
    const int Mp = (int)rup(d.M, big ? TcConfigBig::BM : 128), Np = (int)rup(d.N, 128), Kp = (int)rup(d.K, 32);
    const int64_t slA = (int64_t)d.batch * Mp * Kp, slB = (int64_t)d.batch * Np * Kp;   // elements per slice
    size_t oE = (size_t)2 * (slA + slB) * sizeof(__half);
    oE = (oE + 255) / 256 * 256;
    char *ws = ws_reserve(oE + (size_t)d.batch * (Mp + Np) * sizeof(int));
    if (!ws) return false;
    __half *Ap = (__half *)ws, *Bp = Ap + 2 * slA;
    int *eA = (int *)(ws + oE), *eB = eA + (size_t)d.batch * Mp;
    int64_t asr = d.opA == PP_OP_N ? d.lda : 1, ask = d.opA == PP_OP_N ? 1 : d.lda;
    int64_t bsr = d.opB == PP_OP_N ? 1 : d.ldb, bsk = d.opB == PP_OP_N ? d.ldb : 1;
    // v15: per-row exponents of op(A) and per-column exponents of op(B)
    cudaMemsetAsync(eA, 0x80, (size_t)d.batch * (Mp + Np) * sizeof(int), st);
    const int kchunk = 4096;
    k_oz_rowexp<TI><<<dim3((d.M + 31) / 32, (d.K + kchunk - 1) / kchunk, d.batch), 256, 0, st>>>(
        (const TI *)A, d.M, d.K, asr, ask, d.strideA, eA, Mp, kchunk);
    k_oz_rowexp<TI><<<dim3((d.N + 31) / 32, (d.K + kchunk - 1) / kchunk, d.batch), 256, 0, st>>>(
        (const TI *)B, d.N, d.K, bsr, bsk, d.strideB, eB, Np, kchunk);
    k_pack2<TI><<<dim3(Kp / 32, Mp / 32, d.batch), dim3(32, 8), 0, st>>>(
        (const TI *)A, d.M, d.K, asr, ask, d.strideA, eA, Ap, Mp, Kp, slA);
    k_pack2<TI><<<dim3(Kp / 32, Np / 32, d.batch), dim3(32, 8), 0, st>>>(
        (const TI *)B, d.N, d.K, bsr, bsk, d.strideB, eB, Bp, Np, Kp, slB);

    TcOperands op = {};
    op.A = (const char *)Ap; op.B = (const char *)Bp;
    op.pitchA = op.pitchB = (int64_t)Kp * 2;
    op.sliceA = slA * 2; op.sliceB = slB * 2;               // bytes between hi and lo
    op.batchA = (int64_t)Mp * Kp * 2; op.batchB = (int64_t)Np * Kp * 2;
    op.kbpp = Kp * 2 / TcConfig::BKB;
    op.npairs = 3;                                          // small terms first, then hi*hi
    op.pa[0] = 1; op.pb[0] = 0;                             // Alo * Bhi
    op.pa[1] = 0; op.pb[1] = 1;                             // Ahi * Blo
    op.pa[2] = 0; op.pb[2] = 0;                             // Ahi * Bhi
    launch_tc<__half>(big, op, d, eA, eB, Mp, Np, C, st);   // v21
    return true;
}

// v16: can tc_mainloop read this 16-bit operand in place (logical rows R, K contiguous)?
static bool usable_in_place(const void *p, bool k_contig, int R, int K, int64_t ld, int64_t stride, int batch,
                            int rmul = 128) {      // v21: rows must be a multiple of the block tile
    return k_contig && R % rmul == 0 && K % 32 == 0 && ld % 8 == 0 &&
           (batch == 1 || stride % 8 == 0) && ((uintptr_t)p % 16 == 0);
}
static int g_last_packed = 0;   // debug: bit 0 = A packed, bit 1 = B packed

template <class TI, class TO>
static bool run_tc(const pp_gemm_desc &d, const void *A, const void *B, void *C, cudaStream_t st) {
    const bool big = tc_use_big(d);                                  // v21
    const int BMo = big ? TcConfigBig::BM : 128;
    const int Mp = (int)rup(d.M, BMo), Np = (int)rup(d.N, 128), Kp = (int)rup(d.K, 32);
    const bool scaled = !(std::is_same<TI, TO>::value);              // FP32/FP64 -> FP16
    const bool directA = !scaled && usable_in_place(A, d.opA == PP_OP_N, d.M, d.K, d.lda, d.strideA, d.batch, BMo);
    const bool directB = !scaled && usable_in_place(B, d.opB == PP_OP_T, d.N, d.K, d.ldb, d.strideB, d.batch);
    g_last_packed = (directA ? 0 : 1) | (directB ? 0 : 2);
    const int64_t bA = directA ? 0 : (int64_t)Mp * Kp, bB = directB ? 0 : (int64_t)Np * Kp;   // packed elems per batch
    size_t oE = (size_t)d.batch * (bA + bB) * sizeof(TO);
    oE = (oE + 255) / 256 * 256;
    size_t need = oE + (scaled ? (size_t)d.batch * (Mp + Np) * sizeof(int) : 0);
    char *ws = need ? ws_reserve(need) : nullptr;
    if (need && !ws) return false;
    TO *Ap = (TO *)ws, *Bp = (TO *)ws + (size_t)d.batch * bA;
    int64_t asr = d.opA == PP_OP_N ? d.lda : 1, ask = d.opA == PP_OP_N ? 1 : d.lda;
    int64_t bsr = d.opB == PP_OP_N ? 1 : d.ldb, bsk = d.opB == PP_OP_N ? d.ldb : 1;
    int *eA = nullptr, *eB = nullptr;
    if (scaled) {                                                    // v15: per-row exponents
        eA = (int *)(ws + oE); eB = eA + (size_t)d.batch * Mp;
        cudaMemsetAsync(eA, 0x80, (size_t)d.batch * (Mp + Np) * sizeof(int), st);
        const int kchunk = 4096;
        k_oz_rowexp<TI><<<dim3((d.M + 31) / 32, (d.K + kchunk - 1) / kchunk, d.batch), 256, 0, st>>>(
            (const TI *)A, d.M, d.K, asr, ask, d.strideA, eA, Mp, kchunk);
        k_oz_rowexp<TI><<<dim3((d.N + 31) / 32, (d.K + kchunk - 1) / kchunk, d.batch), 256, 0, st>>>(
            (const TI *)B, d.N, d.K, bsr, bsk, d.strideB, eB, Np, kchunk);
    }
    if (!directA)
        k_pack<TI, TO><<<dim3(Kp / 32, Mp / 32, d.batch), dim3(32, 8), 0, st>>>(
            (const TI *)A, d.M, d.K, asr, ask, d.strideA, eA, Ap, Mp, Kp);
    if (!directB)
        k_pack<TI, TO><<<dim3(Kp / 32, Np / 32, d.batch), dim3(32, 8), 0, st>>>(
            (const TI *)B, d.N, d.K, bsr, bsk, d.strideB, eB, Bp, Np, Kp);

    TcOperands op = {};
    if (directA) { op.A = (const char *)A;  op.pitchA = d.lda * sizeof(TO); op.batchA = d.strideA * sizeof(TO); }
    else         { op.A = (const char *)Ap; op.pitchA = (int64_t)Kp * sizeof(TO); op.batchA = bA * sizeof(TO); }
    if (directB) { op.B = (const char *)B;  op.pitchB = d.ldb * sizeof(TO); op.batchB = d.strideB * sizeof(TO); }
    else         { op.B = (const char *)Bp; op.pitchB = (int64_t)Kp * sizeof(TO); op.batchB = bB * sizeof(TO); }
    op.kbpp = (int)((int64_t)Kp * sizeof(TO) / TcConfig::BKB);
    op.npairs = 1;
    launch_tc<TO>(big, op, d, eA, eB, Mp, Np, C, st);              // v21
    return true;
}

template <class T>
static void run_simt(Path p, const pp_gemm_desc &d, const void *A, const void *B, void *C, cudaStream_t st) {
    if (p == PATH_FP32)  launch_simt<T, float, 8, 8>(d, A, B, C, st);
    else if (d.N <= 16)  launch_simt<T, double, 4, 1>(d, A, B, C, st);   // v13: 64 x 16 tile
    else if (d.M <= 16)  launch_simt<T, double, 1, 4>(d, A, B, C, st);   // v13: 16 x 64 tile
    else                 launch_simt<T, double, 4, 4>(d, A, B, C, st);
}

extern "C" int pp_gemm_init(void) {
    const char *dbg = getenv("PP_GEMM_DEBUG");
    g_debug = dbg && atoi(dbg) != 0;
    g_force = getenv("PP_GEMM_FORCE");
    if (!g_range && cudaMalloc(&g_range, 4 * sizeof(unsigned long long)) != cudaSuccess) return 1;
    cudaFuncSetAttribute(k_oz_gemm<TcConfig>, cudaFuncAttributeMaxDynamicSharedMemorySize, TcConfig::SMEM_BYTES);
    cudaFuncSetAttribute(k_oz_gemm<TcConfigBig>, cudaFuncAttributeMaxDynamicSharedMemorySize, TcConfigBig::SMEM_BYTES);
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&g_num_sms, cudaDevAttrMultiProcessorCount, dev);
    cudaFuncSetAttribute(k_v6_tc<__half, TcConfig>, cudaFuncAttributeMaxDynamicSharedMemorySize, TcConfig::SMEM_BYTES);
    cudaFuncSetAttribute(k_v6_tc<__nv_bfloat16, TcConfig>, cudaFuncAttributeMaxDynamicSharedMemorySize, TcConfig::SMEM_BYTES);
    cudaFuncSetAttribute(k_v6_tc<__half, TcConfigBig>, cudaFuncAttributeMaxDynamicSharedMemorySize, TcConfigBig::SMEM_BYTES);
    cudaFuncSetAttribute(k_v6_tc<__nv_bfloat16, TcConfigBig>, cudaFuncAttributeMaxDynamicSharedMemorySize, TcConfigBig::SMEM_BYTES);
    return 0;
}

extern "C" int pp_gemm(const pp_gemm_desc *desc, const void *A, const void *B, void *C, cudaStream_t stream) {
    pp_gemm_desc d = *desc;
    if (d.batch <= 1) { d.batch = 1; d.strideA = d.strideB = d.strideC = 0; }
    if (!g_range && pp_gemm_init() != 0) return 1;
    double est;
    Path p = choose_path(d, A, B, stream, &est);
    if (p == PATH_TC) {
        bool ok = false;
        switch (d.typeAB) {
            case PP_FP16: ok = run_tc<__half, __half>(d, A, B, C, stream); break;
            case PP_BF16: ok = run_tc<__nv_bfloat16, __nv_bfloat16>(d, A, B, C, stream); break;
            case PP_FP32: ok = run_tc<float, __half>(d, A, B, C, stream); break;
            default:      ok = run_tc<double, __half>(d, A, B, C, stream); break;
        }
        if (!ok) p = (d.typeAB == PP_FP64) ? PATH_FP64 : PATH_FP32;   // no workspace: SIMT fallback
    }
    if (p == PATH_TC2) {
        bool ok = false;
        switch (d.typeAB) {
            case PP_FP32: ok = run_tc2<float>(d, A, B, C, stream); break;
            case PP_FP64: ok = run_tc2<double>(d, A, B, C, stream); break;
            case PP_FP16: ok = run_tc2<__half>(d, A, B, C, stream); break;
            default:      ok = run_tc2<__nv_bfloat16>(d, A, B, C, stream); break;
        }
        if (!ok) p = (d.typeAB == PP_FP64) ? PATH_FP64 : PATH_FP32;   // no workspace: SIMT fallback
    }
    if (p == PATH_OZAKI) {
        bool ok = false;
        switch (d.typeAB) {
            case PP_FP16: ok = run_ozaki<__half>(d, g_oz_S, g_oz_b8, A, B, C, stream); break;
            case PP_BF16: ok = run_ozaki<__nv_bfloat16>(d, g_oz_S, g_oz_b8, A, B, C, stream); break;
            case PP_FP32: ok = run_ozaki<float>(d, g_oz_S, g_oz_b8, A, B, C, stream); break;
            default:      ok = run_ozaki<double>(d, g_oz_S, g_oz_b8, A, B, C, stream); break;
        }
        if (!ok) p = PATH_FP64;                                          // no workspace: FP64 fallback
    }
    if (g_debug)
        fprintf(stderr, "[pp_gemm] M=%d N=%d K=%d batch=%d typeAB=%d typeC=%d tol=%.1e est=%.1e -> %s\n",
                d.M, d.N, d.K, d.batch, d.typeAB, d.typeC, d.tol, est, path_name[p]);
    if (g_debug && p == PATH_TC)
        fprintf(stderr, "[pp_gemm]   pack: %s\n", g_last_packed == 3 ? "A, B" : g_last_packed == 1 ? "A only" :
                                                  g_last_packed == 2 ? "B only" : "none (both in place)");
    if (g_debug && p == PATH_OZAKI) fprintf(stderr, "[pp_gemm]   ozaki digits S=%d %s (%d INT8 products)\n", g_oz_S, g_oz_b8 ? "8-bit" : "7-bit", g_oz_S * (g_oz_S + 1) / 2);
    if (p == PATH_FP32 || p == PATH_FP64) {
        switch (d.typeAB) {
            case PP_FP16: run_simt<__half>(p, d, A, B, C, stream); break;
            case PP_BF16: run_simt<__nv_bfloat16>(p, d, A, B, C, stream); break;
            case PP_FP32: run_simt<float>(p, d, A, B, C, stream); break;
            default:      run_simt<double>(p, d, A, B, C, stream); break;
        }
    }
    return cudaGetLastError() == cudaSuccess ? 0 : 1;
}

extern "C" void pp_gemm_finalize(void) {
    if (g_range) cudaFree(g_range);
    if (g_ws) cudaFree(g_ws);
    g_range = nullptr; g_ws = nullptr; g_ws_cap = 0;
}