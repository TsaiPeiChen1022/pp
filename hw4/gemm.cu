// gemm.cu -- STEP v6: v5 + calibrated error model in the dispatcher
//
// Everything is identical to v5 except how the FP32-accumulation error is estimated.
//   v5: acc_err = sqrt(K) * 2^-23                 (worst-case style bound)
//   v6: acc_err = ACC_C * sqrt(K) * 2^-24, ACC_C = 0.5   (calibrated)
// Measured in v4/v5, err / (sqrt(K) * 2^-24):
//   a01 FP32 SIMT 0.048, a10 FP32 SIMT 0.032, a01 Tensor Core 0.112
// so v5's bound (factor 2) was 18-60x above reality; ACC_C = 0.5 keeps ~4.5x margin
// above the largest measured ratio, and the comparison is still with SAFETY * tol.
// The FP16-rounding term of the Tensor Core path (2 * 2^-11) is NOT changed:
// a10 forced onto that path really failed (err 1.25e-5 > tol 1e-5).
// Effect: FP32-level cases (e.g. a10: FP32, tol 1e-5, K 16384) take the FP32 SIMT
// path instead of falling back to FP64.
//
// Paths (choose the first whose estimate <= SAFETY * tol):
//   inputs FP16/BF16 : PATH_TC (exact inputs)  err ~ acc_err
//                      else PATH_FP64
//   inputs FP32/FP64 : PATH_TC (to FP16)       err ~ 2*2^-11 + acc_err
//                      PATH_FP32 (v4 kernel)   err ~ acc_err (+ 2*2^-24 for FP64 inputs,
//                                              FP64 also needs the range check)
//                      PATH_FP64
// PP_GEMM_DEBUG=1 prints the choice; PP_GEMM_FORCE=tc|fp32|fp64 overrides it.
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

template <class T, class CT, int TM, int TN>
__global__ void __launch_bounds__(NT) k_v5_gemm(pp_gemm_desc d, const T *A, const T *B, void *C) {
    constexpr int BM = BDY * TM, BN = BDX * TN;
    constexpr int LA = BM * BK / NT, LB = BN * BK / NT;
    __shared__ CT As[BK][BM + PAD];
    __shared__ CT Bs[BK][BN + PAD];
    int tx = threadIdx.x, ty = threadIdx.y, tid = ty * BDX + tx, b = blockIdx.z;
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
            ra[t] = (gi < d.M && gk < d.K)
                        ? (d.opA == PP_OP_N ? Ab[(int64_t)gi * d.lda + gk] : Ab[(int64_t)gk * d.lda + gi]) : zero;
        }
#pragma unroll
        for (int t = 0; t < LB; ++t) {
            int gj = n0 + bj[t], gk = k0 + bk[t];
            rb[t] = (gj < d.N && gk < d.K)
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

    load_regs(0);
    store_smem();
    __syncthreads();
    for (int k0 = 0; k0 < d.K; k0 += BK) {
        bool more = k0 + BK < d.K;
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
            int64_t c_idx = (int64_t)b * d.strideC + (int64_t)i * d.ldc + j;
            double r = d.alpha * (double)acc[p][q];
            if (d.beta != 0.0) r += d.beta * load_as_double(C, d.typeC, c_idx);
            store_from_double(C, d.typeC, c_idx, r);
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

template <class TO> __device__ __forceinline__ TO to16(double v);
template <> __device__ __forceinline__ __half to16<__half>(double v) { return __double2half(v); }
template <> __device__ __forceinline__ __nv_bfloat16 to16<__nv_bfloat16>(double v) { return __double2bfloat16(v); }

// Pack logical X(r, k) = X[r*sr + k*sk] into out[b][Rp][Kp] (K contiguous, zero padded),
// multiplied by 2^s (s from scale_exp; exact) and rounded to TO.
template <class TI, class TO>
__global__ void k_pack(const TI *X, int R, int K, int64_t sr, int64_t sk, int64_t sbatch,
                       const unsigned long long *mx_bits, TO *out, int Rp, int Kp) {
    __shared__ double t[32][33];
    int b = blockIdx.z;
    const TI *Xb = X + (int64_t)b * sbatch;
    int r0 = blockIdx.y * 32, k0 = blockIdx.x * 32, tx = threadIdx.x, ty = threadIdx.y;
    if (sk == 1 || sr != 1) {            // coalesced along k
        for (int i = 0; i < 4; ++i) {
            int r = r0 + ty + 8 * i, k = k0 + tx;
            t[ty + 8 * i][tx] = (r < R && k < K) ? cvt<double>(Xb[(int64_t)r * sr + (int64_t)k * sk]) : 0.0;
        }
    } else {                             // coalesced along r
        for (int i = 0; i < 4; ++i) {
            int r = r0 + tx, k = k0 + ty + 8 * i;
            t[tx][ty + 8 * i] = (r < R && k < K) ? cvt<double>(Xb[(int64_t)r * sr + (int64_t)k * sk]) : 0.0;
        }
    }
    __syncthreads();
    int s = scale_exp(mx_bits);
    for (int i = 0; i < 4; ++i) {
        int rr = ty + 8 * i;
        out[(int64_t)b * Rp * Kp + (int64_t)(r0 + rr) * Kp + k0 + tx] = to16<TO>(ldexp(t[rr][tx], s));
    }
}

// Tensor Core GEMM on packed operands: main loop from gemm_device.cuh, epilogue here.
template <class T>
__global__ void __launch_bounds__(TcConfig::THREADS, 1)
k_v6_tc(const __grid_constant__ TcOperands op, pp_gemm_desc d, const unsigned long long *mxA,
        const unsigned long long *mxB, void *C) {
    extern __shared__ __align__(128) char smem[];
    using Cfg = TcConfig;
    float acc[Cfg::MT][Cfg::NT][4];
    int b = blockIdx.z, m0 = blockIdx.y * Cfg::BM, n0 = blockIdx.x * Cfg::BN;
    tc_mainloop<T>(acc, smem, op, b, m0, n0, 0, op.kbpp);
    int unscale = -(scale_exp(mxA) + scale_exp(mxB));     // undo the pack scaling exactly
#pragma unroll
    for (int i = 0; i < Cfg::MT; ++i)
#pragma unroll
        for (int j = 0; j < Cfg::NT; ++j)
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                int gi = m0 + tc_acc_row(i, r), gj = n0 + tc_acc_col(j, r);
                if (gi >= d.M || gj >= d.N) continue;
                int64_t c_idx = (int64_t)b * d.strideC + (int64_t)gi * d.ldc + gj;
                double v = d.alpha * ldexp((double)acc[i][j][r], unscale);
                if (d.beta != 0.0) v += d.beta * load_as_double(C, d.typeC, c_idx);
                store_from_double(C, d.typeC, c_idx, v);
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
enum Path { PATH_FP32 = 0, PATH_FP64 = 1, PATH_TC = 2 };
static const char *path_name[] = {"fp32-simt", "fp64-simt", "tensor-core"};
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

static Path choose_path(const pp_gemm_desc &d, const void *A, const void *B, cudaStream_t st, double *est_out) {
    bool in16 = d.typeAB == PP_FP16 || d.typeAB == PP_BF16;
    double acc_err = ACC_C * std::sqrt((double)d.K) * std::ldexp(1.0, -24);   // FP32 accumulation (calibrated)
    double est_tc = in16 ? acc_err : 2 * std::ldexp(1.0, -11) + acc_err;      // + FP16 rounding of both inputs (unchanged)
    double est_32 = acc_err + (d.typeAB == PP_FP64 ? 2 * std::ldexp(1.0, -24) : 0.0);
    double lim = SAFETY * d.tol;
    if (g_force) {
        Path p = !strcmp(g_force, "fp64") ? PATH_FP64 : (!strcmp(g_force, "fp32") ? PATH_FP32 : PATH_TC);
        *est_out = p == PATH_TC ? est_tc : (p == PATH_FP32 ? est_32 : 0.0);
        return p;
    }
    if (est_tc <= lim) { *est_out = est_tc; return PATH_TC; }
    if (!in16 && est_32 <= lim && (d.typeAB == PP_FP32 || fp64_fits_fp32(d, A, B, st))) {
        *est_out = est_32;
        return PATH_FP32;
    }
    *est_out = 0.0;
    return PATH_FP64;
}

template <class T, class CT, int TM, int TN>
static void launch_simt(const pp_gemm_desc &d, const void *A, const void *B, void *C, cudaStream_t st) {
    constexpr int BM = BDY * TM, BN = BDX * TN;
    dim3 block(BDX, BDY);
    dim3 grid((d.N + BN - 1) / BN, (d.M + BM - 1) / BM, d.batch);
    k_v5_gemm<T, CT, TM, TN><<<grid, block, 0, st>>>(d, (const T *)A, (const T *)B, C);
}

// Returns false if the workspace is not available (caller falls back to SIMT).
template <class TI, class TO>
static bool run_tc(const pp_gemm_desc &d, const void *A, const void *B, void *C, cudaStream_t st) {
    const int Mp = (int)rup(d.M, 128), Np = (int)rup(d.N, 128), Kp = (int)rup(d.K, 32);
    const int64_t bA = (int64_t)Mp * Kp, bB = (int64_t)Np * Kp;      // elements per batch
    char *ws = ws_reserve((size_t)d.batch * (bA + bB) * sizeof(TO));
    if (!ws) return false;
    TO *Ap = (TO *)ws, *Bp = Ap + (size_t)d.batch * bA;
    const bool scaled = !(std::is_same<TI, TO>::value);              // FP32/FP64 -> FP16
    unsigned long long *mxA = scaled ? g_range + 2 : nullptr, *mxB = scaled ? g_range + 3 : nullptr;
    if (scaled) {
        cudaMemsetAsync(g_range + 2, 0, 2 * sizeof(unsigned long long), st);
        int ra = d.opA == PP_OP_N ? d.M : d.K, ca = d.opA == PP_OP_N ? d.K : d.M;
        int rb = d.opB == PP_OP_N ? d.K : d.N, cb = d.opB == PP_OP_N ? d.N : d.K;
        k_absmax<TI><<<1024, 256, 0, st>>>((const TI *)A, ra, ca, d.lda, d.strideA, d.batch, mxA);
        k_absmax<TI><<<1024, 256, 0, st>>>((const TI *)B, rb, cb, d.ldb, d.strideB, d.batch, mxB);
    }
    // logical views: op(A)(i,k) and op(B)^T(j,k)
    int64_t asr = d.opA == PP_OP_N ? d.lda : 1, ask = d.opA == PP_OP_N ? 1 : d.lda;
    int64_t bsr = d.opB == PP_OP_N ? 1 : d.ldb, bsk = d.opB == PP_OP_N ? d.ldb : 1;
    k_pack<TI, TO><<<dim3(Kp / 32, Mp / 32, d.batch), dim3(32, 8), 0, st>>>(
        (const TI *)A, d.M, d.K, asr, ask, d.strideA, mxA, Ap, Mp, Kp);
    k_pack<TI, TO><<<dim3(Kp / 32, Np / 32, d.batch), dim3(32, 8), 0, st>>>(
        (const TI *)B, d.N, d.K, bsr, bsk, d.strideB, mxB, Bp, Np, Kp);

    TcOperands op = {};
    op.A = (const char *)Ap; op.B = (const char *)Bp;
    op.pitchA = op.pitchB = (int64_t)Kp * sizeof(TO);
    op.batchA = bA * sizeof(TO); op.batchB = bB * sizeof(TO);
    op.kbpp = (int)(op.pitchA / TcConfig::BKB);
    op.npairs = 1;
    k_v6_tc<TO><<<dim3(Np / TcConfig::BN, Mp / TcConfig::BM, d.batch), TcConfig::THREADS, TcConfig::SMEM_BYTES, st>>>(
        op, d, mxA, mxB, C);
    return true;
}

template <class T>
static void run_simt(Path p, const pp_gemm_desc &d, const void *A, const void *B, void *C, cudaStream_t st) {
    if (p == PATH_FP32) launch_simt<T, float, 8, 8>(d, A, B, C, st);
    else                launch_simt<T, double, 4, 4>(d, A, B, C, st);
}

extern "C" int pp_gemm_init(void) {
    const char *dbg = getenv("PP_GEMM_DEBUG");
    g_debug = dbg && atoi(dbg) != 0;
    g_force = getenv("PP_GEMM_FORCE");
    if (!g_range && cudaMalloc(&g_range, 4 * sizeof(unsigned long long)) != cudaSuccess) return 1;
    cudaFuncSetAttribute(k_v6_tc<__half>, cudaFuncAttributeMaxDynamicSharedMemorySize, TcConfig::SMEM_BYTES);
    cudaFuncSetAttribute(k_v6_tc<__nv_bfloat16>, cudaFuncAttributeMaxDynamicSharedMemorySize, TcConfig::SMEM_BYTES);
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
    if (g_debug)
        fprintf(stderr, "[pp_gemm] M=%d N=%d K=%d batch=%d typeAB=%d typeC=%d tol=%.1e est=%.1e -> %s\n",
                d.M, d.N, d.K, d.batch, d.typeAB, d.typeC, d.tol, est, path_name[p]);
    if (p != PATH_TC) {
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