// attn.cu -- HW4-b FlashAttention, STEP b-v0
//
// Two paths:
//   FUSED  (FP16 / BF16): one FlashAttention-2 style kernel. Every matrix product comes
//          from gemm_device.cuh (warp_mma_nk for S = Q K^T, warp_mma_reg_kn for O += P V,
//          acc_to_frag_a turns the S accumulator into the A operand of P V).
//          This file only does softmax, scaling, masking and the online rescaling.
//            block  = 128 query rows (8 warps x 16 rows), loops over K/V blocks of 64 keys
//            smem   = Q tile + one K tile + one V tile (cp.async; the load of V_j overlaps
//                     S_j, the load of K_{j+1} overlaps softmax + P V_j)
//            S, P   = registers only; m, l per row in registers (log2 domain, exp2f)
//   STREAM (FP32): host-API milestone. For a chunk of query rows of all batches:
//            S = scale Q K^T (pp_gemm) -> masked row softmax in place -> O = P V (pp_gemm).
//          The full Nq x Nkv matrix is never stored, only a chunk of rows.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include "pp_attn.h"
#include "gemm_device.cuh"

using namespace ppg;

static int g_adebug = 0;

// ---------------------------------------------------------------- fused kernel (FP16 / BF16)
constexpr int FA_BR = 128, FA_BC = 64, FA_WARPS = 8, FA_THREADS = FA_WARPS * 32;
template <int D> struct FaSmem {
    static constexpr int LD = D * 2 + 16;                   // padded row pitch (bytes)
    static constexpr int BYTES = (FA_BR + 2 * FA_BC) * LD;  // Q + K + V
};

__device__ __forceinline__ void store2(__half *p, float x, float y) { *reinterpret_cast<__half2 *>(p) = __floats2half2_rn(x, y); }
__device__ __forceinline__ void store2(__nv_bfloat16 *p, float x, float y) { *reinterpret_cast<__nv_bfloat162 *>(p) = __floats2bfloat162_rn(x, y); }

template <class T, int D>
__global__ void __launch_bounds__(FA_THREADS, 1)
k_flash(const T *__restrict__ Q, const T *__restrict__ K, const T *__restrict__ V, T *__restrict__ O,
        int Nq, int Nkv, int causal, float scale_log2) {
    constexpr int LD = FaSmem<D>::LD, ROWB = D * 2;
    constexpr int NT_S = FA_BC / 8, NT_O = D / 8, KS_PV = FA_BC / 16;
    extern __shared__ __align__(128) char smem[];
    char *sQ = smem, *sK = sQ + FA_BR * LD, *sV = sK + FA_BC * LD;

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int b = blockIdx.y;
    const int qb = gridDim.x - 1 - blockIdx.x;               // heavy (causal) blocks first
    const int q0 = qb * FA_BR;
    const int off = Nkv - Nq;                                 // causal: key j allowed if j <= i + off
    const char *gQ = (const char *)(Q + ((int64_t)b * Nq + q0) * D);
    const char *gK = (const char *)(K + (int64_t)b * Nkv * D);
    const char *gV = (const char *)(V + (int64_t)b * Nkv * D);

    int nkb = (Nkv + FA_BC - 1) / FA_BC;
    if (causal) nkb = min(nkb, (q0 + FA_BR - 1 + off) / FA_BC + 1);

    // prologue: group 1 = Q + K_0, group 2 = V_0
    tile_copy_async<FA_BR, ROWB, FA_THREADS>(sQ, LD, gQ, ROWB, min(FA_BR, Nq - q0));
    tile_copy_async<FA_BC, ROWB, FA_THREADS>(sK, LD, gK, ROWB, min(FA_BC, Nkv));
    cp_async_commit();
    tile_copy_async<FA_BC, ROWB, FA_THREADS>(sV, LD, gV, ROWB, min(FA_BC, Nkv));
    cp_async_commit();

    float o[1][NT_O][4];
#pragma unroll
    for (int j = 0; j < NT_O; ++j)
#pragma unroll
        for (int r = 0; r < 4; ++r) o[0][j][r] = 0.f;
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};  // rows (lane>>2) and (lane>>2)+8 of this warp
    const int row_base = q0 + warp * 16 + (lane >> 2);

    for (int kb = 0; kb < nkb; ++kb) {
        const int k0 = kb * FA_BC;
        cp_async_wait<1>();                                   // K_kb (and Q) landed
        __syncthreads();

        // S = Q K^T for this warp's 16 rows x 64 keys (library)
        float s[1][NT_S][4];
#pragma unroll
        for (int j = 0; j < NT_S; ++j)
#pragma unroll
            for (int r = 0; r < 4; ++r) s[0][j][r] = 0.f;
        warp_mma_nk<T, 1, NT_S, D / 16>(s, sQ, LD, warp * 16, sK, LD, 0);
        __syncthreads();                                      // everyone is done with sK
        if (kb + 1 < nkb)
            tile_copy_async<FA_BC, ROWB, FA_THREADS>(sK, LD, gK + (int64_t)(k0 + FA_BC) * ROWB, ROWB,
                                                     min(FA_BC, Nkv - k0 - FA_BC));
        cp_async_commit();

        // online softmax (log2 domain); mask keys >= Nkv and, if causal, keys > i + off
        const bool need_mask = (k0 + FA_BC > Nkv) || (causal && k0 + FA_BC - 1 > q0 + warp * 16 + off);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = row_base + 8 * h;
            float mx = m[h];
#pragma unroll
            for (int j = 0; j < NT_S; ++j)
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    float v = s[0][j][2 * h + e] * scale_log2;
                    if (need_mask) {
                        int col = k0 + j * 8 + (lane & 3) * 2 + e;
                        if (col >= Nkv || (causal && col > row + off)) v = -INFINITY;
                    }
                    s[0][j][2 * h + e] = v;
                    mx = fmaxf(mx, v);
                }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
            const float mu = (mx == -INFINITY) ? 0.f : mx;     // fully masked row so far: avoid inf - inf
            const float alpha = exp2f(m[h] - mu);              // m = -inf -> 0
            float sum = 0.f;
#pragma unroll
            for (int j = 0; j < NT_S; ++j)
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    float p = exp2f(s[0][j][2 * h + e] - mu);
                    s[0][j][2 * h + e] = p;
                    sum += p;
                }
            l[h] = l[h] * alpha + sum;                         // per-thread partial, reduced at the end
            m[h] = mx;
#pragma unroll
            for (int j = 0; j < NT_O; ++j) { o[0][j][2 * h] *= alpha; o[0][j][2 * h + 1] *= alpha; }
        }

        // P (registers) -> A fragments, then O += P V_kb (library)
        uint32_t pa[KS_PV][4];
#pragma unroll
        for (int kk = 0; kk < KS_PV; ++kk) acc_to_frag_a<T>(pa[kk], s[0][2 * kk], s[0][2 * kk + 1]);
        cp_async_wait<1>();                                   // V_kb landed (K_{kb+1} may still fly)
        __syncthreads();
        warp_mma_reg_kn<T, NT_O, KS_PV>(o[0], pa, sV, LD, 0, 0);
        __syncthreads();                                      // everyone is done with sV
        if (kb + 1 < nkb)
            tile_copy_async<FA_BC, ROWB, FA_THREADS>(sV, LD, gV + (int64_t)(k0 + FA_BC) * ROWB, ROWB,
                                                     min(FA_BC, Nkv - k0 - FA_BC));
        cp_async_commit();
    }
    cp_async_wait<0>();

    // O = O / l, store rows < Nq
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        float lt = l[h];
        lt += __shfl_xor_sync(0xffffffff, lt, 1);
        lt += __shfl_xor_sync(0xffffffff, lt, 2);
        const float inv = lt > 0.f ? 1.f / lt : 0.f;
        const int row = row_base + 8 * h;
        if (row >= Nq) continue;
        T *orow = O + ((int64_t)b * Nq + row) * D + (lane & 3) * 2;
#pragma unroll
        for (int j = 0; j < NT_O; ++j) store2(orow + j * 8, o[0][j][2 * h] * inv, o[0][j][2 * h + 1] * inv);
    }
}

template <class T, int D>
static int launch_flash(const pp_attn_desc &d, const void *Q, const void *K, const void *V, void *O, cudaStream_t st) {
    static bool attr = false;
    if (!attr) {
        cudaFuncSetAttribute(k_flash<T, D>, cudaFuncAttributeMaxDynamicSharedMemorySize, FaSmem<D>::BYTES);
        attr = true;
    }
    dim3 grid((d.Nq + FA_BR - 1) / FA_BR, d.B);
    float scale_log2 = (float)(d.scale * 1.4426950408889634);   // exp(x) = exp2(x * log2(e))
    k_flash<T, D><<<grid, FA_THREADS, FaSmem<D>::BYTES, st>>>((const T *)Q, (const T *)K, (const T *)V, (T *)O,
                                                             d.Nq, d.Nkv, d.causal, scale_log2);
    return cudaGetLastError() == cudaSuccess ? 0 : 1;
}

// ---------------------------------------------------------------- stream path (FP32, host API)
// S rows [q0, q0+rc) of every batch: S[b][r][j]. In place: masked softmax -> P.
__global__ void k_softmax_rows(float *S, int rc, int Nkv, int q0, int off, int causal, float scale_log2) {
    float *row = S + ((int64_t)blockIdx.y * rc + blockIdx.x) * Nkv;
    const int lim = causal ? min(Nkv, q0 + (int)blockIdx.x + off + 1) : Nkv;   // keys [0, lim) allowed
    __shared__ float red[32];
    float mx = -INFINITY;
    for (int j = threadIdx.x; j < lim; j += blockDim.x) mx = fmaxf(mx, row[j] * scale_log2);
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = mx;
    __syncthreads();
    mx = -INFINITY;
    for (int w = 0; w < (int)(blockDim.x >> 5); ++w) mx = fmaxf(mx, red[w]);
    __syncthreads();
    float sum = 0.f;
    for (int j = threadIdx.x; j < lim; j += blockDim.x) { float p = exp2f(row[j] * scale_log2 - mx); row[j] = p; sum += p; }
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = sum;
    __syncthreads();
    sum = 0.f;
    for (int w = 0; w < (int)(blockDim.x >> 5); ++w) sum += red[w];
    const float inv = 1.f / sum;
    for (int j = threadIdx.x; j < Nkv; j += blockDim.x) row[j] = j < lim ? row[j] * inv : 0.f;
}

static float *g_S = nullptr;
static size_t g_S_cap = 0;
static const size_t STREAM_S_BYTES = (size_t)128 << 20;     // S chunk buffer (keeps total workspace small)

static int run_stream(const pp_attn_desc &d, const void *Q, const void *K, const void *V, void *O, cudaStream_t st) {
    int64_t per_row = (int64_t)d.B * d.Nkv * 4;               // one query row of every batch
    int rc = (int)std::max<int64_t>(1, std::min<int64_t>(d.Nq, (int64_t)STREAM_S_BYTES / per_row));
    size_t need = (size_t)rc * per_row;
    if (need > g_S_cap) {
        if (g_S) cudaFree(g_S);
        if (cudaMalloc(&g_S, need) != cudaSuccess) { g_S = nullptr; g_S_cap = 0; return 1; }
        g_S_cap = need;
    }
    // GEMM accuracy targets (pp_gemm metric |dC| / (|alpha| |a_i| |b_j|)), conservative:
    //   S error ~ scale |q||k| tol1 must be << tol;  O error <= sqrt(Nkv) max|v| tol2.
    const double tol1 = d.tol * 1e-3, tol2 = d.tol / (4.0 * sqrt((double)d.Nkv));
    const int off = d.Nkv - d.Nq;
    const float scale_log2 = (float)1.4426950408889634;      // scale is applied by the GEMM (alpha)
    for (int q0 = 0; q0 < d.Nq; q0 += rc) {
        int r = std::min(rc, d.Nq - q0);
        pp_gemm_desc g;
        memset(&g, 0, sizeof g);
        g.M = r; g.N = d.Nkv; g.K = d.D;                      // S = scale * Q_c K^T
        g.opA = PP_OP_N; g.opB = PP_OP_T;
        g.typeAB = PP_FP32; g.typeC = PP_FP32;
        g.lda = d.D; g.ldb = d.D; g.ldc = d.Nkv;
        g.batch = d.B;
        g.strideA = (int64_t)d.Nq * d.D; g.strideB = (int64_t)d.Nkv * d.D; g.strideC = (int64_t)r * d.Nkv;
        g.alpha = d.scale; g.beta = 0.0; g.tol = tol1;
        if (pp_gemm(&g, (const float *)Q + (int64_t)q0 * d.D, K, g_S, st)) return 1;
        k_softmax_rows<<<dim3(r, d.B), 256, 0, st>>>(g_S, r, d.Nkv, q0, off, d.causal, scale_log2);
        memset(&g, 0, sizeof g);
        g.M = r; g.N = d.D; g.K = d.Nkv;                      // O_c = P V
        g.opA = PP_OP_N; g.opB = PP_OP_N;
        g.typeAB = PP_FP32; g.typeC = PP_FP32;
        g.lda = d.Nkv; g.ldb = d.D; g.ldc = d.D;
        g.batch = d.B;
        g.strideA = (int64_t)r * d.Nkv; g.strideB = (int64_t)d.Nkv * d.D; g.strideC = (int64_t)d.Nq * d.D;
        g.alpha = 1.0; g.beta = 0.0; g.tol = tol2;
        if (pp_gemm(&g, g_S, V, (float *)O + (int64_t)q0 * d.D, st)) return 1;
    }
    return 0;
}

// ---------------------------------------------------------------- API
extern "C" int pp_attn_init(void) {
    const char *e = getenv("PP_DEBUG");
    g_adebug = e && atoi(e);
    return pp_gemm_init();
}

extern "C" int pp_attention(const pp_attn_desc *desc, const void *Q, const void *K, const void *V, void *O,
                            cudaStream_t stream) {
    const pp_attn_desc &d = *desc;
    if (d.B <= 0 || d.Nq <= 0 || d.Nkv <= 0) return 0;
    const bool fused = (d.dtype == PP_FP16 || d.dtype == PP_BF16) && (d.D == 64 || d.D == 128);
    if (g_adebug)
        fprintf(stderr, "[pp_attn] B=%d Nq=%d Nkv=%d D=%d dtype=%d causal=%d tol=%.1e -> %s\n", d.B, d.Nq, d.Nkv,
                d.D, (int)d.dtype, d.causal, d.tol, fused ? "fused" : "stream");
    if (!fused) return run_stream(d, Q, K, V, O, stream);
    if (d.dtype == PP_FP16) return d.D == 64 ? launch_flash<__half, 64>(d, Q, K, V, O, stream)
                                             : launch_flash<__half, 128>(d, Q, K, V, O, stream);
    return d.D == 64 ? launch_flash<__nv_bfloat16, 64>(d, Q, K, V, O, stream)
                     : launch_flash<__nv_bfloat16, 128>(d, Q, K, V, O, stream);
}

extern "C" void pp_attn_finalize(void) {
    if (g_S) cudaFree(g_S);
    g_S = nullptr; g_S_cap = 0;
}