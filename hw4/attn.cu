// attn.cu -- HW4-b FlashAttention, STEP b-v4
// b-v4 changes (two small ones):
//   1. FP32 uses 3xTF32 only when tol < 1e-3 (was 1e-2); looser tol (B1: 5e-3) uses one
//      TF32 MMA per product. Estimated 1xTF32 error ~1e-3 (score error ~2^-11 through exp,
//      plus rounding P to TF32), still under 5e-3.
//   2. split-KV combine: at least 8 key blocks per split (was 4), and k_attn_combine uses
//      256 threads per output row (D columns x 256/D split lanes, reduced in smem) instead
//      of D threads walking all splits serially (b22: 256 splits, combine was 20% of time).
// ---- b-v3 notes ----
// attn.cu -- HW4-b FlashAttention, STEP b-v3
// b-v3 change (only this): the 16-bit kernel's query-block height is a template parameter
//   (NW warps x 16 rows). Few queries use small blocks instead of padding to 128 rows:
//     Nq <= 16 -> 1 warp (16 rows), Nq <= 64 -> 4 warps (64 rows), else 8 warps (128 rows).
//   Small blocks need less smem, so several fit per SM; plan_splits now aims at ~2x the
//   number of blocks that are resident at once (occupancy API) instead of 2x the SM count.
// ---- b-v2 notes ----
// attn.cu -- HW4-b FlashAttention, STEP b-v2
// b-v2 change (only this): split-KV. When there are too few (query block, batch) pairs to
//   fill the GPU (few queries / long keys, small B), the key range of every query block is
//   cut into `splits` parts (blockIdx.z). Each part writes its unnormalized O, running max m
//   and sum l to a small FP32 workspace, and k_attn_combine merges them:
//     M = max_s m_s,  O = sum_s 2^(m_s - M) O_s / sum_s 2^(m_s - M) l_s
//   splits = 1 keeps the b-v1 behaviour (normalize and store directly).
// ---- b-v1 notes ----
// attn.cu -- HW4-b FlashAttention, STEP b-v1
// b-v1 change (only this): FP32 inputs also use a fused FlashAttention kernel (k_flash_f32)
//   instead of the host-API stream path. Products on TF32 tensor cores from the library:
//   warp_mma_nk_f32 (S = Q K^T) and warp_mma_acc_kn_f32 (O += P V), each operand split
//   into TF32 hi + lo -> 3 MMAs per product ("3xTF32", ~FP32 accuracy) when tol < 1e-2,
//   plain TF32 (1 MMA) for looser tol. Block = 64 query rows (4 warps), 32 (D=128) or
//   64 (D=64) keys per step, same online softmax as the FP16 kernel.
//   The stream path is kept only as a fallback (D not 64/128).
// ---- b-v0 notes ----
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

// ---------------------------------------------------------------- split-KV partials (b-v2)
// Opart[z][b][row][D] = unnormalized O, ML[z][b][row] = (m, l) in the log2 domain.
template <int D>
__device__ __forceinline__ void write_empty_part(float *Opart, float *ML, int b, int q0, int BR, int Nq) {
    const int64_t base = ((int64_t)blockIdx.z * gridDim.y + b) * Nq;
    const int rows = min(BR, Nq - q0);
    for (int i = threadIdx.x; i < rows * D; i += blockDim.x) Opart[(base + q0) * D + i] = 0.f;
    for (int i = threadIdx.x; i < rows; i += blockDim.x) {
        ML[(base + q0 + i) * 2] = -INFINITY;
        ML[(base + q0 + i) * 2 + 1] = 0.f;
    }
}
template <int D, int NT_O>
__device__ __forceinline__ void store_part(float *Opart, float *ML, int b, int row, int Nq, const float (&o)[NT_O][4],
                                           int h, float m, float l) {
    const int64_t r = ((int64_t)blockIdx.z * gridDim.y + b) * Nq + row;
    float *dst = Opart + r * D + (threadIdx.x & 3) * 2;
#pragma unroll
    for (int j = 0; j < NT_O; ++j) *reinterpret_cast<float2 *>(dst + j * 8) = make_float2(o[j][2 * h], o[j][2 * h + 1]);
    if ((threadIdx.x & 3) == 0) { ML[r * 2] = m; ML[r * 2 + 1] = l; }
}
__device__ __forceinline__ void store1(__half *p, float v) { *p = __float2half_rn(v); }
__device__ __forceinline__ void store1(__nv_bfloat16 *p, float v) { *p = __float2bfloat16_rn(v); }
__device__ __forceinline__ void store1(float *p, float v) { *p = v; }
// grid (Nq, B), 256 threads: one output row. b-v4: thread = (column c, split lane ln);
// lane ln sums splits ln, ln + lanes, ...; the lanes are added up in shared memory.
constexpr int CMB_THREADS = 256;
template <class T>
__global__ void __launch_bounds__(CMB_THREADS) k_attn_combine(const float *Opart, const float *ML, int splits, int B, int Nq, int D, T *O) {
    __shared__ float s_num[CMB_THREADS], s_den[CMB_THREADS];
    const int row = blockIdx.x, b = blockIdx.y;
    const int lanes = CMB_THREADS / D, c = threadIdx.x % D, ln = threadIdx.x / D;
    const int64_t stride = (int64_t)B * Nq;                  // rows between splits
    const int64_t r0 = (int64_t)b * Nq + row;
    float M = -INFINITY;
    for (int z = 0; z < splits; ++z) M = fmaxf(M, ML[(r0 + z * stride) * 2]);   // same address in a warp
    float num = 0.f, den = 0.f;
    for (int z = ln; z < splits; z += lanes) {
        const float mz = ML[(r0 + z * stride) * 2];
        if (mz == -INFINITY) continue;
        const float w = exp2f(mz - M);
        den += w * ML[(r0 + z * stride) * 2 + 1];
        num += w * Opart[(r0 + z * stride) * D + c];
    }
    s_num[threadIdx.x] = num;
    s_den[threadIdx.x] = den;
    __syncthreads();
    if (ln == 0) {
        for (int k = 1; k < lanes; ++k) { num += s_num[k * D + c]; den += s_den[k * D + c]; }
        store1(O + r0 * D + c, den > 0.f ? num / den : 0.f);
    }
}

// ---------------------------------------------------------------- fused kernel (FP16 / BF16)
constexpr int FA_BC = 64;
template <int D, int NW> struct FaSmem {                     // b-v3: NW warps, 16 query rows each
    static constexpr int BR = 16 * NW, THREADS = 32 * NW;
    static constexpr int LD = D * 2 + 16;                   // padded row pitch (bytes)
    static constexpr int BYTES = (BR + 2 * FA_BC) * LD;     // Q + K + V
};

__device__ __forceinline__ void store2(__half *p, float x, float y) { *reinterpret_cast<__half2 *>(p) = __floats2half2_rn(x, y); }
__device__ __forceinline__ void store2(__nv_bfloat16 *p, float x, float y) { *reinterpret_cast<__nv_bfloat162 *>(p) = __floats2bfloat162_rn(x, y); }

template <class T, int D, int NW>
__global__ void __launch_bounds__(32 * NW)
k_flash(const T *__restrict__ Q, const T *__restrict__ K, const T *__restrict__ V, T *__restrict__ O,
        int Nq, int Nkv, int causal, float scale_log2, int splits, float *Opart, float *ML) {
    constexpr int LD = FaSmem<D, NW>::LD, ROWB = D * 2;
    constexpr int FA_BR = FaSmem<D, NW>::BR, FA_THREADS = FaSmem<D, NW>::THREADS;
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
    // b-v2: this block's share of the key blocks
    const int kb_begin = (int)((int64_t)nkb * blockIdx.z / splits), kb_end = (int)((int64_t)nkb * (blockIdx.z + 1) / splits);
    if (kb_begin >= kb_end) {                                // empty share: m = -inf, l = 0, O = 0
        write_empty_part<D>(Opart, ML, b, q0, FA_BR, Nq);
        return;
    }

    // prologue: group 1 = Q + K_0, group 2 = V_0
    tile_copy_async<FA_BR, ROWB, FA_THREADS>(sQ, LD, gQ, ROWB, min(FA_BR, Nq - q0));
    tile_copy_async<FA_BC, ROWB, FA_THREADS>(sK, LD, gK + (int64_t)kb_begin * FA_BC * ROWB, ROWB, min(FA_BC, Nkv - kb_begin * FA_BC));
    cp_async_commit();
    tile_copy_async<FA_BC, ROWB, FA_THREADS>(sV, LD, gV + (int64_t)kb_begin * FA_BC * ROWB, ROWB, min(FA_BC, Nkv - kb_begin * FA_BC));
    cp_async_commit();

    float o[1][NT_O][4];
#pragma unroll
    for (int j = 0; j < NT_O; ++j)
#pragma unroll
        for (int r = 0; r < 4; ++r) o[0][j][r] = 0.f;
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};  // rows (lane>>2) and (lane>>2)+8 of this warp
    const int row_base = q0 + warp * 16 + (lane >> 2);

    for (int kb = kb_begin; kb < kb_end; ++kb) {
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
        if (kb + 1 < kb_end)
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
        if (kb + 1 < kb_end)
            tile_copy_async<FA_BC, ROWB, FA_THREADS>(sV, LD, gV + (int64_t)(k0 + FA_BC) * ROWB, ROWB,
                                                     min(FA_BC, Nkv - k0 - FA_BC));
        cp_async_commit();
    }
    cp_async_wait<0>();

    // O = O / l, store rows < Nq   (b-v2: or the raw partial when split)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        float lt = l[h];
        lt += __shfl_xor_sync(0xffffffff, lt, 1);
        lt += __shfl_xor_sync(0xffffffff, lt, 2);
        if (splits > 1) {
            const int row = row_base + 8 * h;
            if (row < Nq) store_part<D, NT_O>(Opart, ML, b, row, Nq, o[0], h, m[h], lt);
            continue;
        }
        const float inv = lt > 0.f ? 1.f / lt : 0.f;
        const int row = row_base + 8 * h;
        if (row >= Nq) continue;
        T *orow = O + ((int64_t)b * Nq + row) * D + (lane & 3) * 2;
#pragma unroll
        for (int j = 0; j < NT_O; ++j) store2(orow + j * 8, o[0][j][2 * h] * inv, o[0][j][2 * h + 1] * inv);
    }
}

// b-v2: how many key splits. Enough (query block, batch, split) blocks for ~2 waves,
// at least 4 key blocks per split, partial buffer <= 256 MiB.
static float *g_part = nullptr;
static size_t g_part_cap = 0;
static int g_sms = 170;
static int g_last_splits = 1;
static int plan_splits(const pp_attn_desc &d, int nqb, int nkb_full, float **Opart, float **ML,
                       int resident = 0) {             // b-v3: blocks resident at once (0 = #SMs)
    const int64_t base = (int64_t)nqb * d.B;
    if (resident <= 0) resident = g_sms;
    int s = 1;
    if (base < resident) {
        s = (int)((2LL * resident + base - 1) / base);
        s = std::min(s, std::max(1, nkb_full / 8));            // b-v4: >= 8 key blocks per split
        s = std::min(s, 256);
    }
    const size_t per = (size_t)d.B * d.Nq * (d.D + 2) * sizeof(float);   // one split
    while (s > 1 && (size_t)s * per > ((size_t)256 << 20)) --s;
    g_last_splits = s;
    if (s == 1) return 1;
    size_t need = (size_t)s * per;
    if (need > g_part_cap) {
        if (g_part) cudaFree(g_part);
        if (cudaMalloc(&g_part, need) != cudaSuccess) { g_part = nullptr; g_part_cap = 0; cudaGetLastError(); g_last_splits = 1; return 1; }
        g_part_cap = need;
    }
    *Opart = g_part;
    *ML = g_part + (size_t)s * d.B * d.Nq * d.D;
    return s;
}

template <class T, int D, int NW>
static int launch_flash_nw(const pp_attn_desc &d, const void *Q, const void *K, const void *V, void *O, cudaStream_t st) {
    using Cfg = FaSmem<D, NW>;
    static int per_sm = 0;
    if (!per_sm) {
        cudaFuncSetAttribute(k_flash<T, D, NW>, cudaFuncAttributeMaxDynamicSharedMemorySize, Cfg::BYTES);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, k_flash<T, D, NW>, Cfg::THREADS, Cfg::BYTES);
        if (per_sm < 1) per_sm = 1;
    }
    const int nqb = (d.Nq + Cfg::BR - 1) / Cfg::BR;
    float *Opart = nullptr, *ML = nullptr;
    const int splits = plan_splits(d, nqb, (d.Nkv + FA_BC - 1) / FA_BC, &Opart, &ML, per_sm * g_sms);   // b-v2/b-v3
    if (g_adebug) fprintf(stderr, "[pp_attn]   16-bit block = %d rows (%d warps), %d blocks/SM\n", Cfg::BR, NW, per_sm);
    dim3 grid(nqb, d.B, splits);
    float scale_log2 = (float)(d.scale * 1.4426950408889634);   // exp(x) = exp2(x * log2(e))
    k_flash<T, D, NW><<<grid, Cfg::THREADS, Cfg::BYTES, st>>>((const T *)Q, (const T *)K, (const T *)V, (T *)O,
                                                             d.Nq, d.Nkv, d.causal, scale_log2, splits, Opart, ML);
    if (splits > 1) k_attn_combine<T><<<dim3(d.Nq, d.B), CMB_THREADS, 0, st>>>(Opart, ML, splits, d.B, d.Nq, D, (T *)O);
    return cudaGetLastError() == cudaSuccess ? 0 : 1;
}
// b-v3: pick the block height from Nq
template <class T, int D>
static int launch_flash(const pp_attn_desc &d, const void *Q, const void *K, const void *V, void *O, cudaStream_t st) {
    if (d.Nq <= 16) return launch_flash_nw<T, D, 1>(d, Q, K, V, O, st);
    if (d.Nq <= 64) return launch_flash_nw<T, D, 4>(d, Q, K, V, O, st);
    return launch_flash_nw<T, D, 8>(d, Q, K, V, O, st);
}

// ---------------------------------------------------------------- fused kernel (FP32 / TF32), b-v1
constexpr int F32_BR = 64, F32_WARPS = 4, F32_THREADS = F32_WARPS * 32;
template <int D> struct F32Cfg {
    static constexpr int BC = D == 128 ? 32 : 64;              // keys per step (smem limit)
    static constexpr int LD = D * 4 + 16;                       // padded row pitch (bytes)
    static constexpr int BYTES = (F32_BR + 2 * BC) * LD;        // Q + K + V
};

template <int D, int SPLIT>
__global__ void __launch_bounds__(F32_THREADS, 1)
k_flash_f32(const float *__restrict__ Q, const float *__restrict__ K, const float *__restrict__ V, float *__restrict__ O,
            int Nq, int Nkv, int causal, float scale_log2, int splits, float *Opart, float *ML) {
    constexpr int BR = F32_BR, BC = F32Cfg<D>::BC, LD = F32Cfg<D>::LD, ROWB = D * 4;
    constexpr int NT_S = BC / 8, NT_O = D / 8;
    extern __shared__ __align__(128) char smem[];
    char *sQ = smem, *sK = sQ + BR * LD, *sV = sK + BC * LD;

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int b = blockIdx.y;
    const int qb = gridDim.x - 1 - blockIdx.x;
    const int q0 = qb * BR;
    const int off = Nkv - Nq;
    const char *gQ = (const char *)(Q + ((int64_t)b * Nq + q0) * D);
    const char *gK = (const char *)(K + (int64_t)b * Nkv * D);
    const char *gV = (const char *)(V + (int64_t)b * Nkv * D);

    int nkb = (Nkv + BC - 1) / BC;
    if (causal) nkb = min(nkb, (q0 + BR - 1 + off) / BC + 1);
    // b-v2: this block's share of the key blocks
    const int kb_begin = (int)((int64_t)nkb * blockIdx.z / splits), kb_end = (int)((int64_t)nkb * (blockIdx.z + 1) / splits);
    if (kb_begin >= kb_end) {                                // empty share: m = -inf, l = 0, O = 0
        write_empty_part<D>(Opart, ML, b, q0, BR, Nq);
        return;
    }

    tile_copy_async<BR, ROWB, F32_THREADS>(sQ, LD, gQ, ROWB, min(BR, Nq - q0));
    tile_copy_async<BC, ROWB, F32_THREADS>(sK, LD, gK + (int64_t)kb_begin * BC * ROWB, ROWB, min(BC, Nkv - kb_begin * BC));
    cp_async_commit();
    tile_copy_async<BC, ROWB, F32_THREADS>(sV, LD, gV + (int64_t)kb_begin * BC * ROWB, ROWB, min(BC, Nkv - kb_begin * BC));
    cp_async_commit();

    float o[NT_O][4];
#pragma unroll
    for (int j = 0; j < NT_O; ++j)
#pragma unroll
        for (int r = 0; r < 4; ++r) o[j][r] = 0.f;
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
    const int row_base = q0 + warp * 16 + (lane >> 2);

    for (int kb = kb_begin; kb < kb_end; ++kb) {
        const int k0 = kb * BC;
        cp_async_wait<1>();
        __syncthreads();
        float s[1][NT_S][4];
#pragma unroll
        for (int j = 0; j < NT_S; ++j)
#pragma unroll
            for (int r = 0; r < 4; ++r) s[0][j][r] = 0.f;
        warp_mma_nk_f32<SPLIT, 1, NT_S, D / 8>(s, sQ, LD, warp * 16, sK, LD, 0);   // S = Q K^T (library)
        __syncthreads();
        if (kb + 1 < kb_end)
            tile_copy_async<BC, ROWB, F32_THREADS>(sK, LD, gK + (int64_t)(k0 + BC) * ROWB, ROWB, min(BC, Nkv - k0 - BC));
        cp_async_commit();

        const bool need_mask = (k0 + BC > Nkv) || (causal && k0 + BC - 1 > q0 + warp * 16 + off);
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
            const float mu = (mx == -INFINITY) ? 0.f : mx;
            const float alpha = exp2f(m[h] - mu);
            float sum = 0.f;
#pragma unroll
            for (int j = 0; j < NT_S; ++j)
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    float p = exp2f(s[0][j][2 * h + e] - mu);
                    s[0][j][2 * h + e] = p;
                    sum += p;
                }
            l[h] = l[h] * alpha + sum;
            m[h] = mx;
#pragma unroll
            for (int j = 0; j < NT_O; ++j) { o[j][2 * h] *= alpha; o[j][2 * h + 1] *= alpha; }
        }

        cp_async_wait<1>();
        __syncthreads();
        warp_mma_acc_kn_f32<SPLIT, NT_O, NT_S>(o, s[0], sV, LD, 0, 0);            // O += P V (library)
        __syncthreads();
        if (kb + 1 < kb_end)
            tile_copy_async<BC, ROWB, F32_THREADS>(sV, LD, gV + (int64_t)(k0 + BC) * ROWB, ROWB, min(BC, Nkv - k0 - BC));
        cp_async_commit();
    }
    cp_async_wait<0>();

#pragma unroll
    for (int h = 0; h < 2; ++h) {
        float lt = l[h];
        lt += __shfl_xor_sync(0xffffffff, lt, 1);
        lt += __shfl_xor_sync(0xffffffff, lt, 2);
        if (splits > 1) {                                     // b-v2
            const int row = row_base + 8 * h;
            if (row < Nq) store_part<D, NT_O>(Opart, ML, b, row, Nq, o, h, m[h], lt);
            continue;
        }
        const float inv = lt > 0.f ? 1.f / lt : 0.f;
        const int row = row_base + 8 * h;
        if (row >= Nq) continue;
        float *orow = O + ((int64_t)b * Nq + row) * D + (lane & 3) * 2;
#pragma unroll
        for (int j = 0; j < NT_O; ++j)
            *reinterpret_cast<float2 *>(orow + j * 8) = make_float2(o[j][2 * h] * inv, o[j][2 * h + 1] * inv);
    }
}

template <int D, int SPLIT>
static int launch_flash_f32(const pp_attn_desc &d, const void *Q, const void *K, const void *V, void *O, cudaStream_t st) {
    static bool attr = false;
    if (!attr) {
        cudaFuncSetAttribute(k_flash_f32<D, SPLIT>, cudaFuncAttributeMaxDynamicSharedMemorySize, F32Cfg<D>::BYTES);
        attr = true;
    }
    const int nqb = (d.Nq + F32_BR - 1) / F32_BR;
    float *Opart = nullptr, *ML = nullptr;
    const int splits = plan_splits(d, nqb, (d.Nkv + F32Cfg<D>::BC - 1) / F32Cfg<D>::BC, &Opart, &ML);   // b-v2
    dim3 grid(nqb, d.B, splits);
    float scale_log2 = (float)(d.scale * 1.4426950408889634);
    k_flash_f32<D, SPLIT><<<grid, F32_THREADS, F32Cfg<D>::BYTES, st>>>((const float *)Q, (const float *)K,
                                                                     (const float *)V, (float *)O, d.Nq, d.Nkv,
                                                                     d.causal, scale_log2, splits, Opart, ML);
    if (splits > 1) k_attn_combine<float><<<dim3(d.Nq, d.B), CMB_THREADS, 0, st>>>(Opart, ML, splits, d.B, d.Nq, D, (float *)O);
    return cudaGetLastError() == cudaSuccess ? 0 : 1;
}

// ---------------------------------------------------------------- stream path (fallback, host API)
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
    const char *e = getenv("PP_ATTN_DEBUG");
    g_adebug = e && atoi(e);
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&g_sms, cudaDevAttrMultiProcessorCount, dev);
    return pp_gemm_init();
}

extern "C" int pp_attention(const pp_attn_desc *desc, const void *Q, const void *K, const void *V, void *O,
                            cudaStream_t stream) {
    const pp_attn_desc &d = *desc;
    if (d.B <= 0 || d.Nq <= 0 || d.Nkv <= 0) return 0;
    const bool fused = d.D == 64 || d.D == 128;
    const bool f32 = d.dtype == PP_FP32;
    const bool x3 = d.tol < 1e-3;                             // b-v4: 3xTF32 only for tight tol (was 1e-2)
    if (g_adebug)
        fprintf(stderr, "[pp_attn] B=%d Nq=%d Nkv=%d D=%d dtype=%d causal=%d tol=%.1e -> %s\n", d.B, d.Nq, d.Nkv,
                d.D, (int)d.dtype, d.causal, d.tol,
                !fused ? "stream" : (!f32 ? "fused-16bit" : (x3 ? "fused-fp32-3xtf32" : "fused-fp32-tf32")));
    if (!fused) return run_stream(d, Q, K, V, O, stream);
    int rc;
    if (f32) {
        if (d.D == 64) rc = x3 ? launch_flash_f32<64, 3>(d, Q, K, V, O, stream) : launch_flash_f32<64, 1>(d, Q, K, V, O, stream);
        else           rc = x3 ? launch_flash_f32<128, 3>(d, Q, K, V, O, stream) : launch_flash_f32<128, 1>(d, Q, K, V, O, stream);
    } else if (d.dtype == PP_FP16) {
        rc = d.D == 64 ? launch_flash<__half, 64>(d, Q, K, V, O, stream) : launch_flash<__half, 128>(d, Q, K, V, O, stream);
    } else {
        rc = d.D == 64 ? launch_flash<__nv_bfloat16, 64>(d, Q, K, V, O, stream)
                       : launch_flash<__nv_bfloat16, 128>(d, Q, K, V, O, stream);
    }
    if (g_adebug) fprintf(stderr, "[pp_attn]   key splits = %d\n", g_last_splits);   // b-v2
    return rc;
}

extern "C" void pp_attn_finalize(void) {
    if (g_part) cudaFree(g_part);
    g_part = nullptr; g_part_cap = 0;
    if (g_S) cudaFree(g_S);
    g_S = nullptr; g_S_cap = 0;
}