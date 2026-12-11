// gemm_device.cuh -- device-side building blocks of the pp GEMM library.
//
// Self-contained: another .cu file (e.g. attn.cu) can #include this header and
// build its own fused kernel from the pieces below.
//
// Layers (bottom to top):
//   1. scalar helpers         load_as_double / store_from_double / dot_fp64
//   2. PTX primitives         cp.async, ldmatrix, mma.sync (only place with asm)
//   3. MMA element traits     Mma<__half>, Mma<__nv_bfloat16>, Mma<int8_t>
//   4. warp-level fragments   load A / B fragments from shared memory, mma,
//                             accumulator (row, col) mapping, accumulator -> A
//   5. block-level copies     global -> shared tile copy (async, row predicate)
//   6. block-level GEMM       tc_mainloop(): pipelined 128x128 tile GEMM over
//                             "packed" K-contiguous operands (used by gemm.cu)
//
// Geometry convention used everywhere: shared-memory tiles are stored
// row-major in BYTES. One MMA "k-step" covers 32 bytes of K, i.e. k16 for
// 16-bit types (m16n8k16) and k32 for int8 (m16n8k32). Because of this the
// same addressing code serves FP16, BF16 and INT8.
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <type_traits>
#include "pp_gemm.h"

namespace ppg {

// ---------------------------------------------------------------------------
// 1. scalar helpers
// ---------------------------------------------------------------------------
__host__ __device__ inline int dtype_size(pp_dtype_t t) {
    return t == PP_FP64 ? 8 : (t == PP_FP32 ? 4 : 2);
}

__device__ __forceinline__ double load_as_double(const void *p, pp_dtype_t t, int64_t i) {
    switch (t) {
        case PP_FP16: return (double)__half2float(((const __half *)p)[i]);
        case PP_BF16: return (double)__bfloat162float(((const __nv_bfloat16 *)p)[i]);
        case PP_FP32: return (double)((const float *)p)[i];
        default:      return ((const double *)p)[i];
    }
}

__device__ __forceinline__ void store_from_double(void *p, pp_dtype_t t, int64_t i, double v) {
    switch (t) {
        case PP_FP16: ((__half *)p)[i] = __double2half(v); break;
        case PP_BF16: ((__nv_bfloat16 *)p)[i] = __double2bfloat16(v); break;
        case PP_FP32: ((float *)p)[i] = (float)v; break;
        default:      ((double *)p)[i] = v; break;
    }
}

// Typed loads (compile-time type) used by the faster kernels.
template <class T> __device__ __forceinline__ double to_double(T v);
template <> __device__ __forceinline__ double to_double<__half>(__half v) { return (double)__half2float(v); }
template <> __device__ __forceinline__ double to_double<__nv_bfloat16>(__nv_bfloat16 v) { return (double)__bfloat162float(v); }
template <> __device__ __forceinline__ double to_double<float>(float v) { return (double)v; }
template <> __device__ __forceinline__ double to_double<double>(double v) { return v; }

template <class T> __device__ __forceinline__ float to_float(T v) { return (float)to_double<T>(v); }
template <> __device__ __forceinline__ float to_float<__half>(__half v) { return __half2float(v); }
template <> __device__ __forceinline__ float to_float<__nv_bfloat16>(__nv_bfloat16 v) { return __bfloat162float(v); }
template <> __device__ __forceinline__ float to_float<float>(float v) { return v; }

// Kept from the provided starter code (the naive path uses it).
__device__ inline double dot_fp64(const void *A, const void *B, pp_dtype_t t, int K,
                                  int64_t a_off, int64_t a_step, int64_t b_off, int64_t b_step) {
    double acc = 0.0;
    for (int k = 0; k < K; ++k)
        acc = fma(load_as_double(A, t, a_off + (int64_t)k * a_step),
                  load_as_double(B, t, b_off + (int64_t)k * b_step), acc);
    return acc;
}

// ---------------------------------------------------------------------------
// 2. PTX primitives
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t smem_u32(const void *p) {
    return (uint32_t)__cvta_generic_to_shared(p);
}

// 16-byte async copy global -> shared. If !pred, the 16 bytes are zero-filled
// and gmem is not read (it must still be a valid-looking address).
__device__ __forceinline__ void cp_async16(void *smem, const void *gmem, bool pred = true) {
    int n = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_u32(smem)), "l"(gmem), "r"(n));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

__device__ __forceinline__ void ldsm_x4(uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3, const void *p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3, const void *p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_u32(p)));
}

__device__ __forceinline__ void mma_f16_f32(float c[4], const uint32_t a[4], const uint32_t b[2]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ void mma_bf16_f32(float c[4], const uint32_t a[4], const uint32_t b[2]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ void mma_s8_s32(int c[4], const uint32_t a[4], const uint32_t b[2]) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// HW4-b (FP32 attention): TF32 tensor-core MMA m16n8k8 and FP32 -> TF32 rounding.
__device__ __forceinline__ void mma_tf32_f32(float c[4], const uint32_t a[4], const uint32_t b[2]) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ uint32_t cvt_tf32(float x) {
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;\n" : "=r"(r) : "f"(x));
    return r;
}

// ---------------------------------------------------------------------------
// 3. MMA element traits
// ---------------------------------------------------------------------------
template <class T> struct Mma;
template <> struct Mma<__half> {
    using Acc = float;
    static constexpr int K_PER_STEP = 16;
    static __device__ __forceinline__ void mma(float c[4], const uint32_t a[4], const uint32_t b[2]) { mma_f16_f32(c, a, b); }
};
template <> struct Mma<__nv_bfloat16> {
    using Acc = float;
    static constexpr int K_PER_STEP = 16;
    static __device__ __forceinline__ void mma(float c[4], const uint32_t a[4], const uint32_t b[2]) { mma_bf16_f32(c, a, b); }
};
template <> struct Mma<int8_t> {
    using Acc = int;
    static constexpr int K_PER_STEP = 32;
    static __device__ __forceinline__ void mma(int c[4], const uint32_t a[4], const uint32_t b[2]) { mma_s8_s32(c, a, b); }
};

// ---------------------------------------------------------------------------
// 4. warp-level fragments
// ---------------------------------------------------------------------------
// All smem pointers are byte pointers; ld is the row pitch in bytes (must be a
// multiple of 16). kb is a byte offset along K (multiple of 32 = one k-step).
//
// A fragment (16 x kstep) from a row-major [m][k] tile.
__device__ __forceinline__ void frag_a(uint32_t a[4], const char *s, int ld, int row0, int kb) {
    int lane = threadIdx.x & 31;
    const char *p = s + (row0 + (lane & 15)) * ld + kb + (lane >> 4) * 16;
    ldsm_x4(a[0], a[1], a[2], a[3], p);
}
// Two B fragments (n = n0..n0+15, i.e. two n8 tiles) from a [n][k] tile
// (K contiguous; this is the "B^T row-major" layout, e.g. K in Q K^T).
__device__ __forceinline__ void frag_b_nk(uint32_t b0[2], uint32_t b1[2], const char *s, int ld, int n0, int kb) {
    int lane = threadIdx.x & 31;
    const char *p = s + (n0 + (lane & 7) + ((lane >> 4) << 3)) * ld + kb + ((lane >> 3) & 1) * 16;
    ldsm_x4(b0[0], b0[1], b1[0], b1[1], p);
}
// Two B fragments from a [k][n] tile (N contiguous, e.g. V in P V).
// 16-bit types only. Here k0 is a row index and nb a byte offset along N.
__device__ __forceinline__ void frag_b_kn(uint32_t b0[2], uint32_t b1[2], const char *s, int ld, int k0, int nb) {
    int lane = threadIdx.x & 31;
    const char *p = s + (k0 + (lane & 7) + (((lane >> 3) & 1) << 3)) * ld + nb + (lane >> 4) * 16;
    ldsm_x4_t(b0[0], b0[1], b1[0], b1[1], p);
}

// Accumulator element mapping for an m16n8 tile: element r (0..3) of lane
// belongs to (row, col) = (frag_row(r), frag_col(r)) inside the 16x8 tile.
__device__ __forceinline__ int frag_row(int r) { return ((threadIdx.x & 31) >> 2) + ((r >> 1) << 3); }
__device__ __forceinline__ int frag_col(int r) { return ((threadIdx.x & 31) & 3) * 2 + (r & 1); }

// Turn two float accumulator tiles (16x8 each, adjacent along N) into one
// A fragment (16 x k16) of the next product -- the S/P -> P V trick.
__device__ __forceinline__ uint32_t pack_half2(float x, float y) {
    __half2 h = __floats2half2_rn(x, y);
    return *reinterpret_cast<uint32_t *>(&h);
}
__device__ __forceinline__ uint32_t pack_bf162(float x, float y) {
    __nv_bfloat162 h = __floats2bfloat162_rn(x, y);
    return *reinterpret_cast<uint32_t *>(&h);
}
template <class T>
__device__ __forceinline__ void acc_to_frag_a(uint32_t a[4], const float c0[4], const float c1[4]) {
    if constexpr (std::is_same<T, __half>::value) {
        a[0] = pack_half2(c0[0], c0[1]); a[1] = pack_half2(c0[2], c0[3]);
        a[2] = pack_half2(c1[0], c1[1]); a[3] = pack_half2(c1[2], c1[3]);
    } else {
        a[0] = pack_bf162(c0[0], c0[1]); a[1] = pack_bf162(c0[2], c0[3]);
        a[2] = pack_bf162(c1[0], c1[1]); a[3] = pack_bf162(c1[2], c1[3]);
    }
}

// Warp tile product: acc[MT][NT] += A(MT*16 x KSTEPS*kstep) * B^T, where
// A is [m][k] in smem and B is [n][k] in smem (both K-contiguous).
template <class T, int MT, int NT, int KSTEPS>
__device__ __forceinline__ void warp_mma_nk(typename Mma<T>::Acc (&acc)[MT][NT][4],
                                            const char *sA, int ldA, int row0,
                                            const char *sB, int ldB, int col0, int kb0 = 0) {
    static_assert(NT % 2 == 0, "NT must be even");
#pragma unroll
    for (int ks = 0; ks < KSTEPS; ++ks) {
        uint32_t a[MT][4], b[NT][2];
#pragma unroll
        for (int i = 0; i < MT; ++i) frag_a(a[i], sA, ldA, row0 + i * 16, kb0 + ks * 32);
#pragma unroll
        for (int j = 0; j < NT; j += 2) frag_b_nk(b[j], b[j + 1], sB, ldB, col0 + j * 8, kb0 + ks * 32);
#pragma unroll
        for (int i = 0; i < MT; ++i)
#pragma unroll
            for (int j = 0; j < NT; ++j) Mma<T>::mma(acc[i][j], a[i], b[j]);
    }
}

// HW4-b: acc[NT] += A(16 x KSTEPS*16, already in registers, e.g. P from acc_to_frag_a)
//        * B(KSTEPS*16 x NT*8) where B is a [k][n] smem tile (N contiguous, e.g. V).
// 16-bit types only. k0 = first k row in the tile, n0 = first n column (elements).
template <class T, int NT, int KSTEPS>
__device__ __forceinline__ void warp_mma_reg_kn(float (&acc)[NT][4], const uint32_t (&a)[KSTEPS][4],
                                                const char *sB, int ldB, int k0, int n0) {
    static_assert(NT % 2 == 0, "NT must be even");
    static_assert(sizeof(T) == 2, "16-bit types only");
#pragma unroll
    for (int ks = 0; ks < KSTEPS; ++ks)
#pragma unroll
        for (int j = 0; j < NT; j += 2) {
            uint32_t b0[2], b1[2];
            frag_b_kn(b0, b1, sB, ldB, k0 + ks * 16, (n0 + j * 8) * (int)sizeof(T));
            Mma<T>::mma(acc[j], a[ks], b0);
            Mma<T>::mma(acc[j + 1], a[ks], b1);
        }
}

// HW4-b (FP32): split-TF32 products. x = hi + lo with hi = tf32(x), lo = tf32(x - hi);
// a*b ~= ah*bh + ah*bl + al*bh  (SPLIT = 3, ~FP32 accuracy) or ah*bh (SPLIT = 1, TF32).
// The same fragment loaders work for FP32 tiles: one k-step = 32 bytes = k8 of TF32,
// and ldmatrix delivers word (row, col) = (lane/4, lane%4) of each 8x4 FP32 sub-matrix,
// which is exactly the m16n8k8 TF32 A / B fragment layout.
template <int SPLIT>
__device__ __forceinline__ void tf32_split(uint32_t raw, uint32_t &hi, uint32_t &lo) {
    float x = __uint_as_float(raw);
    hi = cvt_tf32(x);
    lo = SPLIT == 3 ? cvt_tf32(x - __uint_as_float(hi)) : 0u;
}
template <int SPLIT>
__device__ __forceinline__ void mma_tf32_split(float c[4], const uint32_t ah[4], const uint32_t al[4],
                                               const uint32_t bh[2], const uint32_t bl[2]) {
    if (SPLIT == 3) { mma_tf32_f32(c, ah, bl); mma_tf32_f32(c, al, bh); }   // small terms first
    mma_tf32_f32(c, ah, bh);
}

// acc[MT][NT] += A * B^T with FP32 tiles in smem: A [m][k], B [n][k] (K contiguous).
template <int SPLIT, int MT, int NT, int KSTEPS>
__device__ __forceinline__ void warp_mma_nk_f32(float (&acc)[MT][NT][4],
                                                const char *sA, int ldA, int row0,
                                                const char *sB, int ldB, int col0, int kb0 = 0) {
    static_assert(NT % 2 == 0, "NT must be even");
#pragma unroll
    for (int ks = 0; ks < KSTEPS; ++ks) {
        uint32_t ah[MT][4], al[MT][4], bh[NT][2], bl[NT][2];
#pragma unroll
        for (int i = 0; i < MT; ++i) {
            uint32_t r[4];
            frag_a(r, sA, ldA, row0 + i * 16, kb0 + ks * 32);
#pragma unroll
            for (int q = 0; q < 4; ++q) tf32_split<SPLIT>(r[q], ah[i][q], al[i][q]);
        }
#pragma unroll
        for (int j = 0; j < NT; j += 2) {
            uint32_t r0[2], r1[2];
            frag_b_nk(r0, r1, sB, ldB, col0 + j * 8, kb0 + ks * 32);
#pragma unroll
            for (int q = 0; q < 2; ++q) { tf32_split<SPLIT>(r0[q], bh[j][q], bl[j][q]); tf32_split<SPLIT>(r1[q], bh[j + 1][q], bl[j + 1][q]); }
        }
#pragma unroll
        for (int i = 0; i < MT; ++i)
#pragma unroll
            for (int j = 0; j < NT; ++j) mma_tf32_split<SPLIT>(acc[i][j], ah[i], al[i], bh[j], bl[j]);
    }
}

// acc[NT] += P * B where P is a 16 x (KT*8) FP32 accumulator (KT m16n8 tiles, e.g. the
// softmax probabilities) and B is a [k][n] FP32 smem tile (N contiguous, e.g. V).
// The accumulator layout gives each thread keys 2t, 2t+1 of a tile; the TF32 A fragment
// wants k = t, t+4. Since a dot product does not depend on the order of its terms,
// k positions (t, t+4) are mapped to keys (2t, 2t+1) for BOTH operands: exact same sum.
template <int SPLIT, int NT, int KT>
__device__ __forceinline__ void warp_mma_acc_kn_f32(float (&acc)[NT][4], const float (&p)[KT][4],
                                                    const char *sB, int ldB, int k0, int n0) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int kt = 0; kt < KT; ++kt) {
        uint32_t ah[4], al[4];
        tf32_split<SPLIT>(__float_as_uint(p[kt][0]), ah[0], al[0]);   // (row g,   key 2t)
        tf32_split<SPLIT>(__float_as_uint(p[kt][2]), ah[1], al[1]);   // (row g+8, key 2t)
        tf32_split<SPLIT>(__float_as_uint(p[kt][1]), ah[2], al[2]);   // (row g,   key 2t+1)
        tf32_split<SPLIT>(__float_as_uint(p[kt][3]), ah[3], al[3]);   // (row g+8, key 2t+1)
        const float *r0 = reinterpret_cast<const float *>(sB + (k0 + kt * 8 + 2 * t) * ldB) + n0 + g;
        const float *r1 = reinterpret_cast<const float *>(sB + (k0 + kt * 8 + 2 * t + 1) * ldB) + n0 + g;
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            uint32_t bh[2], bl[2];
            tf32_split<SPLIT>(__float_as_uint(r0[j * 8]), bh[0], bl[0]);
            tf32_split<SPLIT>(__float_as_uint(r1[j * 8]), bh[1], bl[1]);
            mma_tf32_split<SPLIT>(acc[j], ah, al, bh, bl);
        }
    }
}

// ---------------------------------------------------------------------------
// 5. block-level copies
// ---------------------------------------------------------------------------
// Copy a ROWS x ROW_BYTES tile from global (row pitch g_ld bytes) to shared
// (row pitch s_ld bytes) with cp.async. Rows >= rows_valid are zero-filled.
// ROW_BYTES must be a multiple of 16 and the global rows 16-byte aligned.
template <int ROWS, int ROW_BYTES, int NTHREADS>
__device__ __forceinline__ void tile_copy_async(char *s, int s_ld, const char *g, int64_t g_ld, int rows_valid) {
    constexpr int CPR = ROW_BYTES / 16;      // chunks per row
    constexpr int TOTAL = ROWS * CPR;
#pragma unroll
    for (int c = threadIdx.x; c < TOTAL; c += NTHREADS) {
        int r = c / CPR, cb = (c % CPR) * 16;
        bool ok = r < rows_valid;
        const char *src = g + (ok ? (int64_t)r * g_ld : 0) + cb;
        cp_async16(s + r * s_ld + cb, src, ok);
    }
}

// ---------------------------------------------------------------------------
// 6. block-level GEMM over packed operands
// ---------------------------------------------------------------------------
// Packed operand layout (produced by gemm.cu's pack kernels):
//   A_pk : [slice][rows_pad][Kp] elements of T, K contiguous, zero padded
//   B_pk : [slice][cols_pad][Kp]  (i.e. op(B)^T), same rules
// A "pair list" lets one launch compute  sum_p A_slice[pa[p]] * B_slice[pb[p]]^T
// by treating the pairs as one long K loop (used for split-precision).
// v18: the tile shape is a template so a kernel can pick its own (default = TcConfig).
template <int BM_, int BN_, int BKB_, int STAGES_, int WM_, int WN_, int THREADS_ = 256>
struct TcCfg {
    static constexpr int BM = BM_, BN = BN_;
    static constexpr int BKB = BKB_;        // bytes of K per stage (BKB/32 k-steps)
    static constexpr int STAGES = STAGES_;
    static constexpr int THREADS = THREADS_;
    static constexpr int WM = WM_, WN = WN_;  // warp tile
    static constexpr int MT = WM / 16, NT = WN / 8;
    static constexpr int LDS = BKB + 16;    // padded smem row pitch: conflict-free ldmatrix
    static constexpr int STAGE_BYTES = (BM + BN) * LDS;
    static constexpr int SMEM_BYTES = STAGES * STAGE_BYTES;
    static_assert((BM / WM) * (BN / WN) * 32 == THREADS, "warp grid must match THREADS");
};
// default: 128x128 block, 8 warps (2 x 4) of 64x32, 4 stages, 80 KiB smem
using TcConfig = TcCfg<128, 128, 64, 4, 64, 32>;
// v18: big INT8 tile for Ozaki: 256x128 block, 16 warps (4 x 4) of 64x32, 3 stages, 90 KiB smem
//      (64x64 warp tiles would need ~300 registers and spill; 16 warps keep the 64x32 warp tile)
using TcConfigBig = TcCfg<256, 128, 64, 3, 64, 32, 512>;

constexpr int TC_MAX_PAIRS = 16;
struct TcOperands {
    const char *A, *B;          // packed buffers (bytes)
    int64_t pitchA, pitchB;     // row pitch in bytes (= Kp * sizeof(T))
    int64_t sliceA, sliceB;     // bytes between slices
    int64_t batchA, batchB;     // bytes between batches
    int kbpp;                   // k-blocks (of BKB bytes) per pair
    int npairs;
    unsigned char pa[TC_MAX_PAIRS], pb[TC_MAX_PAIRS];
};

// Computes the block tile at (row0, col0) of batch b, over flattened k-blocks
// [kb_begin, kb_end). Result is left in acc (warp tile 64x32 per warp).
template <class T, class C = TcConfig>
__device__ __forceinline__ void tc_mainloop(typename Mma<T>::Acc (&acc)[C::MT][C::NT][4],
                                            char *smem, const TcOperands &op, int b,
                                            int row0, int col0, int kb_begin, int kb_end) {
    const int warp = threadIdx.x >> 5;
    const int wm = warp / (C::BN / C::WN), wn = warp % (C::BN / C::WN);
#pragma unroll
    for (int i = 0; i < C::MT; ++i)
#pragma unroll
        for (int j = 0; j < C::NT; ++j)
#pragma unroll
            for (int r = 0; r < 4; ++r) acc[i][j][r] = 0;

    const char *Ab = op.A + (int64_t)b * op.batchA + (int64_t)row0 * op.pitchA;
    const char *Bb = op.B + (int64_t)b * op.batchB + (int64_t)col0 * op.pitchB;

    auto load_stage = [&](int stage, int kb) {
        int p = kb / op.kbpp, kk = kb - p * op.kbpp;
        const char *ga = Ab + op.pa[p] * op.sliceA + (int64_t)kk * C::BKB;
        const char *gb = Bb + op.pb[p] * op.sliceB + (int64_t)kk * C::BKB;
        char *sA = smem + stage * C::STAGE_BYTES;
        char *sB = sA + C::BM * C::LDS;
        tile_copy_async<C::BM, C::BKB, C::THREADS>(sA, C::LDS, ga, op.pitchA, C::BM);
        tile_copy_async<C::BN, C::BKB, C::THREADS>(sB, C::LDS, gb, op.pitchB, C::BN);
    };

    const int nkb = kb_end - kb_begin;
#pragma unroll
    for (int s = 0; s < C::STAGES - 1; ++s) {
        if (s < nkb) load_stage(s, kb_begin + s);
        cp_async_commit();
    }
    for (int it = 0; it < nkb; ++it) {
        cp_async_wait<C::STAGES - 2>();
        __syncthreads();
        int nx = it + C::STAGES - 1;
        if (nx < nkb) load_stage(nx % C::STAGES, kb_begin + nx);
        cp_async_commit();
        const char *sA = smem + (it % C::STAGES) * C::STAGE_BYTES;
        const char *sB = sA + C::BM * C::LDS;
        warp_mma_nk<T, C::MT, C::NT, C::BKB / 32>(acc, sA, C::LDS, wm * C::WM, sB, C::LDS, wn * C::WN);
    }
    cp_async_wait<0>();
    __syncthreads();
}

// (row, col) inside the block tile of accumulator element acc[i][j][r].
template <class C = TcConfig>
__device__ __forceinline__ int tc_acc_row(int i, int r) {
    int warp = threadIdx.x >> 5;
    return (warp / (C::BN / C::WN)) * C::WM + i * 16 + frag_row(r);
}
template <class C = TcConfig>
__device__ __forceinline__ int tc_acc_col(int j, int r) {
    int warp = threadIdx.x >> 5;
    return (warp % (C::BN / C::WN)) * C::WN + j * 8 + frag_col(r);
}

}  // namespace ppg