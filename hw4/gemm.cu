// gemm.cu -- STEP v2: v0f + register blocking (8x8 outputs per thread), still no shared memory
//
// Based on v0f: operands are read straight from global memory (through L1) in
// their original layout, no packing, no shared memory, FP32 FMA.
// The ONLY change from v0f: each thread computes an 8x8 block of C instead of
// one element. Per k it loads 8 values of op(A) and 8 values of op(B) into
// registers and does 8*8 = 64 FMAs with them:
//   v0f: 2 loads per FMA        v2:  16 loads / 64 FMA = 0.25 loads per FMA
// Thread (tx, ty) of a 16x16 block owns rows ty + 16*p and columns tx + 16*q
// (p, q = 0..7) of the block's 128x128 tile, so a warp still reads A as a
// broadcast and B as consecutive addresses (same access pattern as v0f).
// Every other input type falls back to the provided naive FP64 kernel.
#include "gemm_device.cuh"

using namespace ppg;

// ---------------------------------------------------------------- naive fallback (provided code)
__global__ void naive_gemm_kernel(pp_gemm_desc d, const void *A, const void *B, void *C) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int b = blockIdx.z;
    if (i >= d.M || j >= d.N) return;
    int64_t a_off = (int64_t)b * d.strideA + (d.opA == PP_OP_N ? (int64_t)i * d.lda : i);
    int64_t a_step = d.opA == PP_OP_N ? 1 : d.lda;
    int64_t b_off = (int64_t)b * d.strideB + (d.opB == PP_OP_N ? j : (int64_t)j * d.ldb);
    int64_t b_step = d.opB == PP_OP_N ? d.ldb : 1;
    double acc = ppg::dot_fp64(A, B, d.typeAB, d.K, a_off, a_step, b_off, b_step);
    int64_t c_idx = (int64_t)b * d.strideC + (int64_t)i * d.ldc + j;
    double r = d.alpha * acc;
    if (d.beta != 0.0) r += d.beta * ppg::load_as_double(C, d.typeC, c_idx);
    ppg::store_from_double(C, d.typeC, c_idx, r);
}

// ---------------------------------------------------------------- STEP v2 kernel
constexpr int TM = 8, TN = 8;            // outputs per thread (rows x cols)
constexpr int BDX = 16, BDY = 16;        // threads per block
constexpr int BM = BDY * TM, BN = BDX * TN;   // 128 x 128 block tile

template <class T>
__global__ void __launch_bounds__(BDX * BDY) k_v2_regblock(pp_gemm_desc d, const T *A, const T *B, void *C) {
    int tx = threadIdx.x, ty = threadIdx.y, b = blockIdx.z;
    int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const T *Ab = A + (int64_t)b * d.strideA;
    const T *Bb = B + (int64_t)b * d.strideB;
    // op(A)(i,k) = Ab[i*sai + k*sak] ; op(B)(k,j) = Bb[k*sbk + j*sbj]
    int64_t sai = d.opA == PP_OP_N ? d.lda : 1, sak = d.opA == PP_OP_N ? 1 : d.lda;
    int64_t sbk = d.opB == PP_OP_N ? d.ldb : 1, sbj = d.opB == PP_OP_N ? 1 : d.ldb;

    int64_t aoff[TM], boff[TN];
    bool aok[TM], bok[TN];
#pragma unroll
    for (int p = 0; p < TM; ++p) { int i = m0 + ty + BDY * p; aok[p] = i < d.M; aoff[p] = (int64_t)(aok[p] ? i : 0) * sai; }
#pragma unroll
    for (int q = 0; q < TN; ++q) { int j = n0 + tx + BDX * q; bok[q] = j < d.N; boff[q] = (int64_t)(bok[q] ? j : 0) * sbj; }

    float acc[TM][TN] = {};
    for (int k = 0; k < d.K; ++k) {
        float a[TM], bb[TN];
#pragma unroll
        for (int p = 0; p < TM; ++p) a[p] = aok[p] ? to_float(Ab[aoff[p] + (int64_t)k * sak]) : 0.f;
#pragma unroll
        for (int q = 0; q < TN; ++q) bb[q] = bok[q] ? to_float(Bb[(int64_t)k * sbk + boff[q]]) : 0.f;
#pragma unroll
        for (int p = 0; p < TM; ++p)
#pragma unroll
            for (int q = 0; q < TN; ++q) acc[p][q] = fmaf(a[p], bb[q], acc[p][q]);
    }

    // epilogue (same as v0f): C = alpha * acc + beta * C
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

// ---------------------------------------------------------------- host
extern "C" int pp_gemm_init(void) { return 0; }

extern "C" int pp_gemm(const pp_gemm_desc *desc, const void *A, const void *B, void *C, cudaStream_t stream) {
    pp_gemm_desc d = *desc;
    if (d.batch <= 1) { d.batch = 1; d.strideA = d.strideB = d.strideC = 0; }
    if (d.typeAB == PP_FP16 || d.typeAB == PP_BF16) {
        dim3 block(BDX, BDY);
        dim3 grid((d.N + BN - 1) / BN, (d.M + BM - 1) / BM, d.batch);
        if (d.typeAB == PP_FP16)
            k_v2_regblock<__half><<<grid, block, 0, stream>>>(d, (const __half *)A, (const __half *)B, C);
        else
            k_v2_regblock<__nv_bfloat16><<<grid, block, 0, stream>>>(d, (const __nv_bfloat16 *)A, (const __nv_bfloat16 *)B, C);
    } else {
        dim3 block(16, 16);
        dim3 grid((d.N + 15) / 16, (d.M + 15) / 16, d.batch);
        naive_gemm_kernel<<<grid, block, 0, stream>>>(d, A, B, C);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : 1;
}

extern "C" void pp_gemm_finalize(void) {}