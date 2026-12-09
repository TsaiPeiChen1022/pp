// gemm.cu -- STEP v0f: naive, but FP32 arithmetic (no shared memory)
//
// Same structure as v0 (one thread per output element, operands read straight
// from global memory in their original layout, no packing, no shared memory).
// The ONLY change from v0: FP16 / BF16 inputs are converted to float and
// accumulated with FP32 FMA instead of FP64. Together with v1 this separates
//   v0 -> v0f : effect of the arithmetic precision (FP64 -> FP32)
//   v0f -> v1 : effect of shared-memory tiling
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

// ---------------------------------------------------------------- STEP v0f kernel
// Identical indexing to naive_gemm_kernel; the dot product runs in FP32.
template <class T>
__global__ void k_v0f_naive_fp32(pp_gemm_desc d, const T *A, const T *B, void *C) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int b = blockIdx.z;
    if (i >= d.M || j >= d.N) return;
    int64_t a_off = (int64_t)b * d.strideA + (d.opA == PP_OP_N ? (int64_t)i * d.lda : i);
    int64_t a_step = d.opA == PP_OP_N ? 1 : d.lda;
    int64_t b_off = (int64_t)b * d.strideB + (d.opB == PP_OP_N ? j : (int64_t)j * d.ldb);
    int64_t b_step = d.opB == PP_OP_N ? d.ldb : 1;
    float acc = 0.f;
    for (int k = 0; k < d.K; ++k)
        acc = fmaf(to_float(A[a_off + (int64_t)k * a_step]), to_float(B[b_off + (int64_t)k * b_step]), acc);
    // epilogue (same as v1..v5): C = alpha * acc + beta * C
    int64_t c_idx = (int64_t)b * d.strideC + (int64_t)i * d.ldc + j;
    double r = d.alpha * (double)acc;
    if (d.beta != 0.0) r += d.beta * load_as_double(C, d.typeC, c_idx);
    store_from_double(C, d.typeC, c_idx, r);
}

// ---------------------------------------------------------------- host
extern "C" int pp_gemm_init(void) { return 0; }

extern "C" int pp_gemm(const pp_gemm_desc *desc, const void *A, const void *B, void *C, cudaStream_t stream) {
    pp_gemm_desc d = *desc;
    if (d.batch <= 1) { d.batch = 1; d.strideA = d.strideB = d.strideC = 0; }
    dim3 block(16, 16);                                   // same launch shape as v0
    dim3 grid((d.N + 15) / 16, (d.M + 15) / 16, d.batch);
    if (d.typeAB == PP_FP16)
        k_v0f_naive_fp32<__half><<<grid, block, 0, stream>>>(d, (const __half *)A, (const __half *)B, C);
    else if (d.typeAB == PP_BF16)
        k_v0f_naive_fp32<__nv_bfloat16><<<grid, block, 0, stream>>>(d, (const __nv_bfloat16 *)A, (const __nv_bfloat16 *)B, C);
    else
        naive_gemm_kernel<<<grid, block, 0, stream>>>(d, A, B, C);
    return cudaGetLastError() == cudaSuccess ? 0 : 1;
}

extern "C" void pp_gemm_finalize(void) {}