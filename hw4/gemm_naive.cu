// gemm_naive.cu -- a correct but very slow pp_gemm.
//
// One thread per output element, everything computed in FP64. It meets every
// tolerance but is far too slow for the larger cases. To start:
//   cp gemm_naive.cu gemm.cu
// and keep gemm_device.cuh next to it.
#include "gemm_device.cuh"

__global__ void naive_gemm_kernel(pp_gemm_desc d, const void *A, const void *B, void *C) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int b = blockIdx.z;
    if (i >= d.M || j >= d.N) return;

    // op(A)(i, k): A[i*lda + k] if N, A[k*lda + i] if T
    int64_t a_off = (int64_t)b * d.strideA + (d.opA == PP_OP_N ? (int64_t)i * d.lda : i);
    int64_t a_step = d.opA == PP_OP_N ? 1 : d.lda;
    // op(B)(k, j): B[k*ldb + j] if N, B[j*ldb + k] if T
    int64_t b_off = (int64_t)b * d.strideB + (d.opB == PP_OP_N ? j : (int64_t)j * d.ldb);
    int64_t b_step = d.opB == PP_OP_N ? d.ldb : 1;

    double acc = ppg::dot_fp64(A, B, d.typeAB, d.K, a_off, a_step, b_off, b_step);
    int64_t c_idx = (int64_t)b * d.strideC + (int64_t)i * d.ldc + j;
    double r = d.alpha * acc;
    if (d.beta != 0.0) r += d.beta * ppg::load_as_double(C, d.typeC, c_idx);   // C must not be read when beta == 0
    ppg::store_from_double(C, d.typeC, c_idx, r);
}

extern "C" int pp_gemm_init(void) { return 0; }

extern "C" int pp_gemm(const pp_gemm_desc *desc, const void *A, const void *B, void *C, cudaStream_t stream) {
    pp_gemm_desc d = *desc;
    if (d.batch == 1) d.strideA = d.strideB = d.strideC = 0;
    dim3 block(16, 16);
    dim3 grid((d.N + 15) / 16, (d.M + 15) / 16, d.batch);
    naive_gemm_kernel<<<grid, block, 0, stream>>>(d, A, B, C);
    return cudaGetLastError() == cudaSuccess ? 0 : 1;
}

extern "C" void pp_gemm_finalize(void) {}
