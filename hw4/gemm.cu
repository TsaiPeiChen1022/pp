// gemm.cu -- STEP v3: v2 + shared memory (block-cooperative tile loads)
//
// Based on v2: each thread still computes an 8x8 block of C (thread (tx, ty)
// owns rows ty + 16*p and columns tx + 16*q of the block's 128x128 tile), FP32
// FMA, no packing, operands read in their original layout.
// The ONLY change from v2: instead of every thread loading its own 8 + 8 values
// from global memory at every k, the 256 threads of a block first copy a
// 128 x BK tile of op(A) and a BK x 128 tile of op(B) into shared memory
// together (each thread issues 2*BK*128/256 = 16 independent loads in a row),
// then compute BK steps of k from shared memory.
//   v2: per k, wait for global loads (latency) before every 64 FMAs
//   v3: per BK = 16 k-steps, one batch of loads + __syncthreads, then 16*64 FMAs
// The tile loader picks the coalesced direction for each operand layout (N / T).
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

// ---------------------------------------------------------------- STEP v3 kernel
constexpr int TM = 8, TN = 8;            // outputs per thread (rows x cols), same as v2
constexpr int BDX = 16, BDY = 16;        // threads per block, same as v2
constexpr int BM = BDY * TM, BN = BDX * TN;   // 128 x 128 block tile, same as v2
constexpr int BK = 16;                   // k-steps per shared-memory tile
constexpr int PAD = 4;                   // smem row padding (floats): fewer bank conflicts on transposed stores
constexpr int NT = BDX * BDY;

template <class T>
__global__ void __launch_bounds__(NT) k_v3_smem_regblock(pp_gemm_desc d, const T *A, const T *B, void *C) {
    __shared__ float As[BK][BM + PAD];   // As[k][i] = op(A)(m0 + i, k0 + k)
    __shared__ float Bs[BK][BN + PAD];   // Bs[k][j] = op(B)(k0 + k, n0 + j)
    int tx = threadIdx.x, ty = threadIdx.y, tid = ty * BDX + tx, b = blockIdx.z;
    int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const T *Ab = A + (int64_t)b * d.strideA;
    const T *Bb = B + (int64_t)b * d.strideB;

    float acc[TM][TN] = {};
    for (int k0 = 0; k0 < d.K; k0 += BK) {
        // ---- cooperative tile load: global -> shared (converted to float, zero outside the matrix)
#pragma unroll
        for (int t = 0; t < BM * BK / NT; ++t) {
            int e = tid + t * NT, i, k;
            if (d.opA == PP_OP_N) { i = e / BK; k = e % BK; }   // A[i][k]: consecutive threads -> consecutive k
            else                  { k = e / BM; i = e % BM; }   // A[k][i]: consecutive threads -> consecutive i
            int gi = m0 + i, gk = k0 + k;
            float v = 0.f;
            if (gi < d.M && gk < d.K)
                v = to_float(d.opA == PP_OP_N ? Ab[(int64_t)gi * d.lda + gk] : Ab[(int64_t)gk * d.lda + gi]);
            As[k][i] = v;
        }
#pragma unroll
        for (int t = 0; t < BN * BK / NT; ++t) {
            int e = tid + t * NT, j, k;
            if (d.opB == PP_OP_N) { k = e / BN; j = e % BN; }   // B[k][j]: consecutive threads -> consecutive j
            else                  { j = e / BK; k = e % BK; }   // B[j][k]: consecutive threads -> consecutive k
            int gj = n0 + j, gk = k0 + k;
            float v = 0.f;
            if (gj < d.N && gk < d.K)
                v = to_float(d.opB == PP_OP_N ? Bb[(int64_t)gk * d.ldb + gj] : Bb[(int64_t)gj * d.ldb + gk]);
            Bs[k][j] = v;
        }
        __syncthreads();

        // ---- compute BK k-steps from shared memory (same register blocking as v2)
#pragma unroll
        for (int k = 0; k < BK; ++k) {
            float a[TM], bb[TN];
#pragma unroll
            for (int p = 0; p < TM; ++p) a[p] = As[k][ty + BDY * p];    // 2 distinct addresses per warp: broadcast
#pragma unroll
            for (int q = 0; q < TN; ++q) bb[q] = Bs[k][tx + BDX * q];   // consecutive addresses: conflict-free
#pragma unroll
            for (int p = 0; p < TM; ++p)
#pragma unroll
                for (int q = 0; q < TN; ++q) acc[p][q] = fmaf(a[p], bb[q], acc[p][q]);
        }
        __syncthreads();
    }

    // epilogue (same as v2): C = alpha * acc + beta * C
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
            k_v3_smem_regblock<__half><<<grid, block, 0, stream>>>(d, (const __half *)A, (const __half *)B, C);
        else
            k_v3_smem_regblock<__nv_bfloat16><<<grid, block, 0, stream>>>(d, (const __nv_bfloat16 *)A, (const __nv_bfloat16 *)B, C);
    } else {
        dim3 block(16, 16);
        dim3 grid((d.N + 15) / 16, (d.M + 15) / 16, d.batch);
        naive_gemm_kernel<<<grid, block, 0, stream>>>(d, A, B, C);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : 1;
}

extern "C" void pp_gemm_finalize(void) {}