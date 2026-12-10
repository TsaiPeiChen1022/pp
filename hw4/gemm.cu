// gemm.cu -- STEP v4: v3 + prefetching the next tile into registers
//
// Based on v3: 128x128 block tile, 8x8 outputs per thread, BK = 16 shared-memory
// tiles, FP32 FMA, no packing, operands read in their original layout.
// The ONLY change from v3: the global loads of tile t+1 are issued BEFORE the
// FMAs of tile t, into registers (raw FP16/BF16 values, not yet converted), so
// they travel while the block computes. After the compute + __syncthreads, the
// registers are converted and written to shared memory.
//   v3: load tile t -> wait -> store smem -> sync -> compute t -> sync
//   v4: [loads of t+1 in flight] compute t -> sync -> store t+1 to smem -> sync
// The values are kept in their original 16-bit type until they are stored:
// converting them right after the load would make the thread wait for the data
// immediately and destroy the overlap.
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

// ---------------------------------------------------------------- STEP v4 kernel
constexpr int TM = 8, TN = 8;            // outputs per thread (rows x cols), same as v3
constexpr int BDX = 16, BDY = 16;        // threads per block, same as v3
constexpr int BM = BDY * TM, BN = BDX * TN;   // 128 x 128 block tile, same as v3
constexpr int BK = 16;                   // k-steps per shared-memory tile, same as v3
constexpr int PAD = 4;                   // smem row padding (floats), same as v3
constexpr int NT = BDX * BDY;
constexpr int LA = BM * BK / NT;         // elements of A each thread loads per tile (8)
constexpr int LB = BN * BK / NT;         // elements of B each thread loads per tile (8)

template <class T>
__global__ void __launch_bounds__(NT) k_v4_prefetch(pp_gemm_desc d, const T *A, const T *B, void *C) {
    __shared__ float As[BK][BM + PAD];   // As[k][i] = op(A)(m0 + i, k0 + k)
    __shared__ float Bs[BK][BN + PAD];   // Bs[k][j] = op(B)(k0 + k, n0 + j)
    int tx = threadIdx.x, ty = threadIdx.y, tid = ty * BDX + tx, b = blockIdx.z;
    int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const T *Ab = A + (int64_t)b * d.strideA;
    const T *Bb = B + (int64_t)b * d.strideB;

    // tile coordinates this thread is responsible for (same mapping as v3)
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

    T ra[LA], rb[LB];                    // prefetch registers (raw 16-bit values)
    T zero;
    *reinterpret_cast<unsigned short *>(&zero) = 0;

    // issue the global loads of the tile starting at k0 (no conversion here)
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
    // convert and write the prefetched values to shared memory
    auto store_smem = [&]() {
#pragma unroll
        for (int t = 0; t < LA; ++t) As[ak[t]][ai[t]] = to_float(ra[t]);
#pragma unroll
        for (int t = 0; t < LB; ++t) Bs[bk[t]][bj[t]] = to_float(rb[t]);
    };

    float acc[TM][TN] = {};
    load_regs(0);
    store_smem();
    __syncthreads();
    for (int k0 = 0; k0 < d.K; k0 += BK) {
        bool more = k0 + BK < d.K;
        if (more) load_regs(k0 + BK);    // in flight during the FMAs below

        // ---- compute BK k-steps from shared memory (same as v3)
#pragma unroll
        for (int k = 0; k < BK; ++k) {
            float a[TM], bb[TN];
#pragma unroll
            for (int p = 0; p < TM; ++p) a[p] = As[k][ty + BDY * p];
#pragma unroll
            for (int q = 0; q < TN; ++q) bb[q] = Bs[k][tx + BDX * q];
#pragma unroll
            for (int p = 0; p < TM; ++p)
#pragma unroll
                for (int q = 0; q < TN; ++q) acc[p][q] = fmaf(a[p], bb[q], acc[p][q]);
        }
        __syncthreads();                 // everyone is done reading this tile
        if (more) {
            store_smem();                // the loads have (mostly) arrived by now
            __syncthreads();
        }
    }

    // epilogue (same as v3): C = alpha * acc + beta * C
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
            k_v4_prefetch<__half><<<grid, block, 0, stream>>>(d, (const __half *)A, (const __half *)B, C);
        else
            k_v4_prefetch<__nv_bfloat16><<<grid, block, 0, stream>>>(d, (const __nv_bfloat16 *)A, (const __nv_bfloat16 *)B, C);
    } else {
        dim3 block(16, 16);
        dim3 grid((d.N + 15) / 16, (d.M + 15) / 16, d.batch);
        naive_gemm_kernel<<<grid, block, 0, stream>>>(d, A, B, C);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : 1;
}

extern "C" void pp_gemm_finalize(void) {}