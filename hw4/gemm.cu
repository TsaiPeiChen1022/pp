// gemm.cu -- STEP v1: shared-memory tiling 32x32
//
// Optimization-step version of the library (for the design-process study).
//   * FP16 / BF16 inputs: op(A) and op(B)^T are first packed into K-contiguous,
//     zero-padded buffers (M,N -> multiple of 128, K -> multiple of 32), then
//     the step kernel below computes C = alpha * A_pk * B_pk^T + beta * C.
//   * every other type falls back to the provided naive FP64 kernel.
// The pack kernel and the epilogue are identical in v1..v5, so time differences
// between versions come from the GEMM kernel only.
//
// What this step adds: each block loads a 32x32 tile of A and of B into shared memory once and every thread reuses it 32 times; global loads become coalesced along K.
#include "gemm_device.cuh"
#include <mma.h>
#include <algorithm>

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

static void launch_naive(const pp_gemm_desc &d, const void *A, const void *B, void *C, cudaStream_t st) {
    dim3 block(16, 16);
    dim3 grid((d.N + 15) / 16, (d.M + 15) / 16, d.batch);
    naive_gemm_kernel<<<grid, block, 0, st>>>(d, A, B, C);
}

// ---------------------------------------------------------------- shared helpers
static inline int64_t rup(int64_t x, int64_t m) { return (x + m - 1) / m * m; }

// Workspace (grow-only; the untimed warm-up call does the allocation).
static char *g_ws = nullptr;
static size_t g_ws_cap = 0;
static char *ws_reserve(size_t bytes) {
    if (bytes <= g_ws_cap) return g_ws;
    if (g_ws) cudaFree(g_ws);
    g_ws = nullptr; g_ws_cap = 0;
    if (cudaMalloc(&g_ws, bytes) != cudaSuccess) { cudaGetLastError(); return nullptr; }
    g_ws_cap = bytes;
    return g_ws;
}

// Pack logical X(r, k) = X[r*sr + k*sk] into out[b][Rp][Kp] (K contiguous, zero padded).
template <class T>
__global__ void pack16_kernel(const T *X, int R, int K, int64_t sr, int64_t sk, int64_t sbatch,
                              T *out, int Rp, int Kp) {
    __shared__ T t[32][33];
    T zero;
    *reinterpret_cast<unsigned short *>(&zero) = 0;
    int b = blockIdx.z;
    const T *Xb = X + (int64_t)b * sbatch;
    int r0 = blockIdx.y * 32, k0 = blockIdx.x * 32, tx = threadIdx.x, ty = threadIdx.y;
    if (sk == 1 || sr != 1) {            // read along k (coalesced when sk == 1)
        for (int i = 0; i < 4; ++i) {
            int r = r0 + ty + 8 * i, k = k0 + tx;
            t[ty + 8 * i][tx] = (r < R && k < K) ? Xb[(int64_t)r * sr + (int64_t)k * sk] : zero;
        }
    } else {                             // read along r (coalesced when sr == 1)
        for (int i = 0; i < 4; ++i) {
            int r = r0 + tx, k = k0 + ty + 8 * i;
            t[tx][ty + 8 * i] = (r < R && k < K) ? Xb[(int64_t)r * sr + (int64_t)k * sk] : zero;
        }
    }
    __syncthreads();
    for (int i = 0; i < 4; ++i) {
        int rr = ty + 8 * i;
        out[(int64_t)b * Rp * Kp + (int64_t)(r0 + rr) * Kp + k0 + tx] = t[rr][tx];
    }
}

// Epilogue: C(i,j) = alpha * acc + beta * C(i,j), bounds-checked, any typeC.
__device__ __forceinline__ void epi_store(const pp_gemm_desc &d, void *C, int b, int i, int j, float acc) {
    if (i >= d.M || j >= d.N) return;
    int64_t ci = (int64_t)b * d.strideC + (int64_t)i * d.ldc + j;
    double v = d.alpha * (double)acc;
    if (d.beta != 0.0) v += d.beta * load_as_double(C, d.typeC, ci);
    store_from_double(C, d.typeC, ci, v);
}

struct Packed { int Mp, Np, Kp; int64_t bA, bB; };   // bA, bB: elements per batch

// ---------------------------------------------------------------- STEP v1 kernel
template <class T>
__global__ void k_v1_smem(const T *Ap, const T *Bp, Packed p, pp_gemm_desc d, void *C) {
    __shared__ float As[32][33], Bs[32][33];       // +1 column: no bank conflicts on Bs[tx][kk]
    int b = blockIdx.z, tx = threadIdx.x, ty = threadIdx.y;
    const T *A = Ap + (int64_t)b * p.bA, *B = Bp + (int64_t)b * p.bB;
    int i = blockIdx.y * 32 + ty, j0 = blockIdx.x * 32;
    float s = 0;
    for (int k0 = 0; k0 < p.Kp; k0 += 32) {
        As[ty][tx] = to_float(A[(int64_t)i * p.Kp + k0 + tx]);
        Bs[ty][tx] = to_float(B[(int64_t)(j0 + ty) * p.Kp + k0 + tx]);
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 32; ++kk) s += As[ty][kk] * Bs[tx][kk];
        __syncthreads();
    }
    epi_store(d, C, b, i, j0 + tx, s);
}

template <class T>
static void launch_step(const pp_gemm_desc &d, const Packed &p, const T *Ap, const T *Bp, void *C, cudaStream_t st) {
    k_v1_smem<T><<<dim3(p.Np / 32, p.Mp / 32, d.batch), dim3(32, 32), 0, st>>>(Ap, Bp, p, d, C);
}

// ---------------------------------------------------------------- host
template <class T>
static int run16(const pp_gemm_desc &d, const void *A, const void *B, void *C, cudaStream_t st) {
    Packed p;
    p.Mp = (int)rup(d.M, 128); p.Np = (int)rup(d.N, 128); p.Kp = (int)rup(d.K, 32);
    p.bA = (int64_t)p.Mp * p.Kp; p.bB = (int64_t)p.Np * p.Kp;
    size_t need = (size_t)d.batch * (p.bA + p.bB) * sizeof(T);
    char *ws = ws_reserve(need);
    if (!ws) { launch_naive(d, A, B, C, st); return 0; }
    T *Ap = (T *)ws, *Bp = Ap + (size_t)d.batch * p.bA;
    // logical views: op(A)(i,k) and op(B)^T(j,k)
    int64_t asr = d.opA == PP_OP_N ? d.lda : 1, ask = d.opA == PP_OP_N ? 1 : d.lda;
    int64_t bsr = d.opB == PP_OP_N ? 1 : d.ldb, bsk = d.opB == PP_OP_N ? d.ldb : 1;
    pack16_kernel<T><<<dim3(p.Kp / 32, p.Mp / 32, d.batch), dim3(32, 8), 0, st>>>(
        (const T *)A, d.M, d.K, asr, ask, d.strideA, Ap, p.Mp, p.Kp);
    pack16_kernel<T><<<dim3(p.Kp / 32, p.Np / 32, d.batch), dim3(32, 8), 0, st>>>(
        (const T *)B, d.N, d.K, bsr, bsk, d.strideB, Bp, p.Np, p.Kp);
    launch_step<T>(d, p, Ap, Bp, C, st);
    return 0;
}

extern "C" int pp_gemm_init(void) {

    return 0;
}

extern "C" int pp_gemm(const pp_gemm_desc *desc, const void *A, const void *B, void *C, cudaStream_t stream) {
    pp_gemm_desc d = *desc;
    if (d.batch <= 1) { d.batch = 1; d.strideA = d.strideB = d.strideC = 0; }
    if (d.typeAB == PP_FP16) run16<__half>(d, A, B, C, stream);
    else if (d.typeAB == PP_BF16) run16<__nv_bfloat16>(d, A, B, C, stream);
    else launch_naive(d, A, B, C, stream);
    return cudaGetLastError() == cudaSuccess ? 0 : 1;
}

extern "C" void pp_gemm_finalize(void) {
    if (g_ws) cudaFree(g_ws);
    g_ws = nullptr; g_ws_cap = 0;
}
