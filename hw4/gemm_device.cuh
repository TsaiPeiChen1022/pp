// gemm_device.cuh -- starting point for your device-side GEMM building blocks.
//
// This must stay a self-contained header that another .cu file (your attn.cu in
// HW4-b) can #include. Everything defined here should be `static`, `inline`,
// or a template so that including it from several .cu files does not cause
// duplicate symbols at link time.
//
// The version provided with gemm_naive.cu only has element load/store helpers
// and a scalar FP64 dot product. Replace it with your own design.
#pragma once
#include <stdint.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include "pp_gemm.h"

namespace ppg {

// load element `idx` of an array of type `t` as double
__device__ __forceinline__ double load_as_double(const void *p, pp_dtype_t t, int64_t idx) {
    switch (t) {
    case PP_FP16: return (double)__half2float(((const __half *)p)[idx]);
    case PP_BF16: return (double)__bfloat162float(((const __nv_bfloat16 *)p)[idx]);
    case PP_FP32: return (double)((const float *)p)[idx];
    default:      return ((const double *)p)[idx];
    }
}

// store a double into element `idx` of an array of type `t` (round to nearest)
__device__ __forceinline__ void store_from_double(void *p, pp_dtype_t t, int64_t idx, double v) {
    switch (t) {
    case PP_FP16: ((__half *)p)[idx] = __double2half(v); break;
    case PP_BF16: ((__nv_bfloat16 *)p)[idx] = __double2bfloat16(v); break;
    case PP_FP32: ((float *)p)[idx] = (float)v; break;
    default:      ((double *)p)[idx] = v; break;
    }
}

// sum_k op(A)(i, k) * op(B)(k, j) in FP64 for one output element
__device__ __forceinline__ double dot_fp64(const void *A, const void *B, pp_dtype_t t, int K,
                                           int64_t a_off, int64_t a_step, int64_t b_off, int64_t b_step) {
    double acc = 0.0;
    for (int k = 0; k < K; k++)
        acc += load_as_double(A, t, a_off + k * a_step) * load_as_double(B, t, b_off + k * b_step);
    return acc;
}

}  // namespace ppg
